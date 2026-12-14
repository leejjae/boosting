"""LoRA baseline of rl2: the GRPO objective on the same rollouts as every other method (data/alf_rollouts_pibar_v2.json),
one adapter per room. Runs in /workspace/venvs/lora (torch, transformers, peft); no vLLM.

What is trained: the ReAct-form output of pi_theta at every step of the room's attempts, i.e. the tokens of
'<thought>\\nAction: <action><|im_end|>' after the prompt the rollout policy saw (the actor's prompt, boost/think.py
ThinkPolicy.prompt, in the Qwen3 chat template with thinking off). The thought of a step is the stored one (the sampled
thought that gave the taken action the highest probability, ver1/rl2.py export).

Objective (GRPO, as trl.GRPOTrainer with beta = 0): one group per instruction, A_i = (r_i - mean) / (std + 1e-4) over
its 8 attempts (a group whose outcomes are all the same has A = 0 and is not used); every output token of every step of
attempt i gets A_i; loss = - mean over those tokens of min(rho A, clip(rho, 1 - eps, 1 + eps) A), rho = pi_new(token) /
pi_old(token), pi_old = the base model (computed once, before the first update). No new rollouts: the one batch is used
for `epochs` passes.

Fixed in advance, not tuned on the test tasks: rank 16, alpha 32, dropout 0.05, all linear layers of the blocks,
AdamW lr 1e-4, 4 epochs, 8 steps per update, eps 0.2, bfloat16.

  CUDA_VISIBLE_DEVICES=1 /workspace/venvs/lora/bin/python ver1/lora_rl.py train --room kitchen
Outputs: runs/rl2/lora/grpo/<room>/adapter (peft), runs/rl2/lora/grpo/<room>/train.json (times, counts, loss per epoch)

rl3 (ver1/rl3.py, repeated batches, thought-free actor): --form score trains the action tokens '<action><|im_end|>'
after the thought-free prompt (boost/envs/alfworld.py policy_prompt); --rollouts gives the round's batch (ver1/rl3.py
batch), --init_adapter the adapter of the round before (trained further; pi_old = that adapter, the policy that sampled
the batch), --tag the output folder (runs/rl3/lora/<tag>/<room>):
  CUDA_VISIBLE_DEVICES=1 /workspace/venvs/lora/bin/python ver1/lora_rl.py train --room kitchen --form score --out runs/rl3 \
      --rollouts runs/rl3/lora/batches/kitchen_r2.json --init_adapter runs/rl3/lora/score_r1/kitchen/adapter --tag score_r2 --eps 0.2
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ROLLOUTS = ROOT / 'data/alf_rollouts_pibar_v2.json'
ROOMS = ('kitchen', 'living_room', 'bedroom', 'bathroom')
BASE = 'Qwen/Qwen3-8B'
REVISION = 'b968826d9c46dd6066d109eabc6255188de91218'  # the revision scripts/serve_vllm.sh serves
END_TOKEN = '<|im_end|>'
TARGETS = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']


def build_samples(room, path=ROLLOUTS, form='think'):
    """[dict(prefix, target, A, instr, attempt, t)]: one per step of the attempts of the instructions with mixed outcomes.
    form think: the ReAct output (stored thought + action) after the ReAct prompt; score: the action alone after the
    thought-free prompt (rl3)."""
    from baselines.actors import ALF_SYSTEM
    from boost.envs import alfworld as AE
    from boost.llm import render_chat_prefix
    out, groups = [], []
    for ins in json.loads(Path(path).read_text())['groups'][room]:
        r = [float(run['success']) for run in ins['runs']]
        mean = sum(r) / len(r)
        std = math.sqrt(sum((x - mean) ** 2 for x in r) / len(r))
        groups.append(dict(id=ins['id'], successes=int(sum(r)), std=std))
        if std == 0:
            continue
        for i, run in enumerate(ins['runs']):
            adv = (r[i] - mean) / (std + 1e-4)
            hist = [ins['init_obs'].strip()]
            done = []
            for t, s in enumerate(run['steps']):
                if form == 'score':
                    sys_p, user = AE.policy_prompt(dict(init_obs=ins['init_obs'], steps=list(done), admissible=s['admissible']), (), ())
                    out.append(dict(prefix=render_chat_prefix(sys_p, user), target=s['action'] + END_TOKEN, A=adv,
                                    instr=ins['id'], attempt=i, t=t))
                    done.append((s['action'], s['observation']))
                    continue
                user = ('Here is the task.\n' + '\n'.join(hist) + '\n\nADMISSIBLE ACTIONS:\n' + '\n'.join(s['admissible'])
                        + '\n\nThink, then give the next action.')
                think = (s.get('think') or '').strip()
                target = (think + '\n' if think else '') + 'Action: ' + s['action'] + END_TOKEN
                out.append(dict(prefix=render_chat_prefix(ALF_SYSTEM, user), target=target, A=adv, instr=ins['id'], attempt=i, t=t))
                hist += [f"> {s['action']}", s['observation'].strip()]
    return out, groups


def encode(tok, s, max_len):
    p = tok(s['prefix'], add_special_tokens=False)['input_ids']
    full = tok(s['prefix'] + s['target'], add_special_tokens=False)['input_ids']
    start = len(p) if full[:len(p)] == p else next(i for i, (a, b) in enumerate(zip(full, p)) if a != b)
    assert len(full) <= max_len, (len(full), max_len, s['instr'])
    return full, start


def token_logps(model, ids, start, device):
    """log pi(token) of the output tokens ids[start:] (1-D tensor, with grad if the model is in train mode)."""
    import torch
    x = torch.tensor([ids], device=device)
    logits = model(input_ids=x).logits[0, start - 1:-1].float()
    return torch.log_softmax(logits, -1).gather(1, x[0, start:, None])[:, 0]


def cmd_train(args):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    dest = Path(args.out) / 'lora' / args.tag / args.room
    if (dest / 'train.json').exists():
        print(dest / 'train.json', 'exists')
        return
    dest.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = args.device
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
    if args.tiny:  # CPU check of the code path: a small random model with the real tokenizer
        cfg = AutoConfig.from_pretrained(BASE, revision=REVISION)
        cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers = 64, 128, 2
        cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim = 4, 2, 16
        model = AutoModelForCausalLM.from_config(cfg).to(device)
    else:
        model = AutoModelForCausalLM.from_pretrained(BASE, revision=REVISION, torch_dtype=torch.bfloat16, use_kernels=False).to(device)
    load_s = time.time() - t0
    samples, groups = build_samples(args.room, args.rollouts or ROLLOUTS, args.form)
    if args.limit:
        samples = samples[:args.limit]
    enc = [encode(tok, s, args.max_len) for s in samples]
    n_out = sum(len(ids) - st for ids, st in enc)
    print(f'{args.room}: {len(samples)} steps, {sum(len(i) for i, _ in enc)} tokens ({n_out} output tokens), load {load_s:.0f}s', flush=True)

    if args.init_adapter:  # rl3: the adapter of the round before, trained further; pi_old is that adapter
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
    t1 = time.time()
    model.eval()
    with torch.no_grad():
        old = [token_logps(model, ids, st, device).detach() for ids, st in enc]
    old_s = time.time() - t1

    if not args.init_adapter:
        model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
                                                 target_modules=TARGETS, task_type='CAUSAL_LM'))
    if not args.tiny:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    t2 = time.time()
    log, passes, updates = [], 0, 0
    order = list(range(len(samples)))
    for ep in range(1, args.epochs + 1):
        random.shuffle(order)
        tot, ratios, clipped = 0.0, [], 0
        opt.zero_grad()
        for b, j in enumerate(order, 1):
            (ids, st), A = enc[j], samples[j]['A']
            rho = torch.exp(token_logps(model, ids, st, device) - old[j])
            surr = torch.minimum(rho * A, torch.clamp(rho, 1 - args.eps, 1 + args.eps) * A)
            loss = -surr.sum() / n_out * len(samples)  # the mean over all output tokens of the batch, one step at a time
            (loss / args.accum).backward()
            passes += 1
            tot += float(surr.detach().sum())
            r = rho.detach().float()
            ratios.append(float(r.mean()))
            clipped += int((((r > 1 + args.eps) & (A > 0)) | ((r < 1 - args.eps) & (A < 0))).sum())
            if b % args.accum == 0 or b == len(order):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad()
                updates += 1
        log.append(dict(epoch=ep, objective=tot / n_out, mean_ratio=sum(ratios) / len(ratios), clipped_tokens=clipped / n_out,
                        seconds=round(time.time() - t2, 1)))
        print(f"epoch {ep}: J/token {log[-1]['objective']:+.4f} mean rho {log[-1]['mean_ratio']:.3f} "
              f"clipped {log[-1]['clipped_tokens']:.2f} ({log[-1]['seconds']:.0f}s)", flush=True)
    train_s = time.time() - t2
    model.save_pretrained(str(dest / 'adapter'))
    res = dict(room=args.room, objective='grpo', form=args.form, tag=args.tag, rollouts=str(args.rollouts or ROLLOUTS),
               init_adapter=args.init_adapter, base=BASE, revision=REVISION, groups=groups, steps=len(samples),
               tokens=sum(len(i) for i, _ in enc), output_tokens=n_out, epochs=args.epochs, lr=args.lr, rank=args.rank,
               alpha=args.alpha, dropout=args.dropout, accum=args.accum, eps=args.eps, targets=TARGETS,
               load_seconds=round(load_s, 1), old_logp_seconds=round(old_s, 1), train_seconds=round(train_s, 1),
               forward_only_passes=len(samples), forward_backward_passes=passes, updates=updates, log=log,
               device=device, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() and device != 'cpu' else None,
               max_memory_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1) if torch.cuda.is_available() and device != 'cpu' else None,
               tiny=bool(args.tiny))
    (dest / 'train.json').write_text(json.dumps(res))
    print(f'{args.room}: old log-probs {old_s:.0f}s, training {train_s:.0f}s, {passes} forward+backward passes, wrote {dest}', flush=True)


def cmd_merge(args):
    """Fold the room's adapter into the base weights (W + scale * B A, stored in bf16 like the base) and write a plain
    model folder that vLLM serves without its LoRA runtime: the adapter served through vLLM 0.25.1's LoRA path crashed the
    engine (CUDA illegal memory access, 2026-12-13). Config and tokenizer files are copied from the base snapshot."""
    import shutil
    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    src = Path(args.out) / 'lora' / args.tag / args.room / 'adapter'
    dest = Path(args.out) / 'lora' / args.tag / args.room / 'merged'
    if (dest / 'merge.json').exists():
        print(dest / 'merge.json', 'exists')
        return
    t0 = time.time()
    base = AutoModelForCausalLM.from_pretrained(BASE, revision=REVISION, torch_dtype=torch.bfloat16, use_kernels=False).to(args.device)
    model = PeftModel.from_pretrained(base, str(src)).merge_and_unload()
    dest.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(dest), safe_serialization=True)
    snap = Path(snapshot_download(BASE, revision=REVISION, local_files_only=True))
    for f in snap.iterdir():  # everything but the weights: config, generation config, tokenizer
        if not f.name.startswith('model'):
            shutil.copyfile(f, dest / f.name)
    (dest / 'merge.json').write_text(json.dumps(dict(room=args.room, adapter=str(src), base=BASE, revision=REVISION,
                                                     dtype='bfloat16', seconds=round(time.time() - t0, 1))))
    print(f'{args.room}: merged into {dest} ({time.time() - t0:.0f}s)', flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    q = sub.add_parser('merge')
    q.add_argument('--room', required=True, choices=ROOMS)
    q.add_argument('--tag', default='grpo')
    q.add_argument('--out', default=str(ROOT / 'runs/rl2'))
    q.add_argument('--device', default='cuda:0')
    q = sub.add_parser('train')
    q.add_argument('--room', required=True, choices=ROOMS)
    q.add_argument('--out', default=str(ROOT / 'runs/rl2'))
    q.add_argument('--epochs', type=int, default=4)
    q.add_argument('--lr', type=float, default=1e-4)
    q.add_argument('--rank', type=int, default=16)
    q.add_argument('--alpha', type=int, default=32)
    q.add_argument('--dropout', type=float, default=0.05)
    q.add_argument('--accum', type=int, default=8)
    q.add_argument('--eps', type=float, default=0.2)
    q.add_argument('--max_len', type=int, default=8192)
    q.add_argument('--seed', type=int, default=0)
    q.add_argument('--device', default='cuda:0')
    q.add_argument('--tiny', action='store_true', help='CPU check: a small random model')
    q.add_argument('--limit', type=int, default=0)
    q.add_argument('--form', default='think', choices=('think', 'score'))
    q.add_argument('--rollouts', type=Path, default=None, help='the batch to train on (default: the rl2 rollouts)')
    q.add_argument('--init_adapter', default=None, help='continue from this adapter (rl3: the round before)')
    q.add_argument('--tag', default='grpo', help='output folder: <out>/lora/<tag>/<room>')
    a = p.parse_args()
    dict(train=cmd_train, merge=cmd_merge)[a.cmd](a)


if __name__ == '__main__':
    main()
