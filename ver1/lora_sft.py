"""LoRA SFT baseline of boosting2 (b2lr): one LoRA adapter per group (ALFWorld room, WebArena site), trained on the same
demonstrations, the same prompts and the same thoughts that boosting fits its coefficients on, so that the two methods
differ only in how they lower the same loss.

What is trained (decided by the user, 2026-12-15): the expert action after the policy's own thought.
  For every step of the group's N = 3 demonstrations (data/*_demos.json, D = pool[:3] as ver1/boost2.py takes it) and
  each of the n = 8 thoughts the boosting run sampled for that step (boost/think.py SampledThinkPolicy, T = 0.7, seed 0,
  read from the boosting run's cache, so no thought is generated here), one sample:
    prefix = the ReAct prompt of that step with the other two demonstrations in it (prompt mode 'loo', as in boosting)
             + the thought + 'Action:'
    target = ' <expert action><|im_end|>'
  i.e. exactly the token sequence whose log-probability boosting's loss reads (boost/llm.py sequence_after).
  Loss = - mean over all target tokens of log pi(token). Only the target tokens are trained; the thought is context.

Fixed in advance, as the rl2 LoRA (ver1/lora_rl.py), not tuned on the test tasks: rank 16, alpha 32, dropout 0.05, all
linear layers of the blocks, AdamW lr 1e-4, 4 epochs, 8 samples per update, bfloat16, seed 0.

Evaluation: the adapter is merged into the base weights (vLLM 0.25.1 crashes when its LoRA runtime meets prompt-logprob
requests, see ver1/lora_rl.py) and served as a plain model; ver1/evaluate.py --arm fewshot --policy think then runs the
same policy as the fewshot arm (one T = 0 thought, argmax over the class set, all 3 demonstrations in the prompt) on that
model, on the group's test tasks only (scripts/run_lora_sft.sh).

Commands
  samples  (venvs/jitrl)  build <out>/samples/<group>.json from the boosting cache (an LLM call only on a cache miss)
      python ver1/lora_sft.py samples --env alfworld --demos data/alfworld_room_demos.json \\
          --cache runs/b2lr/alf/boost/lr09/cache.sqlite --out runs/lora_sft/alf --port 8004
  train    (venvs/lora)   CUDA_VISIBLE_DEVICES=1 python ver1/lora_sft.py train --group kitchen --out runs/lora_sft/alf
  merge    (venvs/lora)   CUDA_VISIBLE_DEVICES=1 python ver1/lora_sft.py merge --group kitchen --out runs/lora_sft/alf
Outputs: <out>/lora/sft/<group>/adapter, train.json (times, counts, loss per epoch), merged/ (merge.json)
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # before ver1/ (the script's folder, already on the path): 'boost' is the package, not ver1/boost.py
END_TOKEN = '<|im_end|>'
BASES = {'alfworld': ('Qwen/Qwen3-8B', 'b968826d9c46dd6066d109eabc6255188de91218')}  # the revision serve_vllm.sh serves
TAG = 'sft'


def cmd_samples(args):
    from v1common import load_demos, select_D, think_positions
    from boost.envs import load as load_env
    from boost.llm import LLM, render_chat_prefix
    from boost.store import KV, atomic_json, now
    from boost.think import SampledThinkPolicy
    envmod = load_env(args.env)
    data = load_demos(args.demos)
    assert data['env'] == args.env
    assert Path(args.cache).exists(), f'no boosting cache {args.cache}'
    groups = args.groups.split(',') if args.groups else list(data['groups'])
    kv = KV(args.cache)
    policy = SampledThinkPolicy(LLM.from_port(args.port), envmod, kv, n=args.thought_samples,
                                temperature=args.thought_temperature, seed=args.seed)
    for g in groups:
        dest = Path(args.out) / 'samples' / f'{g}.json'
        if dest.exists():
            print(dest, 'exists')
            continue
        t0, h0, m0 = time.time(), kv.hits, kv.misses
        D = select_D(data['groups'][g], args.n_demos)
        positions = think_positions(policy, envmod, D, 'loo', args.proposals, args.proposal_temperature, args.workers)
        rows = []
        for k, p in enumerate(positions):
            for j, s in enumerate(policy.samples(p['state'], p['demos'])):
                rows.append(dict(prefix=render_chat_prefix(s['sys'], s['user']) + s['lead'], target=' ' + p['action'] + END_TOKEN,
                                 instr=f"{p['demo_id']}:{p['t']}:{j}", demo=p['demo_id'], t=p['t'], thought=j,
                                 thought_action=s['action'], expert=p['action']))
        n_agree = sum(r['thought_action'] == r['expert'] for r in rows)
        atomic_json(dest, dict(env=args.env, group=g, demos=[d['id'] for d in D], prompt_mode='loo', n_steps=len(positions),
                               thought_samples=args.thought_samples, thought_temperature=args.thought_temperature, seed=args.seed,
                               cache=str(args.cache), cache_hits=kv.hits - h0, cache_misses=kv.misses - m0,
                               thoughts_naming_expert=n_agree, seconds=round(time.time() - t0, 1), created_utc=now(), samples=rows))
        print(f'{g}: {len(positions)} steps x {args.thought_samples} thoughts = {len(rows)} samples '
              f'({n_agree} thoughts already name the expert action), cache hits {kv.hits - h0} misses {kv.misses - m0}, '
              f'{time.time() - t0:.0f}s, wrote {dest}', flush=True)


def cmd_train(args):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from lora_rl import TARGETS, encode, token_logps
    base, revision = BASES[args.env]
    dest = Path(args.out) / 'lora' / TAG / args.group
    if (dest / 'train.json').exists():
        print(dest / 'train.json', 'exists')
        return
    data = json.loads((Path(args.out) / 'samples' / f'{args.group}.json').read_text())
    samples = data['samples'][:args.limit] if args.limit else data['samples']
    dest.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = args.device
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(base, revision=revision)
    if args.tiny:  # CPU check of the code path: a small random model with the real tokenizer
        cfg = AutoConfig.from_pretrained(base, revision=revision)
        cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers = 64, 128, 2
        cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim = 4, 2, 16
        model = AutoModelForCausalLM.from_config(cfg).to(device)
    else:
        model = AutoModelForCausalLM.from_pretrained(base, revision=revision, torch_dtype=torch.bfloat16, use_kernels=False).to(device)
    load_s = time.time() - t0
    enc = [encode(tok, s, args.max_len) for s in samples]
    n_out = sum(len(ids) - st for ids, st in enc)
    print(f'{args.group}: {len(samples)} samples ({data["n_steps"]} steps), {sum(len(i) for i, _ in enc)} tokens, '
          f'{n_out} target tokens, longest {max(len(i) for i, _ in enc)}, load {load_s:.0f}s', flush=True)
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
                                             target_modules=TARGETS, task_type='CAUSAL_LM'))
    if not args.tiny:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    def mean_nll():  # mean over the samples of - log pi(target), and the share whose target tokens all have p > 0.5
        model.eval()
        with torch.no_grad():
            lps = [token_logps(model, ids, st, device) for ids, st in enc]
        model.train()
        return (sum(-float(x.sum()) for x in lps) / len(lps), sum(bool((x > -0.6931).all()) for x in lps) / len(lps))
    t1 = time.time()
    nll0, top0 = mean_nll()
    eval_s = time.time() - t1
    print(f'before: mean target NLL {nll0:.4f}, share of samples with every target token p > 0.5: {top0:.3f} ({eval_s:.0f}s)', flush=True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    model.train()
    t2 = time.time()
    log, passes, updates = [], 0, 0
    order = list(range(len(samples)))
    for ep in range(1, args.epochs + 1):
        random.shuffle(order)
        tot = 0.0
        opt.zero_grad()
        for b, j in enumerate(order, 1):
            ids, st = enc[j]
            lp = token_logps(model, ids, st, device)
            loss = -lp.sum() / n_out * len(samples)  # the mean over all target tokens of the epoch, one sample at a time
            (loss / args.accum).backward()
            passes += 1
            tot += -float(lp.detach().sum())
            if b % args.accum == 0 or b == len(order):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad()
                updates += 1
        log.append(dict(epoch=ep, train_nll_per_token=tot / n_out, train_nll_per_sample=tot / len(samples), seconds=round(time.time() - t2, 1)))
        print(f"epoch {ep}: NLL/token {log[-1]['train_nll_per_token']:.4f} NLL/sample {log[-1]['train_nll_per_sample']:.4f} "
              f"({log[-1]['seconds']:.0f}s)", flush=True)
    train_s = time.time() - t2
    t3 = time.time()
    nll1, top1 = mean_nll()
    print(f'after: mean target NLL {nll1:.4f}, share with every target token p > 0.5: {top1:.3f} ({time.time() - t3:.0f}s)', flush=True)
    model.save_pretrained(str(dest / 'adapter'))
    res = dict(group=args.group, env=args.env, objective='sft: expert action after the own sampled thought', tag=TAG,
               base=base, revision=revision, demos=data['demos'], n_steps=data['n_steps'], samples=len(samples),
               thought_samples=data['thought_samples'], tokens=sum(len(i) for i, _ in enc), target_tokens=n_out,
               epochs=args.epochs, lr=args.lr, rank=args.rank, alpha=args.alpha, dropout=args.dropout, accum=args.accum,
               targets=TARGETS, seed=args.seed, nll_before=nll0, nll_after=nll1, p_half_before=top0, p_half_after=top1,
               load_seconds=round(load_s, 1), train_seconds=round(train_s, 1), check_seconds=round(eval_s, 1),
               forward_backward_passes=passes, updates=updates, log=log, device=device,
               gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() and device != 'cpu' else None,
               max_memory_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1) if torch.cuda.is_available() and device != 'cpu' else None,
               tiny=bool(args.tiny))
    (dest / 'train.json').write_text(json.dumps(res))
    print(f'{args.group}: training {train_s:.0f}s, {passes} forward+backward passes, {updates} updates, wrote {dest}', flush=True)


def cmd_merge(args):
    """ver1/lora_rl.py merge on this run's folder (<out>/lora/sft/<group>)."""
    import lora_rl
    base, revision = BASES[args.env]
    lora_rl.BASE, lora_rl.REVISION = base, revision
    lora_rl.cmd_merge(argparse.Namespace(out=args.out, tag=TAG, room=args.group, device=args.device))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    q = sub.add_parser('samples')
    q.add_argument('--env', required=True, choices=('alfworld', 'webarena'))
    q.add_argument('--demos', type=Path, required=True)
    q.add_argument('--cache', type=Path, required=True, help="the boosting run's cache.sqlite (its stage-0 thoughts)")
    q.add_argument('--out', type=Path, required=True)
    q.add_argument('--groups', default=None)
    q.add_argument('--n_demos', type=int, default=3)
    q.add_argument('--thought_samples', type=int, default=8)
    q.add_argument('--thought_temperature', type=float, default=0.7)
    q.add_argument('--proposals', type=int, default=5)
    q.add_argument('--proposal_temperature', type=float, default=0.7)
    q.add_argument('--seed', type=int, default=0)
    q.add_argument('--workers', type=int, default=8)
    q.add_argument('--port', type=int, default=8004, help='used only on a cache miss')
    for name in ('train', 'merge'):
        q = sub.add_parser(name)
        q.add_argument('--env', default='alfworld', choices=tuple(BASES))
        q.add_argument('--group', required=True)
        q.add_argument('--out', type=Path, required=True)
        q.add_argument('--device', default='cuda:0')
    q = sub.choices['train']
    q.add_argument('--epochs', type=int, default=4)
    q.add_argument('--lr', type=float, default=1e-4)
    q.add_argument('--rank', type=int, default=16)
    q.add_argument('--alpha', type=int, default=32)
    q.add_argument('--dropout', type=float, default=0.05)
    q.add_argument('--accum', type=int, default=8)
    q.add_argument('--max_len', type=int, default=16384)
    q.add_argument('--seed', type=int, default=0)
    q.add_argument('--tiny', action='store_true', help='CPU check: a small random model')
    q.add_argument('--limit', type=int, default=0)
    a = p.parse_args()
    dict(samples=cmd_samples, train=cmd_train, merge=cmd_merge)[a.cmd](a)


if __name__ == '__main__':
    main()
