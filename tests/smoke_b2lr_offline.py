"""End-to-end smoke of boosting2 with the learning rate and the min rule (ver1/boost2.py --learning_rate 0.9
--alpha_rule min --min_gain 1e-3), with and without --writer_context trajectory, in the ReAct form on sampled thoughts,
with no GPU, no vLLM and no WebArena site (tests/fake_llm.FakeLLM): boost2 -> stage1 -> evaluate (ens). Checks:
  - alpha = 0.9 * min(alpha_all, alpha_unseen) for every adopted feedback, sum <= 1
  - the training loss (every step) falls at every adoption, and the next round starts from it (fixed class sets)
  - the loss on the unread demonstrations (U) falls at every adoption; U holds no demonstration of B_k
  - the writer prompt holds the whole trajectory with the marked steps exactly when --writer_context trajectory

  CUDA_VISIBLE_DEVICES= /workspace/venvs/jitrl/bin/python tests/smoke_b2lr_offline.py alfworld <out dir>
  CUDA_VISIBLE_DEVICES= /workspace/venvs/webarena/bin/python tests/smoke_b2lr_offline.py webarena <out dir>
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import smoke_think_offline as S  # noqa: E402  (puts ROOT on sys.path, loads the fake LLM shim)


class Fake(S.Fake):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.writer_prompts = []

    def chat(self, sys_prompt, user_prompt, n=1, temperature=0.0, max_tokens=512, seed=None, stop=None):
        if user_prompt.startswith('You are studying expert demonstrations'):
            self.writer_prompts.append(user_prompt)
            k = (seed or 0) % 97
            return [f'Situation: the target is not in sight ({k})\nAction: look in the closest closed place; do not wander\n'
                    f'Evidence: the expert opened the nearest container first'] * n
        return super().chat(sys_prompt, user_prompt, n=n, temperature=temperature, max_tokens=max_tokens, seed=seed, stop=stop)


S.FAKE = Fake(model='fake')
S.SHIM.from_port = lambda port, **kw: S.FAKE
FLAGS = ['--n_demos', 3, '--B', 2, '--score_unit', 'step', '--alpha_sum_cap', 1, '--no_repick', '--candidates', 3,
         '--sampled_policy', '--thought_samples', 4, '--learning_rate', 0.9, '--alpha_rule', 'min', '--min_gain', 1e-3]


def run(env, out, demos, group, context, extra=(), eval_extra=()):
    B, St, E = S.load('boost2'), S.load('stage1'), S.load('evaluate')
    d = out / f'b2lr_{context}'
    S.FAKE.writer_prompts.clear()
    S.run(B, '--env', env, '--demos', demos, '--rounds', 5, '--groups', group, '--workers', 2, '--policy', 'think',
          *FLAGS, '--writer_context', context, '--out', d, *extra)
    rec = json.loads((d / f'{group}.json').read_text())
    assert rec['status'] == 'complete' and rec['params']['alpha_rule'] == 'min' and rec['params']['learning_rate'] == 0.9
    for p in S.FAKE.writer_prompts:
        assert ('>>> MARKED STEP' in p) == (context == 'trajectory'), context
    prev = rec['stage0']['mean_step_loss']
    for r in rec['rounds']:
        assert abs(r['mean_loss'] - prev) < 1e-9, ('a round must start from the loss the last one ended with', r['mean_loss'], prev)
        for c in r['candidates']:
            if c.get('eligible'):
                assert abs(c['alpha'] - 0.9 * min(c['alpha_all'], c['alpha_unseen'])) < 1e-9, c
        if r['adopted']:
            assert r['mean_loss_after'] <= r['mean_loss'] + 1e-9, (r['mean_loss'], r['mean_loss_after'])
            u = r['unseen_loss']
            assert u['after'] <= u['before'] + 1e-9 and not set(u['demos']) & set(r['read_demos']), u
        prev = r['mean_loss_after']
    a = [f['alpha'] for f in rec['feedbacks']]
    assert all(x > 0 for x in a) and sum(a) <= 1 + 1e-9, a
    for f in rec['feedbacks']:
        assert abs(f['alpha'] - 0.9 * min(f['alpha_all'], f['alpha_unseen'])) < 1e-9, f
    print(f"{env} boost2 lr 0.9, min rule, writer {context}: {len(a)} feedbacks in {len(rec['rounds'])} rounds "
          f"({rec['final']['stop']}), alphas {[round(x, 3) for x in a]} (all/unseen "
          f"{[(round(f['alpha_all'], 3), round(f['alpha_unseen'], 3)) for f in rec['feedbacks']]}), loss "
          f"{[round(rec['stage0']['mean_step_loss'], 3)] + [round(r['mean_loss_after'], 3) for r in rec['rounds']]}, "
          f"writer prompt {len(S.FAKE.writer_prompts[0])} chars")
    if context == 'trajectory':
        print('--- writer prompt of round 1 (head) ---\n' + S.FAKE.writer_prompts[0][:2500] + '\n---')
    S.run(St, '--env', env, '--boost', d, '--demos', demos, '--val_from', 3, '--n_val', 2, '--workers', 2, '--policy', 'think')
    S.run(E, '--env', env, '--boost', d, '--demos', demos, '--arm', 'ens', '--limit', 1, '--policy', 'think', '--out', d / 'eval', *eval_extra)
    t = json.loads(sorted((d / 'eval' / 'ens').rglob('task_*.json'))[0].read_text())
    assert all(len(s['greedy']) == 1 + len(a) for s in t['steps'])
    print(f'{env} ens ({context}) steps={len(t["steps"])}')


def alfworld(out):
    for context in ('steps', 'trajectory'):
        run('alfworld', out, ROOT / 'data/alfworld_room_demos.json', 'living_room', context)


def webarena(out):
    pool = S.web_fixture(out)
    for context in ('steps', 'trajectory'):
        run('webarena', out, pool, 'reddit', context, extra=('--proposals', 1, '--freeze_classes'),
            eval_extra=('--site', 'reddit', '--proposals', 1))


if __name__ == '__main__':
    {'alfworld': alfworld, 'webarena': webarena}[sys.argv[1]](Path(sys.argv[2]).resolve())
