"""End-to-end smoke of cross-fitted boosting (ver1/boost_cf.py) in the ReAct form on sampled thoughts, with no GPU, no
vLLM and no WebArena site (tests/fake_llm.FakeLLM): boost_cf -> stage1 -> evaluate (ens, fewshot). Checks the
cross-fitting itself: the writer prompt of candidate j holds every demonstration but D_j, and candidate j is scored on
D_j only; the coefficients respect the clip and the cap.

  CUDA_VISIBLE_DEVICES= /workspace/venvs/jitrl/bin/python tests/smoke_cf_offline.py alfworld <out dir>
  CUDA_VISIBLE_DEVICES= /workspace/venvs/webarena/bin/python tests/smoke_cf_offline.py webarena <out dir>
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
            return [f'When the target is not in sight, look in the closest closed place first ({(seed or 0) % 97}).'] * n
        return super().chat(sys_prompt, user_prompt, n=n, temperature=temperature, max_tokens=max_tokens, seed=seed, stop=stop)


S.FAKE = Fake(model='fake')
S.SHIM.from_port = lambda port, **kw: S.FAKE


def headers(envmod, demos_path, group, N=3):
    data = json.loads(Path(demos_path).read_text())
    return [envmod.writer_header(envmod.demo_steps(d)[0][0]) for d in data['groups'][group][:N]]


def run(env, out, demos, group, extra=(), eval_extra=(), clip=1 / 3, min_gain=1e-3):
    from boost.envs import load as load_env
    envmod = load_env(env)
    B, St, E = S.load('boost_cf'), S.load('stage1'), S.load('evaluate')
    d = out / f'boost_cf_clip{clip:.3f}'
    S.FAKE.writer_prompts.clear()
    S.run(B, '--env', env, '--demos', demos, '--n_demos', 3, '--rounds', 5, '--groups', group, '--workers', 2, '--policy', 'think',
          '--sampled_policy', '--thought_samples', 4, '--clip', clip, '--min_gain', min_gain, '--out', d, *extra)
    rec = json.loads((d / f'{group}.json').read_text())
    assert rec['status'] == 'complete' and rec['method'] == 'boost2' and rec['variant'] == 'crossfit' and rec['policy'] == 'think'
    heads = headers(envmod, demos, group)
    assert len(set(heads)) == 3, 'the three demonstrations must be told apart by their headers'
    # every writer prompt holds exactly two of the three demonstrations, and the three candidates of a round leave out 0, 1, 2
    left_out = []
    for p in S.FAKE.writer_prompts:
        inside = [i for i, h in enumerate(heads) if h in p]
        assert len(inside) == 2, inside
        left_out.append(({0, 1, 2} - set(inside)).pop())
    assert left_out == [0, 1, 2] * len(rec['rounds']), left_out
    ids = rec['demos']
    for r in rec['rounds']:
        assert len(r['candidates']) == 3 and r['adopted'] == any(c['chosen'] for c in r['candidates'])
        for j, c in enumerate(r['candidates']):
            assert c['scored_demo'] == ids[j] and ids[j] not in c['read_demos'], c
            assert c['alpha'] <= r['line_search_hi'] + 1e-12 and c['scoring_loss_after'] <= c['scoring_loss_before'] + 1e-9
            assert (c['alpha'] > 0) == (c['check'] > 0)
        for s in r['scoring_steps']:  # the round's shown candidate is scored on its own demonstration only
            assert s['demo'] == r['scored_demo'], (s, r['scored_demo'])
        if r['adopted']:
            best = max(c['reduction_per_step'] for c in r['candidates'] if c['alpha'] > 0 and c['reduction_per_step'] >= min_gain)
            assert r['reduction_per_step'] == best and best >= min_gain
        for c in r['candidates']:
            assert c.get('below_min_gain', False) == (c['alpha'] > 0 and c['reduction_per_step'] < min_gain), c
    a = [f['alpha'] for f in rec['feedbacks']]
    assert all(0 < x <= clip + 1e-12 for x in a) and sum(a) <= 1 + 1e-9, a
    assert sum(rec['final']['bound'].values()) == len(a)
    print(f"{env} boost_cf (clip {clip:.3f}): {len(a)} feedbacks in {len(rec['rounds'])} rounds ({rec['final']['stop']}), alphas "
          f"{[round(x, 3) for x in a]}, bounds {rec['final']['bound']}, sampled loss {rec['stage0']['mean_step_loss']:.2f} -> "
          f"{rec['final']['mean_step_loss']:.2f}, T = 0 loss {rec['final']['t0']['mean_step_loss_before']:.2f} -> "
          f"{rec['final']['t0']['mean_step_loss']:.2f}, writer prompt {rec['rounds'][0]['candidates'][0]['writer_prompt_chars']} chars")
    print('--- writer prompt of round 1, candidate 0 (head) ---\n' + S.FAKE.writer_prompts[0][:1500] + '\n---')
    S.run(St, '--env', env, '--boost', d, '--demos', demos, '--val_from', 3, '--n_val', 2, '--workers', 2, '--policy', 'think')
    st = json.loads((d / 'stage1.json').read_text())
    assert st['groups'][group]['n_feedbacks'] == len(a)
    for arm in ('ens', 'fewshot'):
        S.run(E, '--env', env, '--boost', d, '--demos', demos, '--arm', arm, '--limit', 1, '--policy', 'think', '--out', d / 'eval', *eval_extra)
        t = json.loads(sorted((d / 'eval' / arm).rglob('task_*.json'))[0].read_text())
        want = 1 + (len(a) if arm == 'ens' else 0)
        assert t['policy'] == 'think' and all(len(s['greedy']) == want for s in t['steps']), (arm, want)
        print(f'{env} {arm:8s} steps={len(t["steps"])}')


def alfworld(out):
    for clip in (1 / 3, 1.0):   # cf3g, cf1g
        run('alfworld', out, ROOT / 'data/alfworld_room_demos.json', 'living_room', clip=clip)


def webarena(out):
    pool = S.web_fixture(out)
    for clip in (1 / 3, 1.0):   # cf3g, cf1g
        run('webarena', out, pool, 'reddit', extra=('--proposals', 1), eval_extra=('--site', 'reddit', '--proposals', 1), clip=clip)


if __name__ == '__main__':
    {'alfworld': alfworld, 'webarena': webarena}[sys.argv[1]](Path(sys.argv[2]).resolve())
    print('smoke ok')
