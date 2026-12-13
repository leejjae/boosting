"""End-to-end smoke of boosting2 in the ReAct form with no GPU, no vLLM and no WebArena site (the LLM is
tests/fake_llm.FakeLLM): ver1/boost2.py -> ver1/stage1.py -> ver1/evaluate.py (4 arms). The games, the fake WebArena
pool and Runner are those of tests/smoke_think_offline.py.

  CUDA_VISIBLE_DEVICES= /workspace/venvs/jitrl/bin/python tests/smoke_b2_offline.py alfworld <out dir>
  CUDA_VISIBLE_DEVICES= /workspace/venvs/webarena/bin/python tests/smoke_b2_offline.py webarena <out dir>
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import smoke_think_offline as S  # noqa: E402  (puts ROOT on sys.path, loads the fake LLM shim)


class Fake(S.Fake):
    def chat(self, sys_prompt, user_prompt, n=1, temperature=0.0, max_tokens=512, seed=None, stop=None):
        if user_prompt.startswith('You are studying expert demonstrations') and 'in exactly this format' in user_prompt:
            k = (seed or 0) % 97
            if 'Observation: <' in user_prompt:
                return [f'Observation: nothing is listed until the place is opened ({k}).'] * n
            lines = [f'Situation: the target is not in sight ({k}).', 'Action: look at the closest place first; do not walk on.']
            if 'Evidence: <' in user_prompt:
                lines.append('Evidence: the place listed its contents.')
            return ['\n'.join(lines)] * n
        return super().chat(sys_prompt, user_prompt, n=n, temperature=temperature, max_tokens=max_tokens, seed=seed, stop=stop)


S.FAKE = Fake(model='fake')
S.SHIM.from_port = lambda port, **kw: S.FAKE


def pipeline(env, out, demos, group, boost_extra=(), eval_extra=()):
    B, St, E = S.load('boost2'), S.load('stage1'), S.load('evaluate')
    d = out / 'boost'
    S.run(B, '--env', env, '--demos', demos, '--n_demos', 3, '--B', 2, '--rounds', 6, '--groups', group, '--workers', 2,
          '--policy', 'think', '--probes', 'rule,obs', '--out', d, *boost_extra)
    rec = json.loads((d / f'{group}.json').read_text())
    assert rec['status'] == 'complete' and rec['policy'] == 'think' and rec['method'] == 'boost2'
    assert rec['feedbacks'], 'the fake notes move the action, so at least one must be adopted'
    r0 = rec['rounds'][0]
    assert set(r0['greedy']) == {'moved', 'fixed', 'broke', 'of'} and len(r0['probes']) == 2, r0
    for r in rec['rounds']:
        assert r['scoring_loss_after'] <= r['scoring_loss_before'] + 1e-9 and (r['alpha'] > 0) == (r['check'] > 0), r['round']
    print(f"{env} boost2: {len(rec['feedbacks'])} feedbacks in {len(rec['rounds'])} rounds, alphas "
          f"{[round(f['alpha'], 3) for f in rec['feedbacks']]}, loss {rec['stage0']['mean_step_loss']:.2f} -> {rec['final']['mean_step_loss']:.2f}"
          + (f", class sets {rec['class_sets']}" if 'class_sets' in rec else ''))
    S.run(St, '--env', env, '--boost', d, '--demos', demos, '--val_from', 3, '--n_val', 2, '--workers', 2, '--policy', 'think')
    st = json.loads((d / 'stage1.json').read_text())
    assert st['policy'] == 'think' and st['groups'][group]['n_steps'] > 0 and st['groups'][group]['n_feedbacks'] == len(rec['feedbacks'])
    n_fb = len(rec['feedbacks'])
    for arm in E.ARMS:
        S.run(E, '--env', env, '--boost', d, '--demos', demos, '--arm', arm, '--limit', 2, '--policy', 'think',
              '--out', d / 'eval', *eval_extra)
        files = sorted((d / 'eval' / arm).rglob('task_*.json'))
        assert len(files) == 2, (arm, len(files))
        t = json.loads(files[0].read_text())
        want = 1 + {'fewshot': 0, 'context': 1}.get(arm, n_fb)  # pi_theta + the prompts the arm reads
        assert t['policy'] == 'think' and t['steps'] and all(len(s['greedy']) == want for s in t['steps']), (arm, want)
        print(f"{env} {arm:8s} steps={len(t['steps'])} changed={sum(s['changed'] for s in t['steps'])}")


def sedge(env, out, demos, group, extra=()):
    """--adopt sedge: the adoption rule with sampled thoughts (boosting only)."""
    B = S.load('boost2')
    d = out / 'boost_sedge'
    S.run(B, '--env', env, '--demos', demos, '--n_demos', 3, '--B', 2, '--rounds', 4, '--groups', group, '--workers', 2,
          '--policy', 'think', '--score_unit', 'step', '--alpha_sum_cap', 1, '--no_repick', '--candidates', 3, '--adopt', 'sedge',
          '--thought_samples', 4, '--out', d, *extra)
    rec = json.loads((d / f'{group}.json').read_text())
    assert rec['status'] == 'complete' and rec['params']['adopt'] == 'sedge' and rec['params']['thought_samples'] == 4
    n_s = 0
    for r in rec['rounds']:
        for c in r['candidates']:
            e = c['edge']
            assert 'edge_t0' in c and e['of'] == r['scoring']['n_steps'], c
            if c['alpha'] > 0:
                assert e['samples'] == 4 and e['se'] >= 0 and 0 <= e['base_mean'] <= 1 and 0 <= e['teacher_mean'] <= 1, e
                n_s += 1
            else:
                assert e.get('skipped') == 'alpha = 0', e
            assert c['chosen'] <= (c['alpha'] > 0 and e['value'] > 0 and e['value'] > 2.0 * e['se']), c
        assert r['adopted'] == any(c['chosen'] for c in r['candidates'])
    assert sum(f['alpha'] for f in rec['feedbacks']) <= 1 + 1e-9
    print(f"{env} sedge: {len(rec['feedbacks'])} feedbacks in {len(rec['rounds'])} rounds, {n_s} candidates sampled, edges "
          f"{[round(c['edge']['value'], 2) for r in rec['rounds'] for c in r['candidates']]}")


def sampled(env, out, demos, group, extra=(), eval_extra=(), shrink=1.0):
    """--sampled_policy: boosting on the mean over sampled thoughts, then the usual T = 0 held-out report and arms.
    shrink < 1: the same with --shrink (an adopted feedback gets shrink times its line search's alpha)."""
    B, St, E = S.load('boost2'), S.load('stage1'), S.load('evaluate')
    d = out / ('boost_sampled' if shrink == 1.0 else 'boost_sampled_shrink')
    S.run(B, '--env', env, '--demos', demos, '--n_demos', 3, '--B', 2, '--rounds', 4, '--groups', group, '--workers', 2,
          '--policy', 'think', '--score_unit', 'step', '--alpha_sum_cap', 1, '--no_repick', '--sampled_policy',
          '--thought_samples', 4, '--shrink', shrink, '--out', d, *extra)
    rec = json.loads((d / f'{group}.json').read_text())
    sp = rec['params']['sampled_policy']
    assert rec['status'] == 'complete' and rec['policy'] == 'think' and rec['params']['smooth'] == 0.0, rec['params']
    assert sp['n'] == 4 and abs(sp['smooth'] - 0.2) < 1e-12 and rec['params']['adopt'] == 'loss' and rec['params']['candidates'] == 1
    worst = max(s['loss'] for v in rec['stage0']['per_demo'].values() for s in v['steps'])
    most = max(s['n_cands'] for v in rec['stage0']['per_demo'].values() for s in v['steps'])
    import math
    assert worst <= math.log(5 * most) + 1e-9, (worst, most)  # add-one smoothing bounds a step's loss by log((n + 1) |A|)
    for r in rec['rounds']:
        assert r['scoring_loss_after'] <= r['scoring_loss_before'] + 1e-9 and r['adopted'] == (r['alpha'] > 0), r['round']
    assert sum(f['alpha'] for f in rec['feedbacks']) <= 1 + 1e-9
    assert rec['params']['shrink'] == shrink
    for f in rec['feedbacks']:  # the adopted alpha is shrink times the line search's
        assert abs(f['alpha'] - shrink * f['alpha_line_search']) < 1e-12, f
    for r in rec['rounds']:
        assert not r['adopted'] or abs(r['alpha_used'] - shrink * r['alpha']) < 1e-12, r['round']
    t0 = rec['final']['t0']
    assert set(t0) == {'mean_step_loss_before', 'mean_step_loss', 'top1_rate_before', 'top1_rate'}, t0
    print(f"{env} sampled (shrink {shrink:g}): {len(rec['feedbacks'])} feedbacks in {len(rec['rounds'])} rounds, alphas "
          f"{[round(f['alpha'], 3) for f in rec['feedbacks']]}, sampled loss {rec['stage0']['mean_step_loss']:.2f} -> "
          f"{rec['final']['mean_step_loss']:.2f}, T = 0 loss {t0['mean_step_loss_before']:.2f} -> {t0['mean_step_loss']:.2f}")
    S.run(St, '--env', env, '--boost', d, '--demos', demos, '--val_from', 3, '--n_val', 2, '--workers', 2, '--policy', 'think')
    st = json.loads((d / 'stage1.json').read_text())
    assert st['groups'][group]['n_feedbacks'] == len(rec['feedbacks'])
    for arm in ('ens', 'fewshot'):
        S.run(E, '--env', env, '--boost', d, '--demos', demos, '--arm', arm, '--limit', 1, '--policy', 'think', '--out', d / 'eval', *eval_extra)
        t = json.loads(sorted((d / 'eval' / arm).rglob('task_*.json'))[0].read_text())
        want = 1 + (len(rec['feedbacks']) if arm == 'ens' else 0)
        assert t['policy'] == 'think' and all(len(s['greedy']) == want for s in t['steps']), (arm, want)  # one T = 0 thought per prompt


def alfworld(out):
    pipeline('alfworld', out, ROOT / 'data/alfworld_room_demos.json', 'living_room')
    sampled('alfworld', out, ROOT / 'data/alfworld_room_demos.json', 'living_room')
    sampled('alfworld', out, ROOT / 'data/alfworld_room_demos.json', 'living_room', shrink=0.5)
    sedge('alfworld', out, ROOT / 'data/alfworld_room_demos.json', 'living_room')


def webarena(out):
    pool = S.web_fixture(out)
    pipeline('webarena', out, pool, 'reddit', boost_extra=('--proposals', 1), eval_extra=('--site', 'reddit', '--proposals', 1))
    sedge('webarena', out, pool, 'reddit', extra=('--proposals', 1))
    sampled('webarena', out, pool, 'reddit', extra=('--proposals', 1), eval_extra=('--site', 'reddit', '--proposals', 1))
    sampled('webarena', out, pool, 'reddit', extra=('--proposals', 1), eval_extra=('--site', 'reddit', '--proposals', 1), shrink=0.5)


if __name__ == '__main__':
    {'alfworld': alfworld, 'webarena': webarena}[sys.argv[1]](Path(sys.argv[2]).resolve())
    print('smoke ok')
