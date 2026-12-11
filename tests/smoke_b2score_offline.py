"""End-to-end smoke of boosting2 in the score form (no thought) with no GPU, no vLLM and no WebArena site: the path of
scripts/run_b2score.sh, ver1/boost2.py (config fix1) -> ver1/stage1.py -> ver1/evaluate.py (arms ens, fewshot). The fake
LLM, the games, the fake WebArena pool and Runner are those of tests/smoke_b2_offline.py.

  CUDA_VISIBLE_DEVICES= /workspace/venvs/jitrl/bin/python tests/smoke_b2score_offline.py alfworld <out dir>
  CUDA_VISIBLE_DEVICES= /workspace/venvs/webarena/bin/python tests/smoke_b2score_offline.py webarena <out dir>
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import smoke_b2_offline as M  # noqa: E402  (installs the fake LLM with the boosting2 writer)

S = M.S
FIX1 = ('--score_unit', 'step', '--alpha_sum_cap', 1, '--no_repick')
ARMS = ('ens', 'fewshot')


def pipeline(env, out, demos, group, eval_extra=()):
    B, St, E = S.load('boost2'), S.load('stage1'), S.load('evaluate')
    d = out / 'boost'
    S.run(B, '--env', env, '--demos', demos, '--n_demos', 3, '--B', 2, '--rounds', 6, '--groups', group, '--workers', 2,
          '--policy', 'score', '--out', d, *FIX1)
    rec = json.loads((d / f'{group}.json').read_text())
    assert rec['status'] == 'complete' and rec.get('policy', 'score') == 'score' and rec['method'] == 'boost2'
    total = sum(f['alpha'] for f in rec['feedbacks'])
    assert total <= 1 + 1e-9, f'coefficient sum {total} above the cap'
    for r in rec['rounds']:
        assert r['scoring_loss_after'] <= r['scoring_loss_before'] + 1e-9, r['round']
    print(f"{env} boost2 score: {len(rec['feedbacks'])} feedbacks in {len(rec['rounds'])} rounds, alphas "
          f"{[round(f['alpha'], 3) for f in rec['feedbacks']]} (sum {total:.3f}), loss {rec['stage0']['mean_step_loss']:.2f} -> "
          f"{rec['final']['mean_step_loss']:.2f}, first choice {rec['stage0']['top1_rate']:.2f} -> {rec['final']['top1_rate']:.2f}")
    S.run(St, '--env', env, '--boost', d, '--demos', demos, '--val_from', 3, '--n_val', 2, '--workers', 2, '--policy', 'score')
    st = json.loads((d / 'stage1.json').read_text())
    assert st.get('policy', 'score') == 'score' and st['groups'][group]['n_steps'] > 0
    assert st['groups'][group]['n_feedbacks'] == len(rec['feedbacks'])
    for arm in ARMS:
        S.run(E, '--env', env, '--boost', d, '--demos', demos, '--arm', arm, '--limit', 2, '--policy', 'score',
              '--out', d / 'eval', *eval_extra)
        files = sorted((d / 'eval' / arm).rglob('task_*.json'))
        assert len(files) == 2, (arm, len(files))
        t = json.loads(files[0].read_text())
        assert t.get('policy', 'score') == 'score' and t['steps'] and t['arm'] == arm, arm
        print(f"{env} {arm:8s} steps={len(t['steps'])} changed={sum(bool(s.get('changed')) for s in t['steps'])}")


def alfworld(out):
    pipeline('alfworld', out, ROOT / 'data/alfworld_room_demos.json', 'living_room')


def webarena(out):
    pipeline('webarena', out, S.web_fixture(out), 'reddit', eval_extra=('--site', 'reddit'))


if __name__ == '__main__':
    {'alfworld': alfworld, 'webarena': webarena}[sys.argv[1]](Path(sys.argv[2]).resolve())
    print('smoke ok')
