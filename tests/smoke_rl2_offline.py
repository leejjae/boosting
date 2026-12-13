"""End-to-end smoke of ver1/rl2.py with no GPU and no vLLM: the LLM is a fake (tests/test_rl2.Teacher), the rollouts are
data/alf_rollouts_pibar_v2.json and the evaluation games are real ALFWorld games (CPU only).
boost (bathroom, variants main and t4, 1 round) -> eval (main, main_r1, main_prompt, t4, pibar1; 1 task each) -> report.

  CUDA_VISIBLE_DEVICES= /workspace/venvs/jitrl/bin/python tests/smoke_rl2_offline.py <out dir>
"""
import json
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT / 'ver1'))
sys.path.insert(2, str(HERE))
import boost.llm  # noqa: E402
import rl2  # noqa: E402
from test_rl2 import Teacher  # noqa: E402

FAKE = Teacher(model='fake')
boost.llm.LLM = types.SimpleNamespace(from_port=lambda port, **kw: FAKE)  # rl2.policies imports it from boost.llm


def run(*argv):
    sys.argv = ['rl2.py', *argv]
    rl2.main()


def main():
    out = Path(sys.argv[1])
    for v in ('main', 't4'):
        run('boost', '--room', 'bathroom', '--variant', v, '--rounds', '1', '--workers', '8', '--out', str(out))
        b = json.loads((out / 'boost' / v / 'bathroom.json').read_text())
        assert b['stage0']['mixed'] == ['bathroom:1'], b['stage0']
        assert len(b['steps']) == 1 and len(b['steps'][0].get('candidates', [])) == 3, b['steps']
    for arm in ('main', 'main_r1', 'main_prompt', 't4', 'pibar1'):
        run('eval', '--room', 'bathroom', '--arm', arm, '--limit', '1', '--out', str(out))
        fs = list((out / 'eval' / arm / 'bathroom').glob('task_*.json'))
        assert len(fs) == 1, (arm, fs)
        d = json.loads(fs[0].read_text())
        assert d['steps'] and d['thoughts'] == rl2.ARMS[arm]['n'], (arm, d['thoughts'])
    run('report', '--out', str(out))
    print('rl2 offline smoke passed')


if __name__ == '__main__':
    main()
