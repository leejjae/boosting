"""End-to-end smoke of baselines/run.py with no GPU, no vLLM and no WebArena site: the LLM is tests/fake_llm.FakeLLM.

  alfworld  (venvs/jitrl):    real ALFWorld games (CPU only) of one task type, every method, 2 tasks, then a rerun
                              that must skip both (resume)
  webarena  (venvs/webarena): every method on a fake Runner (synthetic pages) with a fake demonstration pool; the real
                              boost.envs.webarena prompts, proposal parser and action repair are used

  CUDA_VISIBLE_DEVICES= /workspace/venvs/jitrl/bin/python tests/smoke_baselines_offline.py alfworld <out dir>
  CUDA_VISIBLE_DEVICES= /workspace/venvs/webarena/bin/python tests/smoke_baselines_offline.py webarena <out dir>
"""
import json
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import baselines.run as R  # noqa: E402
from fake_llm import FakeEmbedder, FakeLLM  # noqa: E402

METHODS = ('react', 'awm', 'ace', 'reasoningbank', 'jitrl', 'reflexion', 'evotest')
FAKE = FakeLLM(model='fake')
R.LLM = types.SimpleNamespace(from_port=lambda port, **kw: FAKE)
R.Embedder = lambda url, kv=None: FakeEmbedder()


def check(out, env, group, n):
    for m in METHODS:
        files = sorted((out / m / group).glob('task_*.json'))
        assert len(files) == n, (m, len(files))
        last = json.loads(files[-1].read_text())
        assert last['version'] == 'ver1-baseline' and last['K'] == 3 and len(last['demos']) == 3, last.keys()
        assert last['steps'], (m, 'no steps')
        st = last['method_state_after']
        warm = out / m / group / 'warm_start.json'
        assert warm.exists() == (m != 'react'), (m, 'warm start (spec 6.3): every method but ReAct learns from D')
        if warm.exists() and m in ('awm', 'ace', 'reasoningbank', 'jitrl'):
            w = json.loads(warm.read_text())
            assert len(w['log']) == 3 and w['state_after'], (m, w['log'])
            print(f"  {m}: warm start from D, state keys {sorted(w['state_after'])}")
        first = json.loads(files[0].read_text())
        if m in ('awm', 'ace', 'reasoningbank'):
            assert first['guide_used'], (m, 'the first test task must already see the memory filled from D')
        if m == 'jitrl':
            assert st['episodes'] == n + 3 and st['memory'], (m, st.get('episodes'))  # 3 demonstrations + n tasks
            n_ret = sum(s.get('n_retrieved', 0) > 0 for s in last['steps'])
            print(f'  jitrl: memory {len(st["memory"])} steps after {n} tasks, task {n} retrieved at {n_ret} steps')
        print(f"{env} {m:9s} tasks={len(files)} last success={last['success']} steps={len(last['steps'])} "
              f"guide_chars={len(last['guide_used'])} log={sorted((last['method_log'] or {}).keys())}")


def alfworld(out):
    group = 'living_room'
    for m in METHODS:
        R.main(['--env', 'alfworld', '--method', m, '--group', group, '--demos', str(ROOT / 'data/alfworld_room_demos.json'),
                '--limit', '2', '--out', str(out)])
    check(out, 'alfworld', group, 2)
    before = {m: [f.stat().st_mtime for f in (out / m / group).glob('task_*.json')] for m in METHODS}
    R.main(['--env', 'alfworld', '--method', 'jitrl', '--group', group, '--demos', str(ROOT / 'data/alfworld_room_demos.json'),
            '--limit', '2', '--out', str(out)])
    after = [f.stat().st_mtime for f in (out / 'jitrl' / group).glob('task_*.json')]
    assert after == before['jitrl'], 'a finished task was run again'
    print('alfworld resume ok (finished tasks skipped)')


def webarena(out):
    from boost.envs import webarena as W
    tree = ("RootWebArea 'Forum'\n[12] link 'Forums'\n[13] link 'Submissions'\n[14] searchbox 'Search query'\n"
            "[15] button 'Search'")
    demo = dict(id='demo', goal='Open the forums', steps=[dict(state=dict(url='http://x:9999/', title='Forum', axtree=tree),
                                                             action="click('12')")])
    pool = out / 'fake_webarena_demos.json'
    out.mkdir(parents=True, exist_ok=True)
    pool.write_text(json.dumps({'groups': {'reddit': [dict(demo, id=f'demo{i}') for i in range(4)]}}))

    class FakeRunner:
        def __init__(self, port, site_set='a', out_dir=None):
            pass

        def run(self, source, tid, seed, act, max_steps=30, log=print):
            steps, history = [], []
            for i in range(3):
                state = dict(goal=f'task {tid}: find the newest post', url=f'http://x:9999/f/{i}', title='Forum',
                             axtree=tree, axtree_full_chars=len(tree), error='', history=list(history))
                action, rec = act(state)
                assert W.repair_action(action, tree) == action, action
                history.append(dict(action=action, element=W.element_of(action, tree), url=state['url']))
                steps.append(dict(index=i, state=state, action=action, next_url=state['url'], next_title='Forum',
                                  next_text='URL: /f\nTITLE: Forum\nNEW CONTENT:\n(none)', error='', **(rec or {})))
            return dict(goal=steps[0]['state']['goal'], steps=steps, success=False, verdict={}, stop_reason='max_steps',
                        final_message='', start_url=steps[0]['state']['url'])

    W.Runner = FakeRunner
    for m in METHODS:
        R.main(['--env', 'webarena', '--method', m, '--group', 'reddit', '--demos', str(pool), '--limit', '2',
                '--out', str(out)])
    check(out, 'webarena', 'reddit', 2)


if __name__ == '__main__':
    {'alfworld': alfworld, 'webarena': webarena}[sys.argv[1]](Path(sys.argv[2]).resolve())
    print('smoke ok')
