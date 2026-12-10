"""End-to-end smoke of the ReAct-form path (--policy think) with no GPU, no vLLM and no WebArena site: the LLM is
tests/fake_llm.FakeLLM. Runs ver1/boost.py -> ver1/stage1.py -> ver1/evaluate.py (4 arms) -> baselines/run.py (jitrl).

  alfworld  (venvs/jitrl):    real ALFWorld games (CPU only) of one room, 2 tasks per arm
  webarena  (venvs/webarena): a fake Runner (synthetic pages) and a fake demonstration pool; the real
                              boost.envs.webarena prompts and action repair are used

  CUDA_VISIBLE_DEVICES= /workspace/venvs/jitrl/bin/python tests/smoke_think_offline.py alfworld <out dir>
  CUDA_VISIBLE_DEVICES= /workspace/venvs/webarena/bin/python tests/smoke_think_offline.py webarena <out dir>
"""
import importlib.util
import json
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import boost.core  # noqa: E402,F401  (the package, before ver1/boost.py puts ver1/ first on sys.path)
import baselines.run as R  # noqa: E402
from fake_llm import FakeLLM  # noqa: E402


class Fake(FakeLLM):
    def chat(self, sys_prompt, user_prompt, n=1, temperature=0.0, max_tokens=512, seed=None, stop=None):
        if user_prompt.startswith('You are studying expert demonstrations'):  # the ver1 candidate writer
            return [f'Note {(seed or 0) % 97}-{k}: check the closest place first, variant {k}.' for k in range(n)]
        return super().chat(sys_prompt, user_prompt, n=n, temperature=temperature, max_tokens=max_tokens, seed=seed, stop=stop)


FAKE = Fake(model='fake')
SHIM = types.SimpleNamespace(from_port=lambda port, **kw: FAKE)


def load(name):
    spec = importlib.util.spec_from_file_location(f'v1_{name}', ROOT / 'ver1' / f'{name}.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.LLM = SHIM
    return mod


def run(mod, *argv):
    old = sys.argv
    sys.argv = ['x'] + [str(a) for a in argv]
    try:
        mod.main()
    finally:
        sys.argv = old


def pipeline(env, out, demos, group, N=3, boost_extra=(), eval_extra=()):
    B, S, E = load('boost'), load('stage1'), load('evaluate')
    R.LLM = SHIM
    d = out / 'boost'
    run(B, '--env', env, '--demos', demos, '--K', 3, '--groups', group, '--T', 3, '--N', N, '--workers', 2,
        '--policy', 'think', '--out', d, *boost_extra)
    rec = json.loads((d / f'{group}.json').read_text())
    assert rec['status'] == 'complete' and rec['policy'] == 'think', rec.get('policy')
    assert rec['feedbacks'], 'the fake notes move the action, so at least one must be adopted'
    cand = rec['rounds'][0]['candidates'][0]
    assert set(cand['greedy']) == {'moved', 'fixed', 'broke', 'of'}, cand
    print(f"{env} boost: {len(rec['feedbacks'])} notes, alphas {[round(f['alpha'], 3) for f in rec['feedbacks']]}, "
          f"loss {rec['stage0']['mean_step_loss']:.2f} -> {rec['final']['mean_step_loss']:.2f}"
          + (f", class sets {rec['class_sets']}" if 'class_sets' in rec else ''))
    run(S, '--env', env, '--boost', d, '--demos', demos, '--val_from', 3, '--n_val', 2, '--workers', 2, '--policy', 'think')
    st = json.loads((d / 'stage1.json').read_text())
    assert st['policy'] == 'think' and st['groups'][group]['n_steps'] > 0
    n_fb = len(rec['feedbacks'])
    for arm in E.ARMS:
        run(E, '--env', env, '--boost', d, '--demos', demos, '--arm', arm, '--limit', 2, '--policy', 'think',
            '--out', d / 'eval', *eval_extra)
        files = sorted((d / 'eval' / arm).rglob('task_*.json'))
        assert len(files) == 2, (arm, len(files))
        t = json.loads(files[0].read_text())
        assert t['policy'] == 'think' and t['steps'], arm
        want = 1 + {'fewshot': 0, 'context': 1}.get(arm, n_fb)  # pi_theta + the prompts the arm reads
        assert all(len(s['greedy']) == want and 'think' in s for s in t['steps']), (arm, want, t['steps'][0].get('greedy'))
        print(f"{env} {arm:8s} steps={len(t['steps'])} changed={sum(s['changed'] for s in t['steps'])}")
    try:  # the two forms must not be mixed: a score-form evaluation of a ReAct-form boosting run is refused
        run(E, '--env', env, '--boost', d, '--demos', demos, '--arm', 'ens', '--limit', 1, '--out', out / 'mixed', *eval_extra)
        raise SystemExit('a score-form evaluation of a think-form boosting run was accepted')
    except AssertionError as e:
        assert 'boosted with --policy think' in str(e), e
    R.main(['--env', env, '--method', 'jitrl', '--group', group, '--demos', str(demos), '--limit', '2', '--policy', 'think',
            '--out', str(out / 'base')])
    files = sorted((out / 'base/jitrl' / group).glob('task_*.json'))
    assert len(files) == 2
    t = json.loads(files[-1].read_text())
    assert t['policy'] == 'think' and all('think' in s for s in t['steps']) and t['method_state_after']['episodes'] == 5
    print(f"{env} jitrl    steps={len(t['steps'])} memory={len(t['method_state_after']['memory'])} steps stored")


def alfworld(out):
    pipeline('alfworld', out, ROOT / 'data/alfworld_room_demos.json', 'living_room')


def web_fixture(out):
    """A fake demonstration pool (file) and a fake Runner in boost.envs.webarena; returns the pool's path."""
    from boost.envs import webarena as W
    tree = ("RootWebArea 'Forum'\n[12] link 'Forums'\n[13] link 'Submissions'\n[14] searchbox 'Search query'\n"
            "[15] button 'Search'\n[16] link 'Wiki'\n[17] link 'Log in'\n[18] link 'Sign up'")

    def demo(i):
        steps, hist = [], []
        for t in range(3):
            a = ["click('12')", "fill('14', 'cats')", "click('15')"][(t + i) % 3]
            st = dict(goal=f'Open forum {i}', url=f'http://x:9999/f/{t}', title='Forum', axtree=tree,
                      axtree_full_chars=len(tree), error='', history=list(hist))
            steps.append(dict(state=st, action=a, candidates=["click('13')"], next_url=st['url'],
                              next_text='URL: /f\nTITLE: Forum\nNEW CONTENT:\n(none)'))
            hist.append(dict(action=a, element=W.element_of(a, tree), url=st['url']))
        return dict(id=f'demo{i}', goal=f'Open forum {i}', steps=steps)
    out.mkdir(parents=True, exist_ok=True)
    pool = out / 'fake_webarena_demos.json'
    pool.write_text(json.dumps({'env': 'webarena', 'groups': {'reddit': [demo(i) for i in range(6)]}}))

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
                assert 'thoughts' not in state, 'the runner keeps its own state; the thoughts live in the agent'
                history.append(dict(action=action, element=W.element_of(action, tree), url=state['url']))
                steps.append(dict(index=i, state=state, action=action, next_url=state['url'], next_title='Forum',
                                  next_text='URL: /f\nTITLE: Forum\nNEW CONTENT:\n(none)', error='', **(rec or {})))
            return dict(goal=steps[0]['state']['goal'], steps=steps, success=False, verdict={}, stop_reason='max_steps',
                        final_message='', start_url=steps[0]['state']['url'])
    W.Runner = FakeRunner
    return pool


def webarena(out):
    pool = web_fixture(out)
    # 1 sample after the thought: a small class set, so a teacher's own action is often new and the class set must grow
    pipeline('webarena', out, pool, 'reddit', N=8, boost_extra=('--proposals', 1), eval_extra=('--site', 'reddit', '--proposals', 1))
    rec = json.loads((out / 'boost/reddit.json').read_text())
    grown = sum(c['grown_class_sets'] for r in rec['rounds'] for c in r['candidates'])
    assert grown > 0, 'no candidate added its own action to a class set'
    print(f'webarena class sets grew at {grown} (candidate, step) pairs')


if __name__ == '__main__':
    {'alfworld': alfworld, 'webarena': webarena}[sys.argv[1]](Path(sys.argv[2]).resolve())
    print('smoke ok')
