"""Offline harness of the ver1 scripts: a fake LLM (tests/fake_llm.FakeLLM) in place of vLLM, the loader of a ver1
script with that LLM, and a fake WebArena (a demonstration pool and a Runner on synthetic pages; the real
boost.envs.webarena prompts and action repair are used). No GPU, no vLLM, no WebArena site.
Used by tests/smoke_b2lr_offline.py and tests/test_boost2.py.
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
import boost.core  # noqa: E402,F401  (the package, before ver1/ goes on sys.path)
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
