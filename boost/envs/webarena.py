"""WebArena(-Lite): BrowserGym episode runner, observation text, and the prompts of the policy and the world model.

Runs in /workspace/venvs/webarena. The hidden task evaluator, the site URLs of a container set, and the WebArena-Lite
task registration are reused from jitrl-release, copied into third_party/jitrl (JITRL_RELEASE overrides the location):
  experiments/webarena_sd/{common.py, evaluate.py}, WebArena/{webarena_lite_tasks.py, autoeval/}
Call setup(port, site_set) before anything imports browsergym.webarena (the site URLs are read at import time).

Policy class set (spec_ver1 3.2): WebArena has no admissible list, so the selectable actions of a state are the
distinct valid actions proposed by pi_theta (n samples of the base prompt), plus the expert action at a demonstration
step. World-model target (spec_ver2 3.1, 3.11 "반응이 긴 환경은 달라진 부분만"): the URL path, title, error and the
accessibility-tree lines that are new compared with the previous page, capped.
"""
import json
import os
import re
import sys
import time
from pathlib import Path

JITRL = Path(os.environ.get('JITRL_RELEASE', Path(__file__).resolve().parents[2] / 'third_party/jitrl'))
WEB = JITRL / 'WebArena'
SD = JITRL / 'experiments/webarena_sd'
LITE_RAW = WEB / 'config_files_generation/test_webarena_lite.raw.json'
FULL_RAW = WEB / 'config_files_generation/test.raw.json'
SITES = ('shopping', 'shopping_admin', 'gitlab', 'reddit')
SYS_WM = 'You simulate a website. Given the current page and an action, you write how the page changes.'
ACTION_HELP = """Available actions (one per turn, bids are the [numbers] in the accessibility tree):
click('bid')                      click an element
fill('bid', 'text')               type text into an input (replaces its content)
select_option('bid', 'option')    choose an option of a select element
press('bid', 'key')               press a key combination on an element, e.g. press('12', 'Enter')
hover('bid')                      hover over an element
scroll(0, 500)                    scroll the page (positive = down)
go_back()                         go to the previous page
goto('url')                       open a URL
send_msg_to_user('answer')        finish: give the final answer (or a short confirmation that the task is done)"""
SYS_POLICY = 'You are a web agent that completes tasks on a website. Each turn you output exactly one action.\n\n' + ACTION_HELP
BID_ACTIONS = {'click', 'dblclick', 'fill', 'select_option', 'hover', 'focus', 'clear', 'press', 'check', 'uncheck'}
BARE_BID = re.compile(r'^(\w+)\(\s*(\d+)\s*(,.*)?\)$', re.S)
FALLBACK_ACTION = 'scroll(0, 500)'
RESET_TRIES, RESET_WAIT = 6, 120
_ACTION_SET = None


def setup(port, site_set='a'):
    """Site URLs of one container set, the actor endpoint for the judge, and the jitrl-release modules on sys.path."""
    for p in (str(SD), str(WEB)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import common  # jitrl-release experiments/webarena_sd/common.py
    common.load_env(port, site_set)
    return common.site_urls(site_set)


def restore_site(site, site_set, tries=2, log=print):
    """Restore one site of one container set from its baseline image on the Docker host (the replaced container is
    dropped, no backup kept) and verify HTTP and login. Seconds taken; raises after `tries` failures. Needs setup()."""
    import site_restore  # jitrl-release experiments/webarena_sd; connection: host/host_restore_connection.json
    t0 = time.time()
    for k in range(1, tries + 1):
        try:
            site_restore.restore(site, site_set, True, drop_backup=True, log=lambda m: None)
            return round(time.time() - t0, 1)
        except Exception as e:  # noqa: BLE001
            log(f'[restore] {site}/{site_set} try {k} failed: {type(e).__name__}: {str(e)[:500]}')
            if k == tries:
                raise


def action_set():
    global _ACTION_SET
    if _ACTION_SET is None:
        from browsergym.core.action.highlevel import HighLevelActionSet
        _ACTION_SET = HighLevelActionSet(subsets=['chat', 'bid', 'nav'], strict=False, multiaction=False)
    return _ACTION_SET


def configs(source):
    path = LITE_RAW if source == 'lite' else FULL_RAW
    return {c['task_id']: c for c in json.loads(path.read_text())}


# Non-Lite tasks whose state check passes on an untouched site (analysis/audit_live_eval.py, 2026-12-03): a do-nothing
# agent "solves" them, so they never become demonstrations.
#   772 (shopping_admin) "Delete all pending negative reviews for Circe fleece": the check page review/edit/id/999 already
#       shows "Rating isn't Available"
BROKEN_CHECK = {772}


def nonlite_task_ids(site, exclude_lite_templates=False):
    """Single-site tasks of the 812-task set that are not in WebArena-Lite (the demonstration pool of spec_ver1),
    without BROKEN_CHECK."""
    lite = list(configs('lite').values())
    lite_old = {c['old_task_id'] for c in lite}
    lite_tpl = {c['intent_template_id'] for c in lite}
    out = []
    for tid, c in sorted(configs('full').items()):
        if tid in lite_old or tid in BROKEN_CHECK or c['sites'] != [site]:
            continue
        if exclude_lite_templates and c['intent_template_id'] in lite_tpl:
            continue
        out.append(tid)
    return out


# ---- observation text ----------------------------------------------------------------------------------------------
TITLE_RE = re.compile(r"RootWebArea '([^']*)'")
BID_PREFIX = re.compile(r'^\s*\[[^\]]+\]\s*')


def axtree_text(obs):
    from browsergym.utils.obs import flatten_axtree_to_str
    return flatten_axtree_to_str(obs['axtree_object'])


def page_title(axtree):
    m = TITLE_RE.search(axtree or '')
    return m.group(1) if m else ''


def url_path(url):
    from urllib.parse import urlsplit
    u = urlsplit(url or '')
    return (u.path or '/') + (f'?{u.query}' if u.query else '')


def element_of(action, axtree):
    m = re.match(r"^\s*\w+\(\s*['\"]([^'\"]+)['\"]", action or '')
    if not m:
        return ''
    hit = re.search(rf'^\s*\[{re.escape(m.group(1))}\]\s*(.*)$', axtree or '', re.M)
    return hit.group(1).strip()[:120] if hit else ''


HOST_RE = re.compile(r"https?://[^/'\"\s]+")


def content_lines(axtree):
    """Tree lines without bids and without the scheme://host:port of URLs (which differ between container sets)."""
    out = []
    for l in (axtree or '').splitlines():
        l = HOST_RE.sub('', BID_PREFIX.sub('', l)).strip()
        if l:
            out.append(l)
    return out


def reaction(prev_axtree, next_url, next_axtree, error='', cap=800):
    """What changed after an action: URL path, title, error, and the tree lines (bids stripped) not on the previous page."""
    seen = set(content_lines(prev_axtree))
    new = [l for l in content_lines(next_axtree) if l not in seen]
    body = '\n'.join(new)
    if len(body) > cap:
        body = body[:cap] + '\n...'
    head = f'URL: {url_path(next_url)}\nTITLE: {page_title(next_axtree)}'
    if error:
        head += f'\nERROR: {error.strip()[:200]}'
    return head + '\nNEW CONTENT:\n' + (body or '(none)')


def make_state(goal, obs, history, max_obs_chars=16000):
    ax = axtree_text(obs)
    return dict(goal=goal, url=obs['url'], title=page_title(ax), axtree=ax[:max_obs_chars], axtree_full_chars=len(ax),
                error=(obs.get('last_action_error') or '')[:300], history=list(history))


# ---- actions ---------------------------------------------------------------------------------------------------------
def repair_action(text, axtree):
    """A BrowserGym action string whose bid is on the page shown, or None."""
    if not isinstance(text, str):
        return None
    a = text.strip().strip('`').strip()
    for line in a.splitlines():
        if line.strip():
            a = line.strip()
            break
    a = re.sub(r'^(action|next action)\s*:\s*', '', a, flags=re.I)
    m = BARE_BID.match(a)
    if m and m.group(1) in BID_ACTIONS:
        a = f"{m.group(1)}('{m.group(2)}'{m.group(3) or ''})"
    try:
        action_set().to_python_code(a)
    except Exception:
        return None
    name = a.split('(', 1)[0].strip()
    if name in BID_ACTIONS:
        mm = re.match(r"^\w+\(\s*['\"]([^'\"]+)['\"]", a)
        if not mm or not re.search(rf'^\s*\[{re.escape(mm.group(1))}\]', axtree or '', re.M):
            return None
    if name == 'send_msg_to_user' and re.match(r"^send_msg_to_user\(\s*['\"]\s*['\"]\s*\)$", a):
        return None
    return a


def message_sent(action):
    return bool(re.match(r'^\s*(send_msg_to_user|report_infeasible)\(', action or ''))


# ---- prompts ----------------------------------------------------------------------------------------------------------
def history_text(history, cap=40):
    if not history:
        return '(none)'
    rows = history[-cap:]
    off = len(history) - len(rows)
    return '\n'.join(f"{off + i + 1}. [{url_path(h['url'])}] {h['action']}" + (f"  ({h['element']})" if h.get('element') else '')
                     for i, h in enumerate(rows))


def demo_text(demo):
    lines = [f"TASK: {demo['goal']}"]
    for i, s in enumerate(demo['steps'], 1):
        st = s['state']
        el = element_of(s['action'], st['axtree'])
        lines.append(f"{i}. [{url_path(st['url'])} | {st['title'][:60]}] {s['action']}" + (f'  ({el})' if el else ''))
    return '\n'.join(lines)


def demos_block(demos):
    if not demos:
        return ''
    parts = [f'### Example {i}\n{demo_text(d)}' for i, d in enumerate(demos, 1)]
    return 'Here are examples of completed tasks on this website (page and action per step).\n\n' + '\n\n'.join(parts) + '\n\n'


def feedback_block(feedbacks):
    feedbacks = [f.strip() for f in feedbacks if f and f.strip()]
    if not feedbacks:
        return ''
    return 'NOTES:\n' + '\n\n'.join(feedbacks) + '\n\nUse the notes when they apply to the current page.\n\n'


def state_text(state):
    err = f"\nLAST ACTION ERROR: {state['error']}" if state.get('error') else ''
    cut = '\n...[truncated]' if state.get('axtree_full_chars', 0) > len(state['axtree']) else ''
    return (f"TASK: {state['goal']}\n\nPREVIOUS ACTIONS:\n{history_text(state['history'])}\n\n"
            f"CURRENT PAGE: {state['url']}\nTITLE: {state['title']}{err}\nACCESSIBILITY TREE:\n{state['axtree']}{cut}")


def policy_prompt(state, demos=(), feedbacks=()):
    user = (f'{demos_block(demos)}Here is the task.\n{state_text(state)}\n\n{feedback_block(feedbacks)}'
            'Output the next action and nothing else.')
    return SYS_POLICY, user


def wm_prompt(state, action, feedbacks=()):
    el = element_of(action, state['axtree'])
    user = (f'{state_text(state)}\n\n{feedback_block(feedbacks)}'
            f'The next action is: {action}' + (f'  ({el})' if el else '') + '\n'
            'Write how the page changes, in exactly this format:\nURL: <path after the host>\nTITLE: <page title>\n'
            '[ERROR: <error, only if the action failed>]\nNEW CONTENT:\n<accessibility-tree lines that are new compared with '
            'the current page, without the [bid] numbers, or (none)>\nOutput only that.')
    return SYS_WM, user


def render_transition(state, action, next_text):
    el = element_of(action, state['axtree'])
    return (f"[task] {state['goal']}\n[page] {url_path(state['url'])} | {state['title']}\n[action] {action}"
            + (f'  ({el})' if el else '') + f'\n[result]\n{next_text}')


def record_line(state, action, next_text):
    el = element_of(action, state['axtree'])
    return f"On {url_path(state['url'])}, {action}" + (f' ({el})' if el else '') + f' ->\n{next_text}'


# ---- proposals --------------------------------------------------------------------------------------------------------
def propose(llm, state, demos=(), n=5, temperature=0.7, seed=None, max_tokens=200):
    """Distinct valid actions among n samples of pi_theta(. | s, D) (the policy's class set at a non-demo state)."""
    sys_p, user = policy_prompt(state, demos)
    outs = llm.chat(sys_p, user, n=n, temperature=temperature, max_tokens=max_tokens, seed=seed)
    cands = []
    for o in outs:
        a = repair_action(o, state['axtree'])
        if a and a not in cands:
            cands.append(a)
    return cands or [FALLBACK_ACTION], outs


# ---- episodes ---------------------------------------------------------------------------------------------------------
class Runner:
    """One BrowserGym episode on a WebArena(-Lite) task with the hidden evaluator (never shown to any role)."""

    def __init__(self, port, site_set='a', max_obs_chars=16000, out_dir=None):
        self.urls = setup(port, site_set)
        self.site_set, self.max_obs_chars = site_set, max_obs_chars
        self.config_dir = Path(out_dir or '.') / f'configs_{site_set}'

    def _make(self, source, tid, seed):
        import gymnasium as gym
        if source == 'lite':
            import webarena_lite_tasks  # noqa: F401  registers browsergym/walite.<id>
            import webarena_lite_tasks as wlt
            wlt.WebArenaLiteTask.validate = lambda self, page, chat: (0.0, False, '', {})
            gym_id = f'browsergym/walite.{tid}'
        else:
            import browsergym.webarena  # noqa: F401  registers browsergym/webarena.<id>
            from browsergym.webarena.task import GenericWebArenaTask
            GenericWebArenaTask.validate = lambda self, page, chat: (0.0, False, '', {})
            gym_id = f'browsergym/webarena.{tid}'
        env = gym.make(gym_id, disable_env_checker=True, headless=True, wait_for_user_message=False,
                       action_mapping=action_set().to_python_code, viewport={'width': 1500, 'height': 1280}, slow_mo=30)
        chrome = Path('/root/.cache/ms-playwright/chromium_headless_shell-1234/chrome-headless-shell-linux64/chrome-headless-shell')
        if chrome.is_file():
            env.unwrapped.pw_chromium_kwargs = dict(env.unwrapped.pw_chromium_kwargs or {}, executable_path=str(chrome))
        return env

    def run(self, source, tid, seed, act, max_steps=30, log=print):
        """act(state) -> (action, record dict). Returns dict(goal, steps, success, verdict, stop_reason)."""
        from evaluate import TaskEvaluator, WRITE_ACTIONS, final_message  # jitrl-release webarena_sd/evaluate.py
        raw = configs(source)[tid]
        evaluator = TaskEvaluator(raw, self.urls, self.config_dir)
        env = obs = None
        for attempt in range(1, RESET_TRIES + 1):
            env = self._make(source, tid, seed)
            try:
                obs, _ = env.reset(seed=seed)
                break
            except Exception as exc:
                try:
                    env.close()
                except Exception:
                    pass
                if attempt == RESET_TRIES:
                    raise
                log(f'[reset] attempt {attempt} failed ({type(exc).__name__}: {str(exc)[:200]}); retrying in {RESET_WAIT}s')
                time.sleep(RESET_WAIT)
        steps, history, live_score, last_message, stop = [], [], None, '', 'max_steps'
        try:
            goal = obs['goal'] if isinstance(obs.get('goal'), str) and obs['goal'] else raw['intent']
            for i in range(max_steps):
                state = make_state(goal, obs, history, self.max_obs_chars)
                action, rec = act(state)
                nobs, _r, terminated, truncated, _info = env.step(action)
                nax = axtree_text(nobs)
                err = nobs.get('last_action_error') or ''
                sent = message_sent(action)
                next_text = reaction(axtree_text(obs), nobs['url'], nax, err)
                history.append(dict(action=action, element=element_of(action, state['axtree']), url=state['url']))
                steps.append(dict(index=i, state=state, action=action, next_url=nobs['url'], next_title=page_title(nax),
                                  next_text=next_text, error=err[:300], **(rec or {})))
                obs = nobs
                last_message = final_message(env)
                if sent or last_message:
                    stop = 'message'
                    if evaluator.live:
                        live_score = evaluator.live_check(env, nobs['url'], last_message)
                    break
                if terminated:
                    stop = 'terminated'
                    break
                if evaluator.live and action.split('(', 1)[0] in WRITE_ACTIONS:
                    live_score = evaluator.live_check(env, nobs['url'], last_message)
                    if live_score >= 1.0:
                        stop = 'live_complete'
                        break
                if truncated:
                    stop = 'truncated'
                    break
            verdict = evaluator.final(obs['url'], last_message, live_score)
        finally:
            try:
                env.close()
            except Exception:
                pass
        return dict(goal=goal, steps=steps, success=bool(verdict['success']), verdict=verdict['detail'], stop_reason=stop,
                    final_message=last_message, start_url=steps[0]['state']['url'] if steps else '')


# ---- demonstrations ----------------------------------------------------------------------------------------------------
def demo_steps(demo):
    """[(state, expert action, class set, reaction text)]; the class set is the proposals stored at generation + the action."""
    out = []
    for s in demo['steps']:
        cands = [c for c in s.get('candidates', []) if c]
        if s['action'] not in cands:
            cands.append(s['action'])
        out.append((s['state'], s['action'], cands, s['next_text']))
    return out


def writer_header(state):
    """Trajectory writer context (ver1/boost2.py --writer_context trajectory): the head of one demonstration, its task."""
    return f"TASK: {state['goal']}"


def writer_action(state, action):
    """An action with its element (role and name) on the page it was taken on, so bids are readable without the page."""
    el = element_of(action, state['axtree'])
    return action + (f'  ({el})' if el else '')


def writer_step(state, action, response):
    """One expert step of a whole demonstration as the trajectory writer context shows it: the page (path and title) and the
    action with its element; what the action did shows in the page of the next step (the page itself is not shown)."""
    return f"[{url_path(state['url'])} | {state['title'][:60]}] {writer_action(state, action)}"


def situation(state, tree_chars=1500):
    return (f"TASK: {state['goal']}\nPREVIOUS ACTIONS:\n{history_text(state['history'], cap=8)}\n"
            f"PAGE: {state['url']} | {state['title']}\nTREE (head):\n{state['axtree'][:tree_chars]}")
