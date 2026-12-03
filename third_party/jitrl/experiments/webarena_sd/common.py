"""Shared helpers for the WebArena site-memory experiment (run with /workspace/venvs/webarena/bin/python).

load_env() must run before anything from WebArena/ or browsergym.webarena is imported: the webarena package
reads the site URLs from the environment at import time.
"""
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WEB = ROOT / 'WebArena'
MODEL = 'qwen3-32b'
SITES = ('shopping', 'shopping_admin', 'gitlab', 'reddit')
BASE_PORTS = dict(SHOPPING=7770, SHOPPING_ADMIN=7780, GITLAB=8023, REDDIT=9999)
SET_OFFSET = {'a': 0, 'b': 10000, 'c': 20000}  # container set b (c) = the same sites on port + 10000 (20000)
CHROME151 = Path('/root/.cache/ms-playwright/chromium_headless_shell-1234/chrome-headless-shell-linux64/chrome-headless-shell')
ROLE_MAX_TOKENS = 3000
TRAJECTORY_CAP = 30000  # chars; admin tables and URL-dense trees run at ~1.6 chars per token, and the server holds 32k tokens


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1) + '\n')
    tmp.replace(path)


def site_urls(site_set, host=None):
    host = host or os.environ.get('WA_HOST_ADDR', '172.17.0.1')
    off = SET_OFFSET[site_set]
    urls = {k: f'http://{host}:{p + off}' for k, p in BASE_PORTS.items()}
    urls['SHOPPING_ADMIN'] += '/admin'
    urls.update(WIKIPEDIA=f'http://{host}:8888', MAP=f'http://{host}:3000', HOMEPAGE=f'http://{host}:4399')
    return urls


def load_env(port, site_set):
    """Site URLs of one container set, the actor endpoint, and WebArena/ on sys.path."""
    for k, v in site_urls(site_set).items():
        os.environ['WA_' + k] = v
    os.environ['LLM_BASE_URLS'] = json.dumps({MODEL: f'http://localhost:{port}/v1'})
    os.environ.setdefault('LOCAL_API_KEY', 'EMPTY')
    os.environ.setdefault('OPENAI_API_KEY', 'EMPTY')
    os.environ.setdefault('WEBARENA_LITE_EXCLUDE_SITES', 'map,wikipedia')
    os.environ.setdefault('LLM_REQUEST_TIMEOUT', '180')
    if str(WEB) not in sys.path:
        sys.path.insert(0, str(WEB))


def role_call(prompt, max_tokens=ROLE_MAX_TOKENS):
    """Reflector / Guide call: single user message, T = 0, thinking off (set by the helper for LLM_BASE_URLS models)."""
    from memory_agents.utils.openai_helpers import chat_completion_with_retries, response_text
    res = chat_completion_with_retries(model=MODEL, sys_prompt='', prompt=prompt, max_tokens=max_tokens, temperature=0.0)
    return response_text(res) or ''


# ---- observation text ----
TITLE_RE = re.compile(r"RootWebArea '([^']*)'")


def page_title(axtree):
    m = TITLE_RE.search(axtree or '')
    return m.group(1) if m else ''


def url_path(url, cap=80):
    """URL without host, query and fragment; the key of a page in the site memory."""
    from urllib.parse import urlsplit
    p = urlsplit(url or '').path.rstrip('/') or '/'
    return p[:cap]


MAIN_RE = re.compile(r"^\s*\[\d+\] main\b", re.M)


def window_around(text, needle, before=300, around=900):
    """The head of an observation (title line and the start of the tree) plus a window: around the first occurrence of
    `needle` when given and found, otherwise from the page's main landmark (so the window is content, not the site
    header), otherwise the plain head."""
    text = text or ''
    head = text[:before]
    i = text.find(needle) if needle else -1
    if i < 0:
        m = MAIN_RE.search(text)
        i = m.start() if m else -1
    if i < 0 or i < before:
        return text[:before + around] + ('\n...' if len(text) > before + around else '')
    lo = max(before, i - (around // 3 if needle and text.find(needle) == i else 0))
    hi = min(len(text), lo + around)
    return head + '\n...\n' + text[lo:hi] + ('\n...' if hi < len(text) else '')


def render_trajectory(initial_url, initial_title, initial_window, steps, cap=TRAJECTORY_CAP):
    """[0] URL/TITLE + initial window; per step the normalized action, then URL/TITLE/error and a window of the next page.
    When the text exceeds `cap` chars, every page window is cut to an equal share of the budget (head kept)."""
    def render(limit):
        lines = [f'[0] URL: {initial_url}\n[0] TITLE: {initial_title}\n[0] OBSERVATION: {cut(initial_window, limit)}']
        for s in steps:
            k = s['index'] + 1
            shown = s['action'] if s['normalized_action'] == s['action'] else f"{s['action']} = {s['normalized_action']}"
            lines.append(f'[{k}] ACTION: {shown[:600]}')
            err = f"  ERROR: {s['last_action_error'][:200]}" if s.get('last_action_error') else ''
            lines.append(f"[{k}] RESULT: URL: {s['next_url'][:300]} | TITLE: {s['next_title'][:150]}{err}")
            lines.append(f"[{k}] OBSERVATION: {cut(s['next_window'], limit)}")
        return '\n'.join(lines)

    def cut(text, limit):
        return text if limit is None or len(text) <= limit else text[:limit] + '\n...[cut]'

    text = render(None)
    if len(text) <= cap:
        return text
    fixed = len(render(0))
    share = max(200, (cap - fixed) // (len(steps) + 1))
    return render(share)
