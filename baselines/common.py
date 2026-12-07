"""Pieces shared by the baselines: prompts, the LLM roles (judge, free-form call, step scorer) and transcripts.

Every role is the actor model itself (ALFWorld: Qwen3-8B, WebArena: Qwen3-32B-AWQ), thinking off. No role ever sees
the environment reward or the evaluation result.
"""
import copy
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROLE_MAX_TOKENS = 4096


def prompts(env):
    return {p.stem: p.read_text() for p in (HERE / 'prompts' / env).glob('*.txt')}


def call(llm, prompt, temperature=0.0, max_tokens=ROLE_MAX_TOKENS, seed=None):
    """Free-form text of one completion (reflection, evolver, workflow induction)."""
    return (llm.chat('', prompt, n=1, temperature=temperature, max_tokens=max_tokens, seed=seed)[0] or '').strip()


def yes_no(llm, prompt):
    """p(YES) from the top-20 log-probs of one T=0 token (experiment_1 alfworld_baselines/methods.py judge)."""
    body = dict(model=llm.model, messages=[{'role': 'user', 'content': prompt}], n=1, temperature=0.0, max_tokens=1,
                logprobs=True, top_logprobs=20, chat_template_kwargs={'enable_thinking': False})
    res = llm._post('/v1/chat/completions', body)
    top = res['choices'][0]['logprobs']['content'][0]['top_logprobs']
    found = {}
    for cand in top:
        found.setdefault(cand['token'].strip().upper(), cand['logprob'])
    floor = min(c['logprob'] for c in top) - 1.0
    yes, no = found.get('YES', floor), found.get('NO', floor)
    p = 1.0 / (1.0 + math.exp(no - yes))
    return dict(p_success=p, judged_success=p > 0.5, label_missing=[k for k in ('YES', 'NO') if k not in found])


def judge(llm, P, goal, trajectory):
    return yes_no(llm, P['judge'].replace('{{task}}', goal).replace('{{trajectory}}', trajectory))


STEP_SCORE_SCHEMA = {
    'type': 'json_schema',
    'json_schema': {
        'name': 'step_analysis_scores',
        'strict': True,
        'schema': {
            'type': 'object',
            'properties': {
                'step_analysis': {
                    'type': 'array',
                    'items': {
                        'type': 'object',
                        'properties': {'step': {'type': 'integer'}, 'action': {'type': 'string'},
                                       'detailed_reasoning': {'type': 'string'}, 'score': {'type': 'number'}},
                        'required': ['step', 'action', 'detailed_reasoning', 'score'],
                        'additionalProperties': False,
                    },
                },
                'overall_assessment': {'type': 'string'},
            },
            'required': ['step_analysis', 'overall_assessment'],
            'additionalProperties': False,
        },
    },
}


def decode_scores(content, expected):
    """Complete step-score rows sorted by step, or ValueError (no score is ever invented)."""
    items = json.loads(content)['step_analysis']
    if not isinstance(items, list) or len(items) != expected:
        raise ValueError(f'{len(items) if isinstance(items, list) else "no"} rows for {expected} steps')
    if sorted(it.get('step') for it in items if isinstance(it, dict)) != list(range(expected)):
        raise ValueError('missing or duplicate step indices')
    for it in items:
        if type(it.get('score')) not in (int, float) or not math.isfinite(it['score']):
            raise ValueError('invalid score')
    return sorted(items, key=lambda it: it['step'])


def step_scores(llm, sys_prompt, user_prompt, actions, allowed=None, budgets=(6000, 12000, 18000), temperature=0.3):
    """JitRL hindsight step scores from the actor model with guided JSON. Returns (scores, reasons, attempts log);
    scores is None when every budget failed (the episode then does not enter the memory; nothing is fabricated)."""
    log = []
    for attempt, budget in enumerate(budgets, 1):
        fmt, prompt = STEP_SCORE_SCHEMA, user_prompt
        if attempt > 1:
            fmt = copy.deepcopy(STEP_SCORE_SCHEMA)
            arr = fmt['json_schema']['schema']['properties']['step_analysis']
            arr['minItems'] = arr['maxItems'] = len(actions)
            prompt += ('\nFormatting correction: Return exactly one row for EVERY indexed action below. Repeated '
                       'identical actions are distinct executions; do not merge them. Keep each action at its original '
                       'step index.\n' + '\n'.join(f'{i}: {a}' for i, a in enumerate(actions)))
        body = dict(model=llm.model, messages=[{'role': 'system', 'content': sys_prompt}, {'role': 'user', 'content': prompt}],
                    n=1, temperature=temperature, max_tokens=budget, response_format=fmt,
                    chat_template_kwargs={'enable_thinking': False})
        try:
            res = llm._post('/v1/chat/completions', body)
            ch = res['choices'][0]
            content = ch['message'].get('content') or ''
            items = decode_scores(content, len(actions))
            scores = [max(-10.0, min(10.0, float(it['score']))) for it in items]
            if allowed is not None and any(s not in allowed for s in scores):
                raise ValueError('score outside the rubric')
            log.append(dict(attempt=attempt, max_tokens=budget, ok=True, finish_reason=ch.get('finish_reason')))
            return scores, [it['detailed_reasoning'] for it in items], log
        except Exception as e:  # noqa: BLE001  (HTTP 400 = context overflow, parse errors): next budget
            log.append(dict(attempt=attempt, max_tokens=budget, ok=False, error=f'{type(e).__name__}: {str(e)[:300]}'))
    return None, None, log


# ---- transcripts (the text the judge, Reflexion, EvoTest and AWM read; no evaluation result) ------------------------
def alf_transcript(init_obs, steps):
    """Observation, then `> action` / observation lines (experiment_1 alfworld_baselines transcript)."""
    lines = [init_obs.strip()]
    for s in steps:
        lines += [f"> {s['action']}", (s['observation'] or '').strip()]
    return '\n'.join(lines)


WEB_PAGE_AFTER_CHARS = 600


def web_transcript(goal, steps, final_message):
    """Compact log as experiment_1 webarena_baselines render_transcript: page, action, thought, error, page change."""
    lines = [f'Task: {goal}']
    for s in steps:
        line = f"Step {s['index']} | URL: {s['state']['url']} | Action: {s['action']}"
        if s.get('think'):
            line += f"\n  Think: {s['think'][:300]}"
        if s.get('error'):
            line += f"\n  Error: {s['error'][:200]}"
        line += f"\n  Page after: {(s.get('next_text') or '')[:WEB_PAGE_AFTER_CHARS]}"
        lines.append(line)
    if steps:
        lines.append(f"Final URL: {steps[-1].get('next_url', '')}")
    lines.append(f'Final message to user: {final_message or "(none)"}')
    return '\n'.join(lines)


# ---- embeddings (ReasoningBank retrieval; baselines/embed_server.py, CPU) --------------------------------------------
class Embedder:
    """Client of baselines/embed_server.py with an on-disk cache (text -> unit vector)."""

    def __init__(self, url, kv=None, timeout=600, retries=5):
        self.url, self.kv, self.timeout, self.retries = url.rstrip('/'), kv, timeout, retries

    def __call__(self, texts):
        import time
        import urllib.request
        from boost.store import sha
        keys = [sha('embed', self.url, t) for t in texts]
        out = [self.kv.get(k) if self.kv else None for k in keys]
        todo = [i for i, v in enumerate(out) if v is None]
        if todo:
            body = json.dumps(dict(texts=[texts[i] for i in todo])).encode()
            last = None
            for attempt in range(self.retries):
                try:
                    req = urllib.request.Request(self.url + '/embed', data=body, headers={'Content-Type': 'application/json'})
                    with urllib.request.urlopen(req, timeout=self.timeout) as r:
                        res = json.loads(r.read())
                    break
                except Exception as e:  # noqa: BLE001
                    last = e
                    time.sleep(5 * (attempt + 1))
            else:
                raise RuntimeError(f'embedding server {self.url} failed: {last!r}')
            for i, v in zip(todo, res['embeddings']):
                out[i] = v
                if self.kv:
                    self.kv.put(keys[i], v)
        return out
