"""Hidden task evaluation for the site-memory runs (the verdict is logged, never shown to any role).

  program_html  live check on a separate browser context (same cookies) after every write action, as run.py's
                patched step does; the episode ends at score >= 1     (autoeval.live_evaluator.evaluate_on_live_page)
  url_match     the final URL                                          (autoeval.enhanced_evaluator.URLEvaluator)
  string_match  the final send_msg_to_user message judged by the actor model itself ("semantically contains the
                reference answer", autoeval.evaluator.Evaluator.eval_text); the code-side exact/must_include score
                is logged next to it. No message -> failure, no judge call.
"""
import json
import re
from pathlib import Path

from common import MODEL

WRITE_ACTIONS = {'click', 'dblclick', 'press', 'select_option', 'fill', 'check', 'uncheck', 'send_msg_to_user', 'clear'}
PLACEHOLDERS = {'__GITLAB__': 'GITLAB', '__REDDIT__': 'REDDIT', '__SHOPPING__': 'SHOPPING', '__SHOPPING_ADMIN__': 'SHOPPING_ADMIN',
                '__WIKIPEDIA__': 'WIKIPEDIA', '__MAP__': 'MAP'}


def substituted_config(raw_config, urls):
    """The raw lite config with the site placeholders replaced by this container set's URLs."""
    text = json.dumps(raw_config)
    for ph, key in PLACEHOLDERS.items():
        text = text.replace(ph, urls[key])
    return json.loads(text)


class QwenJudge:
    """The autoeval LM client interface (one_step_chat) on the actor model, T = 0, thinking off."""

    def one_step_chat(self, text, system_msg='', **kwargs):
        from memory_agents.utils.openai_helpers import chat_completion_with_retries, response_text
        res = chat_completion_with_retries(model=MODEL, sys_prompt=system_msg, prompt=text, temperature=0.0, max_tokens=512)
        return response_text(res), None


def reference_answer(config):
    ev = config['eval']
    ref = ev.get('reference_answer_raw_annotation', '')
    if not ref and isinstance(ev.get('reference_answers'), dict):
        for key in ('exact_match', 'fuzzy_match', 'must_include'):
            if ev['reference_answers'].get(key):
                ref = ev['reference_answers'][key]
                break
    return ref if isinstance(ref, str) else json.dumps(ref)


def code_string_score(config, message):
    """exact_match / must_include parts of the official string evaluator (fuzzy_match left to the judge)."""
    from autoeval.enhanced_evaluator import StringEvaluator
    refs = config['eval'].get('reference_answers') or {}
    if not isinstance(refs, dict) or not message:
        return None
    score, used = 1.0, False
    if refs.get('exact_match'):
        score *= StringEvaluator.exact_match(ref=str(refs['exact_match']), pred=message)
        used = True
    if refs.get('must_include'):
        vals = refs['must_include'] if isinstance(refs['must_include'], list) else [refs['must_include']]
        for v in vals:
            score *= StringEvaluator.must_include(ref=str(v), pred=message)
        used = True
    return score if used else None


class TaskEvaluator:
    def __init__(self, raw_config, urls, config_dir):
        self.config = substituted_config(raw_config, urls)
        self.eval_types = self.config['eval']['eval_types']
        self.path = Path(config_dir) / f"{raw_config['task_id']}.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.config, indent=1))
        self.kind = 'state_change' if 'program_html' in self.eval_types else 'information' if 'string_match' in self.eval_types else 'navigation'
        self.live = 'program_html' in self.eval_types

    def live_check(self, env, current_url, last_message):
        """program_html (with url/string parts) on a fresh context sharing the agent's session; 0.0 on any error."""
        from autoeval.live_evaluator import evaluate_on_live_page
        u = env.unwrapped
        ctx = None
        try:
            ctx = u.browser.new_context(storage_state=u.context.storage_state())
            ctx.set_default_timeout(30000)
            page = ctx.new_page()
            page.goto(current_url, wait_until='domcontentloaded')
            return float(evaluate_on_live_page(page=page, eval_config=self.config['eval'], current_url=current_url,
                                               last_message=last_message or '', action_history=[], config_file=str(self.path)))
        except Exception as e:  # noqa: BLE001 - the evaluator's own errors must not kill the trial
            print(f'[eval] live check error: {type(e).__name__}: {e}', flush=True)
            return 0.0
        finally:
            if ctx is not None:
                try:
                    ctx.close()
                except Exception:
                    pass

    def final(self, final_url, last_message, live_score):
        """{success, detail}: the verdict of this trial from the recorded evidence."""
        detail = dict(eval_types=self.eval_types, kind=self.kind, final_url=final_url, message=last_message)
        if self.live:
            detail['live_score'] = live_score
            return dict(success=bool(live_score is not None and live_score >= 1.0), detail=detail)
        ok = True
        if 'url_match' in self.eval_types:
            score = self._url_score(final_url)
            detail['url_score'] = score
            ok = ok and score > 0.5
        if 'string_match' in self.eval_types:
            if not last_message:
                detail.update(judge_status='no_message', code_score=None)
                ok = False
            else:
                from autoeval.evaluator import Evaluator
                ref = reference_answer(self.config)
                out, msg, _ = Evaluator({MODEL: QwenJudge()}).eval_text({'response': last_message}, MODEL, ref)
                detail.update(judge_status=out.get('status', ''), judge_thoughts=out.get('thoughts', ''), reference=ref,
                              code_score=code_string_score(self.config, last_message))
                ok = ok and out.get('status', '').strip().lower() == 'success'
        return dict(success=bool(ok), detail=detail)

    def _url_score(self, final_url):
        from autoeval.enhanced_evaluator import URLEvaluator, PseudoPage, Action, StateInfo
        try:
            traj = [StateInfo(state=''), Action(action_type='send_msg_to_user', answer='')]
            return float(URLEvaluator()(traj, str(self.path), PseudoPage(None, final_url)))
        except Exception as e:  # noqa: BLE001
            print(f'[eval] URLEvaluator error, using substring check: {type(e).__name__}: {e}', flush=True)
            refs = [r.rstrip('/') for r in self.config['eval'].get('reference_url', '').split(' |OR| ') if r]
            return 1.0 if any(r in (final_url or '').rstrip('/') for r in refs) else 0.0


def final_message(env):
    """The agent's last chat message (assistant or infeasible), or ''."""
    msgs = getattr(env.unwrapped.chat, 'messages', None) or []
    if msgs and msgs[-1].get('role') in ('assistant', 'infeasible'):
        return str(msgs[-1].get('message', ''))
    return ''


def message_sent(action):
    return bool(re.match(r'^\s*(send_msg_to_user|report_infeasible)\(', action or ''))
