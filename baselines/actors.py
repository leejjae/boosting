"""The ReAct actor shared by ReAct, Reflexion, EvoTest and AWM: think, then one action (T = plan eval_temperature).

The K demonstrations D are the ones of ver1's fewshot arm, rendered by the environment module exactly as in ver1's
policy prompt (ALFWorld: solved transcripts; WebArena: page + action per step). Methods steer the actor only through
`guide`, placed in the system prompt (experiment_1 webarena_baselines/agent.py). Per step the vLLM seed is
seed * 1000 + step, so a rerun samples the same text.
"""
import difflib
import re

ACTION_RE = re.compile(r'Action\s*:\s*', re.I)


def last_action_text(raw):
    m = None
    for m in ACTION_RE.finditer(raw or ''):
        pass
    cand = (raw[m.end():] if m else (raw or '')).strip().strip('`').strip()
    return cand


def think_of(raw):
    return (raw or '').split('Action', 1)[0].replace('Think:', '', 1).strip()


# ---- ALFWorld -----------------------------------------------------------------------------------------------------------
ALF_SYSTEM = ('Interact with a household to solve a task. Each turn, think about the situation, then give exactly one '
              'action copied from the admissible actions.\n\n# Output format\nThink: <your reasoning>\nAction: <one admissible action>')


def alf_ground(text, admissible):
    """(admissible command, how): exact -> case/space-insensitive -> closest (difflib) -> the text itself."""
    line = (text.splitlines() or [''])[0].strip().strip('.').strip()
    if line in admissible:
        return line, 'exact'
    norm = {' '.join(a.lower().split()): a for a in admissible}
    key = ' '.join(line.lower().split())
    if key in norm:
        return norm[key], 'normalized'
    close = difflib.get_close_matches(key, list(norm), n=1, cutoff=0.6)
    if close:
        return norm[close[0]], 'closest'
    return line, 'unmatched'


class AlfReAct:
    def __init__(self, envmod, llm, demos, temperature, max_tokens=512):
        self.env, self.llm, self.demos, self.temperature, self.max_tokens = envmod, llm, demos, temperature, max_tokens

    def prompt(self, state, guide):
        sys_p = ALF_SYSTEM + (f'\n\n# Guide\n{guide}' if guide else '')
        adm = '\n'.join(state['admissible'])
        user = (f"{self.env.demos_block(self.demos)}Here is the task.\n"
                f"{self.env.transcript(state['init_obs'], state['steps'])}\n\nADMISSIBLE ACTIONS:\n{adm}\n\n"
                'Think, then give the next action.')
        return sys_p, user

    def act(self, state, guide, seed):
        sys_p, user = self.prompt(state, guide)
        raw = self.llm.chat(sys_p, user, n=1, temperature=self.temperature, max_tokens=self.max_tokens, seed=seed)[0]
        action, how = alf_ground(last_action_text(raw), state['admissible'])
        return action, dict(raw=raw, think=think_of(raw), grounding=how)


class AlfScore:
    """The thought-free actor of rl3 (--actor score): the admissible commands are scored right after the prompt and the
    action is sampled from that distribution (boost/models.py Policy with boost.envs.alfworld.policy_prompt). A method's
    guide goes in the system prompt, as for AlfReAct; with no guide and no demonstration this is rl3's base actor."""

    def __init__(self, envmod, llm, demos):
        self.env, self.llm, self.demos = envmod, llm, demos

    def prompt(self, state, guide):
        sys_p, user = self.env.policy_prompt(state, self.demos, ())
        return sys_p + (f'\n\n# Guide\n{guide}' if guide else ''), user

    def dist(self, state, guide):
        """Probabilities over state['admissible']."""
        import math
        sys_p, user = self.prompt(state, guide)
        lp = [x if math.isfinite(x) else -1e9 for x in self.llm.score_many(sys_p, [user], list(state['admissible']))[0]]
        m = max(lp)
        w = [math.exp(max(x - m, -50.0)) for x in lp]
        z = sum(w)
        return [x / z for x in w]

    def act(self, state, guide, seed):
        import random
        p = self.dist(state, guide)
        j = random.Random(seed).choices(range(len(p)), weights=p)[0]
        top = max(range(len(p)), key=lambda i: p[i])
        return state['admissible'][j], dict(p=round(p[j], 5), top=state['admissible'][top], think='')


# ---- WebArena -----------------------------------------------------------------------------------------------------------
WEB_FORMAT = ('\n\nThink about the current page and the next step, then give exactly one action. Sending a message ends '
              'the task, so only do it once you have the final answer (or once you have completed the requested change).'
              '\n\n# Output format\nThink: <your reasoning about the current page and the next step>\n'
              "Action: <exactly one action call, e.g. click('42')>")


def first_call(text):
    """The first complete call (balanced parentheses, quotes respected) in text (experiment_1 agent.parse_action)."""
    cand = text
    if cand.startswith('python'):
        cand = cand[len('python'):].strip()
    depth, quote, end, escaped = 0, None, None, False
    for i, ch in enumerate(cand):
        if quote:
            if escaped:
                escaped = False
            elif ch == '\\':
                escaped = True
            elif ch == quote:
                quote = None
        elif ch in '\'"':
            quote = ch
        elif ch == '(':
            depth += 1
        elif ch == ')':
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    return (cand[:end] if end else (cand.splitlines() or [''])[0]).strip()


class WebReAct:
    def __init__(self, envmod, llm, demos, temperature, max_tokens=1024):
        self.env, self.llm, self.demos, self.temperature, self.max_tokens = envmod, llm, demos, temperature, max_tokens
        self.thoughts = []

    def start(self):
        self.thoughts = []

    def prompt(self, state, guide):
        sys_p = self.env.SYS_POLICY + WEB_FORMAT + (f'\n\n# Guide\n{guide}' if guide else '')
        recent = ''
        if self.thoughts:
            rows = self.thoughts[-5:]
            off = len(self.thoughts) - len(rows)
            recent = 'YOUR RECENT THOUGHTS:\n' + '\n'.join(f'{off + i + 1}. {t[:300]}' for i, t in enumerate(rows)) + '\n\n'
        user = (f'{self.env.demos_block(self.demos)}Here is the task.\n{self.env.state_text(state)}\n\n{recent}'
                'Think, then give the next action.')
        return sys_p, user

    def act(self, state, guide, seed):
        sys_p, user = self.prompt(state, guide)
        raw = self.llm.chat(sys_p, user, n=1, temperature=self.temperature, max_tokens=self.max_tokens, seed=seed)[0]
        call = first_call(last_action_text(raw))
        action = self.env.repair_action(call, state['axtree'])
        think = think_of(raw)
        self.thoughts.append(think.replace('\n', ' '))
        return action or self.env.FALLBACK_ACTION, dict(raw=raw, think=think, parsed=call, valid=action is not None)
