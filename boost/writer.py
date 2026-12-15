"""Candidate feedback writers (step ② 'propose', spec_ver1 3.5 and spec_ver2 3.5) and observation records (ver2 3.9).

The LLM only proposes text; whether a candidate is used is decided by the gradient check and the line search.
"""
import re

V1_PROMPT = """You are studying expert demonstrations in an environment. A model that imitates the expert failed to predict the expert's action at the steps below. Your note will be shown to the model in OTHER tasks of the same environment.

{steps}

Write ONE note (at most 3 sentences) that would make the model choose the expert's actions in situations like these. The note may record facts about the environment (where things are, how it responds) or describe how the expert behaves. It must be general enough to help in other tasks of this environment, not only at these steps; do not mention step numbers or these specific examples.
Output only the note."""

V2_PROMPT = """You are studying how an environment responds to actions. A model failed to predict the environment's response in the transitions below.

{transitions}

Write ONE description of how this environment responds, general enough to also predict OTHER transitions in this environment, in exactly this format:
Condition: <in what kind of objects or situations>
Action: <when what kind of action is taken>
Result: <only what changes in the observation>
Do not mention the task, success or failure, or what anyone should do. Output only the three lines."""

V2_FORMAT = re.compile(r'condition\s*:.*\n\s*action\s*:.*\n\s*result\s*:', re.I | re.S)


def _clean(text):
    t = (text or '').strip()
    t = re.sub(r'^```\w*\n?|\n?```$', '', t).strip()
    return t


def write_candidates(llm, prompt, n, temperature, seed=None, max_tokens=300):
    outs = llm.chat('', prompt, n=n, temperature=temperature, max_tokens=max_tokens, seed=seed)
    seen, cands = set(), []
    for o in outs:
        t = _clean(o)
        if t and t not in seen:
            seen.add(t)
            cands.append(t)
    return cands, prompt


def v1_step_text(i, situation, expert_action, model_action=None):
    s = f'### Step {i}\n{situation}\nEXPERT ACTION: {expert_action}'
    if model_action is not None:
        s += f'\nMODEL PREFERRED: {model_action}'
    return s


def v1_prompt(step_texts):
    return V1_PROMPT.format(steps='\n\n'.join(step_texts))


# ---- spec_boosting2 3.5: one feedback per round, in a fixed format ------------------------------------------------------
B2_HEAD = """You are studying expert demonstrations in an environment. A model that imitates the expert failed to predict the expert's action at the steps below. Your note will be put in the model's prompt at EVERY step of OTHER tasks of the same environment.

{steps}

"""
B2_RULES = """Rules:
- One lesson only. If the steps show different mistakes, write the one that is common to the most steps.
- Do not write values that belong to one task (object numbers, locations, names, ids). Facts that hold in the whole environment are allowed.
- Do not mention step numbers or these examples.
Output only the {n} line{s}."""
B2_FORMATS = {
    # the default of spec_boosting2 3.5 (3): situation, action, evidence
    'rule_evidence': ("""Write ONE lesson that would make the model choose the expert's action in situations like these, in exactly this format:
Situation: <a condition that can be checked from what is observed>
Action: <the kind of action to take>; <the kind of action not to take>
Evidence: <one line: how the environment responded in the demonstrations>
""", ('situation', 'action', 'evidence')),
    # 6.4 ablation: situation and action, no evidence
    'rule': ("""Write ONE lesson that would make the model choose the expert's action in situations like these, in exactly this format:
Situation: <a condition that can be checked from what is observed>
Action: <the kind of action to take>; <the kind of action not to take>
""", ('situation', 'action')),
    # 6.4 ablation: the environment's response only
    'obs': ("""Write ONE fact about how this environment responds, which would make the model choose the expert's action in situations like these, in exactly this format:
Observation: <one line: how the environment responded in the demonstrations>
""", ('observation',)),
}


def b2_step_text(i, situation, expert_action, response=None, wrong_action=None, response_chars=600):
    """One step of B_k as the writer sees it: the state, the expert action, the environment's response to it and (3.5 (2))
    the wrong action the model gave the highest probability."""
    s = f'### Step {i}\n{situation}\nEXPERT ACTION: {expert_action}'
    if response:
        r = ' '.join(str(response).split())
        s += f'\nRESPONSE TO THE EXPERT ACTION: {r[:response_chars]}' + (' ...' if len(r) > response_chars else '')
    if wrong_action is not None:
        s += f"\nMODEL'S WRONG CHOICE: {wrong_action}"
    return s


def b2_prompt(step_texts, fmt='rule_evidence'):
    body, labels = B2_FORMATS[fmt]
    return (B2_HEAD.format(steps='\n\n'.join(step_texts)) + body
            + B2_RULES.format(n=len(labels), s='' if len(labels) == 1 else 's'))


# --writer_context trajectory (ver1/boost2.py): the marked steps of B_k with the whole trajectory of their tasks -----------
B2_TRAJ_HEAD = """You are studying expert demonstrations in an environment. A model that imitates the expert failed to predict the expert's action at the MARKED steps below. For each task that has a marked step you see its whole expert trajectory (the steps before and after the marked one), and then the details of each marked step. Your note will be put in the model's prompt at EVERY step of OTHER tasks of the same environment.

{trajectories}

{steps}

"""


def b2_trajectory_text(i, header, steps, marked):
    """One task: its head and every expert step (text whose first line is the action); `marked` = {position in steps:
    the number of the marked step}, shown as '>>> MARKED STEP m'."""
    lines = [f'### Task {i}', header]
    for t, text in enumerate(steps):
        lines.append((f'>>> MARKED STEP {marked[t]}\n' if t in marked else '') + text)
    return '\n'.join(lines)


def b2_traj_prompt(trajectory_texts, step_texts, fmt='rule_evidence'):
    body, labels = B2_FORMATS[fmt]
    return (B2_TRAJ_HEAD.format(trajectories='\n\n'.join(trajectory_texts),
                                steps='\n\n'.join(t.replace('### Step', '### Marked step', 1) for t in step_texts)) + body
            + B2_RULES.format(n=len(labels), s='' if len(labels) == 1 else 's'))


def b2_well_formed(text, fmt='rule_evidence'):
    """The labels of the format, each at the start of a line and in order."""
    labels = B2_FORMATS[fmt][1]
    pat = r'\s*' + r'.*\n\s*'.join(rf'{l}\s*:' for l in labels)
    return bool(re.match(pat, text or '', re.I | re.S)) and len((text or '').strip().splitlines()) <= len(labels) + 2


# ---- cross-fitted boosting (ver1/boost_cf.py): whole demonstrations, a free-form note ------------------------------------
CF_PROMPT = """You are studying expert demonstrations in an environment. Below are the complete expert trajectories of {n} tasks. A model that imitates the expert was asked to predict the expert's action at every step: the bracket after each expert action gives the probability the model gave that action and, when the model preferred another action, that action and its probability. Your note will be put in the model's prompt at EVERY step of OTHER tasks of the same environment.

{trajectories}

Write ONE short note (at most 3 sentences) that would make the model choose the expert's action at the steps where it gave the expert's action a low probability. The note must help in other tasks of this environment: write a general lesson about this environment or about how the expert acts, not a solution of these tasks. Do not use values that belong to one task (object numbers, names, ids, typed texts), and do not mention step numbers or these examples.
Output only the note."""
CF_MAX_CHARS = 1200


def cf_mark(p_expert, other=None, p_other=None):
    """The bracket after an expert action: the model's probability of it and, if it preferred another, that one."""
    s = f'model: {p_expert:.2f}'
    if other is not None and p_other is not None and p_other > p_expert:
        s += f'; preferred {other} ({p_other:.2f})'
    return f'[{s}]'


def cf_trajectory_text(i, header, steps):
    """steps: [(step text whose first line ends with the expert action, bracket)]."""
    lines = [f'### Task {i}', header]
    for t, (text, mark) in enumerate(steps, 1):
        first, _, rest = text.partition('\n')
        lines.append(f'{t}. {first}  {mark}' + (f'\n{rest}' if rest else ''))
    return '\n'.join(lines)


def cf_prompt(trajectory_texts):
    return CF_PROMPT.format(n=len(trajectory_texts), trajectories='\n\n'.join(trajectory_texts))


def cf_well_formed(text):
    """A free-form note: not empty, not longer than CF_MAX_CHARS."""
    t = (text or '').strip()
    return bool(t) and len(t) <= CF_MAX_CHARS


def v2_prompt(transition_texts):
    return V2_PROMPT.format(transitions='\n\n'.join(f'### Transition {i}\n{t}' for i, t in enumerate(transition_texts, 1)))


def v2_well_formed(text):
    return bool(V2_FORMAT.search(text or ''))


def record_text(lines):
    """Observation record (spec_ver2 3.9): the executed actions and the responses as they were observed."""
    return 'Observed earlier in this environment:\n' + '\n'.join(f'- {l}' for l in lines)
