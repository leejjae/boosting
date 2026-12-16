"""The feedback writer of boosting (ver1/boost2.py; also used by the RL code ver1/rl2.py, ver1/rl_room.py).

Each round the writer LLM sees the steps of B_k (the state, the expert action, the environment's response to it and
the wrong action the current ensemble prefers) and writes ONE lesson in the format Situation / Action / Evidence.
The LLM only proposes text; whether a feedback is used is decided by the line search.
"""
import re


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


B2_HEAD = """You are studying expert demonstrations in an environment. A model that imitates the expert failed to predict the expert's action at the steps below. Your note will be put in the model's prompt at EVERY step of OTHER tasks of the same environment.

{steps}

"""
B2_FORMAT = """Write ONE lesson that would make the model choose the expert's action in situations like these, in exactly this format:
Situation: <a condition that can be checked from what is observed>
Action: <the kind of action to take>; <the kind of action not to take>
Evidence: <one line: how the environment responded in the demonstrations>
"""
B2_LABELS = ('situation', 'action', 'evidence')
B2_RULES = """Rules:
- One lesson only. If the steps show different mistakes, write the one that is common to the most steps.
- Do not write values that belong to one task (object numbers, locations, names, ids). Facts that hold in the whole environment are allowed.
- Do not mention step numbers or these examples.
Output only the 3 lines."""


def b2_step_text(i, situation, expert_action, response=None, wrong_action=None, response_chars=600):
    """One step of B_k as the writer sees it: the state, the expert action, the environment's response to it and the
    wrong action the model gave the highest probability."""
    s = f'### Step {i}\n{situation}\nEXPERT ACTION: {expert_action}'
    if response:
        r = ' '.join(str(response).split())
        s += f'\nRESPONSE TO THE EXPERT ACTION: {r[:response_chars]}' + (' ...' if len(r) > response_chars else '')
    if wrong_action is not None:
        s += f"\nMODEL'S WRONG CHOICE: {wrong_action}"
    return s


def b2_prompt(step_texts):
    return B2_HEAD.format(steps='\n\n'.join(step_texts)) + B2_FORMAT + B2_RULES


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


def b2_traj_prompt(trajectory_texts, step_texts):
    return (B2_TRAJ_HEAD.format(trajectories='\n\n'.join(trajectory_texts),
                                steps='\n\n'.join(t.replace('### Step', '### Marked step', 1) for t in step_texts))
            + B2_FORMAT + B2_RULES)


def b2_well_formed(text):
    """The three labels, each at the start of a line and in order."""
    pat = r'\s*' + r'.*\n\s*'.join(rf'{l}\s*:' for l in B2_LABELS)
    return bool(re.match(pat, text or '', re.I | re.S)) and len((text or '').strip().splitlines()) <= len(B2_LABELS) + 2
