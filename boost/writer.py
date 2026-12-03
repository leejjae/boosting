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


def v2_prompt(transition_texts):
    return V2_PROMPT.format(transitions='\n\n'.join(f'### Transition {i}\n{t}' for i, t in enumerate(transition_texts, 1)))


def v2_well_formed(text):
    return bool(V2_FORMAT.search(text or ''))


def record_text(lines):
    """Observation record (spec_ver2 3.9): the executed actions and the responses as they were observed."""
    return 'Observed earlier in this environment:\n' + '\n'.join(f'- {l}' for l in lines)
