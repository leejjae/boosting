"""ALFWorld: a lean TextWorld wrapper and the prompts of the policy and the world model.

State s = the interaction record of the current episode: the initial observation (room + task), the executed actions
with their observations, and the admissible commands of the current state. The policy's class set (spec_ver1 3.2,
"그 state에서 고를 수 있는 action") is the admissible command list; the world model's target is the observation
text the environment returns (spec_ver2 3.1).

The environment is run with the official handcoded expert attached only when demonstrations are generated (train
split, training_method=dagger); evaluation episodes (valid_unseen) carry no expert and no reward reaches any role.
"""
import os
import re

SYS_POLICY = ('Interact with a household to solve a task. Each turn you output exactly one action, copied from the '
              'admissible actions.')
SYS_WM = 'You simulate a text-based household environment. Given the interaction so far and an action, you write the observation the environment returns.'
DROP_COMMANDS = {'help'}
TASK_TYPES = ('pick_and_place_simple', 'look_at_obj_in_light', 'pick_clean_then_place_in_recep',
              'pick_heat_then_place_in_recep', 'pick_cool_then_place_in_recep', 'pick_two_obj_and_place')
_TASK_RE = re.compile(r'your task is to:\s*(.+?)\s*$', re.IGNORECASE | re.MULTILINE)
# The alfworld package sets ALFWORLD_DATA to ~/.cache/alfworld when it is imported; fix the default first.
os.environ.setdefault('ALFWORLD_DATA', '/workspace/alfworld_data')


def data_root():
    return os.environ['ALFWORLD_DATA']


def config(expert=False):
    D = data_root()
    method = 'dagger' if expert else 'dqn'
    return {
        'dataset': {'data_path': f'{D}/json_2.1.1/train', 'eval_id_data_path': f'{D}/json_2.1.1/valid_seen',
                    'eval_ood_data_path': f'{D}/json_2.1.1/valid_unseen', 'num_train_games': -1, 'num_eval_games': -1},
        'logic': {'domain': f'{D}/logic/alfred.pddl', 'grammar': f'{D}/logic/alfred.twl2'},
        'env': {'type': 'AlfredTWEnv', 'task_types': [1, 2, 3, 4, 5, 6], 'goal_desc_human_anns_prob': 0.0,
                'domain_randomization': False, 'expert_type': 'handcoded', 'regen_game_files': False},
        'general': {'training_method': method, 'training': {'batch_size': 1}, 'evaluate': {'batch_size': 1}},
        'dagger': {'training': {'max_nb_steps_per_episode': 1000}},
        'rl': {'training': {'max_nb_steps_per_episode': 1000}},
    }


def task_type_of(gamefile):
    name = gamefile.replace('\\', '/').split('json_2.1.1/')[-1].split('/')[1]
    for t in TASK_TYPES:
        if name.startswith(t + '-'):
            return t
    raise ValueError(gamefile)


def strip_banner(ob):
    parts = (ob or '').split('\n\n')
    if parts and 'Welcome to TextWorld' in parts[0]:
        parts = parts[1:]
    return '\n'.join(p.strip() for p in parts if p.strip())


class AlfFactory:
    """Builds AlfredTWEnv once per process (it walks the data directory) and pins one game per episode."""

    def __init__(self, split='eval_out_of_distribution', expert=False):
        from alfworld.agents.environment import get_environment
        self.expert = expert
        self._tw = get_environment('AlfredTWEnv')(config(expert), train_eval=split)
        self.game_files = sorted(self._tw.game_files)

    def make(self, gamefile, step_limit=30):
        path = gamefile if os.path.isabs(gamefile) else os.path.join(data_root(), gamefile)
        self._tw.game_files = [path]
        self._tw.num_games = 1
        return AlfEnv(self._tw.init_env(batch_size=1), step_limit, self.expert)


class AlfEnv:
    def __init__(self, env, step_limit, expert):
        self._env, self.step_limit, self.expert = env, step_limit, expert
        self.steps, self.won, self.done = 0, False, False
        self._infos = None

    def reset(self):
        obs, infos = self._env.reset()
        self._infos, self.steps, self.won, self.done = infos, 0, False, False
        return strip_banner(obs[0]), self.admissible()

    def admissible(self):
        return [c for c in self._infos['admissible_commands'][0] if c not in DROP_COMMANDS]

    def expert_action(self):
        assert self.expert, 'the expert is attached only for demonstration generation'
        plan = self._infos.get('extra.expert_plan', [[]])[0]
        return plan[0] if plan else None

    def step(self, action):
        obs, _scores, dones, infos = self._env.step([action])
        self._infos = infos
        self.steps += 1
        self.won = bool(infos['won'][0])  # evaluation only; never shown to any role
        self.done = bool(dones[0]) or self.won or (self.step_limit and self.steps >= self.step_limit)
        return (obs[0] or '').strip(), self.admissible()

    def close(self):
        try:
            self._env.close()
        except Exception:
            pass


def goal_of(init_obs):
    m = _TASK_RE.search(init_obs or '')
    return m.group(1).strip() if m else ''


# ---- text --------------------------------------------------------------------------------------------------------
def transcript(init_obs, steps):
    """steps: [(action, observation)] executed so far."""
    lines = [init_obs.strip()]
    for a, o in steps:
        lines.append(f'> {a}')
        lines.append(o.strip())
    return '\n'.join(lines)


def demo_text(demo):
    """A demonstration as a solved transcript (the same format as the current episode)."""
    return transcript(demo['init_obs'], [(s['action'], s['next_obs']) for s in demo['steps']])


def demos_block(demos):
    if not demos:
        return ''
    parts = [f'### Example {i}\n{demo_text(d)}' for i, d in enumerate(demos, 1)]
    return 'Here are examples of solved tasks in this environment.\n\n' + '\n\n'.join(parts) + '\n\n'


def feedback_block(feedbacks):
    feedbacks = [f.strip() for f in feedbacks if f and f.strip()]
    if not feedbacks:
        return ''
    body = '\n\n'.join(feedbacks)
    return f'NOTES:\n{body}\n\nUse the notes when they apply to the current situation.\n\n'


def policy_prompt(state, demos=(), feedbacks=()):
    """(system, user) of pi_theta(a | s, D, f). Layout [demos][episode][admissible][feedback][instruction]: the demos
    and the episode are a prefix shared by every feedback (prefix cache), the feedback sits right before the question."""
    adm = '\n'.join(state['admissible'])
    user = (f"{demos_block(demos)}Here is the task.\n{transcript(state['init_obs'], state['steps'])}\n\n"
            f"ADMISSIBLE ACTIONS:\n{adm}\n\n{feedback_block(feedbacks)}"
            'Output the next action, copied exactly from ADMISSIBLE ACTIONS, and nothing else.')
    return SYS_POLICY, user


def candidates(state):
    return list(state['admissible'])


def wm_prompt(state, action, feedbacks=()):
    """(system, user) of pi_theta(s' | s, a, f) (spec_ver2 2.2); the answer is the observation text."""
    user = (f"Here is the interaction so far.\n{transcript(state['init_obs'], state['steps'])}\n\n"
            f"{feedback_block(feedbacks)}"
            f'The next action is: {action}\n'
            "Write the environment's next observation exactly in the environment's own format. Output only the observation.")
    return SYS_WM, user


def wm_target(next_obs):
    return next_obs.strip()


def render_transition(state, action, next_obs, context_steps=3):
    """Compact transition for the candidate writer (ver2 3.5) and the observation record (ver2 3.9)."""
    recent = state['steps'][-context_steps:]
    ctx = '\n'.join(f'> {a}\n{o}' for a, o in recent) if recent else state['init_obs']
    return f'[recent]\n{ctx}\n[action] {action}\n[observation] {next_obs}'


def record_line(state, action, next_obs):
    return f'"{action}" -> "{next_obs.strip()}"'


# ---- demonstrations ------------------------------------------------------------------------------------------------
def demo_steps(demo):
    """[(state, expert action, class set, observation)] of a stored demonstration (state rebuilt from the record)."""
    out, hist = [], []
    for s in demo['steps']:
        state = dict(init_obs=demo['init_obs'], steps=list(hist), admissible=list(s['admissible']))
        cands = list(s['admissible'])
        if s['action'] not in cands:
            cands.append(s['action'])
        out.append((state, s['action'], cands, s['next_obs']))
        hist.append((s['action'], s['next_obs']))
    return out


def writer_header(state):
    """Trajectory writer context (ver1/boost2.py --writer_context trajectory): the head of one demonstration, the room and the task."""
    return state['init_obs'].strip()


def writer_action(state, action):
    return action


def writer_step(state, action, response, response_chars=200):
    """One expert step of a whole demonstration as the trajectory writer context shows it: the action and what it returned."""
    r = ' '.join(str(response or '').split())
    return f'> {action}\n   {r[:response_chars]}' + (' ...' if len(r) > response_chars else '')


def situation(state, recent=4):
    """The state as shown to the ver1 candidate writer."""
    rows = state['steps'][-recent:]
    ctx = '\n'.join(f'> {a}\n{o}' for a, o in rows)
    skipped = len(state['steps']) - len(rows)
    head = state['init_obs'] + (f'\n... ({skipped} earlier steps)' if skipped else '')
    return f'{head}\n{ctx}'.strip()
