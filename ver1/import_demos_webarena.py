"""WebArena demonstrations for ver1 from published trajectories of stronger agents (no API, no site needed).

Why: pi_theta's own successes (the removed ver1/gen_demos_webarena.py) are trajectories pi_theta already reproduces, so the loss
on them is close to 0 and there is nothing to boost. Here the demonstrator is a stronger model. Both sources are
BrowserGym runs (accessibility-tree object + bid actions), i.e. the observation and action format of
boost/envs/webarena.py; the tree text is produced by the local flatten_axtree_to_str.

  arb  AgentRewardBench (HF dataset McGill-NLP/agent-reward-bench, cleaned/webarena): AgentLab GenericAgent of
       Claude 3.7 Sonnet / GPT-4o / Qwen2.5-VL-72B / Llama-3.3-70B. Kept: every human annotator says Successful, no
       side effect, no looping, AND the official evaluator passed (cum_reward = 1).
  oh   OpenHands BrowsingAgent (HF dataset OpenHandsCommunity/eval-output-webarena): Claude 3.5 Sonnet / GPT-4o.
       Kept: the official evaluator passed (test_result = 1). No human check, and the 2024 run did not restore the
       sites between tasks, so a database-changing (program_html) success is trusted less than an answer/URL success.

A trajectory becomes a demonstration only if it is a non-Lite single-site task and EVERY step is one valid action of
the repo's action set whose bid is on the page shown to pi_theta (first 16000 characters) and no step failed (an
action error that left the page unchanged). noop() steps are dropped (the next action is paired with the page after the wait). The site address of
the source is rewritten to the local one of --site_set, so pages look like the ones pi_theta meets at test time.

  1) convert (network; about 1 GB of arb files pass through --work and are deleted unless --keep_raw; oh is streamed,
     --keep_raw saves the successful eligible lines as --work/oh_raw/<model>.jsonl, which --file reads again)
     /workspace/venvs/webarena/bin/python ver1/import_demos_webarena.py arb --work runs/web_demos_ext
     /workspace/venvs/webarena/bin/python ver1/import_demos_webarena.py oh  --work runs/web_demos_ext
  2) assemble the pool: per site the first K are D (distinct intent templates, most trusted source first), the rest is
     ordered for stage 1 (pool[K:K+10]): one demonstration per not-yet-used template first.
     /workspace/venvs/webarena/bin/python ver1/import_demos_webarena.py assemble --work runs/web_demos_ext --out data/webarena_demos.json
  3) class sets: pi_theta's proposals at every demonstration step (the same call as the removed gen_demos_webarena.py collect;
     needs a pi_theta server, chat requests only). Without this step a class set is the expert action alone (loss 0).
     /workspace/venvs/webarena/bin/python ver1/import_demos_webarena.py propose --demos data/webarena_demos.json --port 8000
"""
import argparse
import ast
import csv
import collections
import json
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from boost.envs import webarena as W  # noqa: E402
from boost.store import atomic_json, now  # noqa: E402

ARB = 'https://huggingface.co/datasets/McGill-NLP/agent-reward-bench/resolve/main'
ARB_MODELS = ('GenericAgent-anthropic_claude-3.7-sonnet', 'GenericAgent-gpt-4o-2024-11-20',
              'GenericAgent-Qwen_Qwen2.5-VL-72B-Instruct', 'GenericAgent-meta-llama_Llama-3.3-70B-Instruct')
OH = 'https://huggingface.co/datasets/OpenHandsCommunity/eval-output-webarena/resolve/main/BrowsingAgent'
OH_MODELS = ('claude-3-5-sonnet-20240620', 'gpt-4o-2024-05-13')
MAX_OBS, MAX_STEPS = 16000, 30
BASE_RE = re.compile(r'^(https?://[^/]+)')


def flatten(tree):
    """Tree text in the local BrowserGym format. Old BrowserGym (OpenHands 2024) keeps the bid as an AX property named
    browsergym_id; the local flatten reads node['browsergym_id'], so the property is moved to the node first."""
    from browsergym.utils.obs import flatten_axtree_to_str
    for node in tree.get('nodes', []):
        props = node.get('properties')
        if not props:
            continue
        keep = []
        for p in props:
            if p.get('name') == 'browsergym_id':
                v = (p.get('value') or {}).get('value')
                if v is not None and 'browsergym_id' not in node:
                    node['browsergym_id'] = str(v)
            else:
                keep.append(p)
        node['properties'] = keep
    return flatten_axtree_to_str(tree)


def n_calls(action):
    """Number of top-level statements of an action string (None when it is not Python)."""
    try:
        return len(ast.parse(action.strip()).body)
    except SyntaxError:
        return None


def canonical(action):
    """name(arg, ...) with every literal argument written by repr: click("207") -> click('207'), the form of the
    action list in pi_theta's prompt. Otherwise the same action would be a second class next to pi_theta's proposal."""
    try:
        call = ast.parse(action.strip()).body[0].value
        args = [repr(ast.literal_eval(a)) for a in call.args] + [f'{k.arg}={ast.literal_eval(k.value)!r}' for k in call.keywords]
        return f"{call.func.id}({', '.join(args)})"
    except (SyntaxError, ValueError, AttributeError, IndexError):
        return action


LISTED = {'click', 'fill', 'select_option', 'press', 'hover', 'scroll', 'go_back', 'goto', 'send_msg_to_user'}  # W.ACTION_HELP


def eligible_tasks():
    """{task id: config} of the demonstration pool of spec_ver1: single-site, not in Lite, evaluator not broken."""
    raw = W.configs('full')
    return {t: raw[t] for site in W.SITES for t in W.nonlite_task_ids(site)}


def build(conf, goal, frames, actions, local_base, source, extra):
    """frames[i] = dict(url, axtree, error) observed before actions[i]; frames[-1] = the page after the last action.
    Returns (demonstration, None) or (None, reason)."""
    site = conf['sites'][0]
    frames, actions = list(frames), [(a or '').strip() for a in actions]
    i = 0
    while i < len(actions):  # a wait: the next action was chosen on the page after it
        if re.match(r'^noop\(\s*\d*\s*\)$', actions[i]):
            del actions[i], frames[i]
        else:
            i += 1
    if not actions:
        return None, 'no action'
    if len(actions) > MAX_STEPS:
        return None, 'too long'
    if any(f is None or not f.get('axtree') or not f.get('url') for f in frames):
        return None, 'missing observation'
    m = BASE_RE.match(frames[0]['url'])
    src_base = m.group(1)

    def loc(text):  # some sources configured the site address with a trailing slash: //path -> /path
        return (text or '').replace(src_base + '//', local_base + '/').replace(src_base, local_base)
    goal = loc(goal).strip()
    steps, history = [], []
    for t, a in enumerate(actions):
        f, g = frames[t], frames[t + 1]
        if BASE_RE.match(f['url']).group(1) != src_base:
            return None, 'left the site'
        ax = loc(f['axtree'])
        state = dict(goal=goal, url=loc(f['url']), title=W.page_title(ax), axtree=ax[:MAX_OBS], axtree_full_chars=len(ax),
                     error=(f.get('error') or '')[:300], history=list(history))
        if n_calls(a) != 1:
            return None, 'several actions in one step' if (n_calls(a) or 0) > 1 else 'unparsable action'
        act = W.repair_action(canonical(loc(a)), state['axtree'])
        if act is None:
            return None, ('bid beyond the visible tree' if W.repair_action(loc(a), ax) else 'action outside the action set')
        nax = loc(g['axtree'])
        # a click that navigates reports a 500 ms timeout although it worked; only an error that left the page as it was
        # is a failed action
        if g.get('error') and loc(g['url']) == state['url'] and W.content_lines(nax) == W.content_lines(ax):
            return None, 'failed action (error, page unchanged)'
        steps.append(dict(state=state, action=act, candidates=[], next_url=loc(g['url']),
                          next_text=W.reaction(ax, loc(g['url']), nax, g.get('error') or '')))
        history.append(dict(action=act, element=W.element_of(act, state['axtree']), url=state['url']))
    lite_tpl = {c['intent_template_id'] for c in W.configs('lite').values()}
    return dict(id=f"{site}:{conf['task_id']}", task_id=conf['task_id'], site=site, goal=goal,
                intent_template_id=conf['intent_template_id'], eval_types=conf['eval']['eval_types'], steps=steps,
                n_steps=len(steps), source=source, lite_template=conf['intent_template_id'] in lite_tpl,
                source_site_address=src_base, **extra), None


def local_bases(site_set):
    urls = W.setup(8000, site_set)  # site URLs of the container set; nothing is contacted
    return {s: BASE_RE.match(urls[s.upper()]).group(1) for s in W.SITES}


def save(work, name, demo):
    atomic_json(work / 'converted' / demo['site'] / f"task_{demo['task_id']:04d}__{name}.json", demo)


# ---- AgentRewardBench ------------------------------------------------------------------------------------------------
def arb(args):
    tasks, bases = eligible_tasks(), local_bases(args.site_set)
    raw_dir = args.work / 'arb_raw'
    raw_dir.mkdir(parents=True, exist_ok=True)
    ann = raw_dir / 'annotations.csv'
    if not ann.exists():
        urllib.request.urlretrieve(f'{ARB}/data/annotations.csv', ann)
    lab = collections.defaultdict(list)
    for r in csv.DictReader(ann.open()):
        if r['benchmark'] == 'webarena':
            lab[int(r['task_id'].split('.')[1]), r['model_name']].append(r)
    why = collections.Counter()
    for (tid, model), rows in sorted(lab.items()):
        if tid not in tasks or model not in ARB_MODELS:
            continue
        if not all(r['trajectory_success'] == 'Successful' for r in rows):
            why['human: not successful'] += 1
            continue
        if any(r['trajectory_side_effect'] == 'Yes' or r['trajectory_looping'] == 'Yes' for r in rows):
            why['human: side effect or looping'] += 1
            continue
        f = raw_dir / f'{model}.{tid}.json'
        if not f.exists():
            cached = args.cache / f.name if args.cache else None
            if cached and cached.exists():
                f = cached
            else:
                urllib.request.urlretrieve(f'{ARB}/cleaned/webarena/{model}/{model}_on_webarena/webarena.{tid}.json', f)
        d = json.loads(f.read_text())
        if f.parent == raw_dir and not args.keep_raw:
            f.unlink()
        reward = (d.get('summary_info') or {}).get('cum_reward')
        if not reward or reward < 1:
            why['official evaluator: failed'] += 1
            continue
        frames = [dict(url=s['url'], axtree=flatten(s['axtree_obj']) if s.get('axtree_obj') else '',
                       error=s.get('last_action_error') or '') for s in d['steps']]
        actions = [s.get('action') for s in d['steps']]
        if actions and not actions[-1]:  # the last record is the final observation
            actions = actions[:-1]
        else:  # no final observation was saved
            why['no final observation'] += 1
            continue
        demo, reason = build(tasks[tid], d['goal'], frames, actions, bases[tasks[tid]['sites'][0]], 'arb',
                             dict(demonstrator=model.replace('GenericAgent-', ''), verified='human+official',
                                  annotators=len(rows), optimality=min(
                                      int(r['trajectory_optimality'][0]) if r['trajectory_optimality'][:1].isdigit() else 0
                                      for r in rows)))  # 4 = completely optimal ... 1 = complete failure
        why[reason or 'kept'] += 1
        if demo:
            save(args.work, f'arb_{model}', demo)
            print(f"kept {demo['id']} {model} steps={demo['n_steps']}", flush=True)
    print('arb:', dict(why))


# ---- OpenHands -------------------------------------------------------------------------------------------------------
def oh(args):
    tasks, bases = eligible_tasks(), local_bases(args.site_set)
    raw_dir = args.work / 'oh_raw'
    raw_dir.mkdir(parents=True, exist_ok=True)
    for model in args.models:
        why = collections.Counter()
        if args.keep_raw and not args.file and (raw_dir / f'{model}.jsonl').exists():
            (raw_dir / f'{model}.jsonl').unlink()
        url = f'{OH}/{model}_maxiter_15_N_v1.0/output.jsonl'
        src = open(args.file, 'rb') if args.file else subprocess.Popen(
            ['curl', '-sL', '--retry', '5', '--retry-delay', '10', url], stdout=subprocess.PIPE).stdout
        for line in src:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                why['bad line'] += 1
                continue
            tid = int(str(r.get('instance_id', '')).rsplit('.', 1)[-1])
            if tid not in tasks:
                continue
            if not r.get('test_result') or float(r['test_result']) < 1:
                why['official evaluator: failed'] += 1
                continue
            if r.get('error'):
                why['run error'] += 1
                continue
            if args.keep_raw and not args.file:
                with open(raw_dir / f'{model}.jsonl', 'ab') as out:
                    out.write(line + b'\n')
            frames, actions = [None], []
            for a, o in r['history']:
                if a.get('action') != 'browse_interactive':
                    continue
                ex = o.get('extras') or {}
                actions.append(a['args'].get('browser_actions', ''))
                frames.append(None if not ex.get('axtree_object') else dict(
                    url=ex.get('url'), axtree=flatten(ex['axtree_object']), error=ex.get('last_browser_action_error') or ''))
            demo, reason = build(tasks[tid], r['instruction'], frames, actions, bases[tasks[tid]['sites'][0]], 'oh',
                                 dict(demonstrator=model, verified='official'))
            why[reason or 'kept'] += 1
            if demo:
                save(args.work, f'oh_{model}', demo)
                print(f"kept {demo['id']} {model} steps={demo['n_steps']}", flush=True)
        print(f'oh {model}:', dict(why), flush=True)


# ---- pool ------------------------------------------------------------------------------------------------------------
RANK = ['claude-3.7-sonnet', 'claude-3-5-sonnet', 'gpt-4o', 'Qwen2.5-VL-72B', 'Llama-3.3-70B']


def trust(d):
    """0 = human + official evaluator, 1 = official evaluator on an answer/URL check, 2 = official evaluator on a
    database check of a site that was not restored between tasks."""
    if d['source'] == 'arb':
        return 0
    return 2 if 'program_html' in d['eval_types'] else 1


def order(d):
    """Most trusted first; then trajectories no annotator rated below 'completely optimal', that do not scroll on and
    on and that use only the actions listed in pi_theta's prompt; then templates that are not in Lite; then the
    stronger demonstrator; then the shorter trajectory."""
    model = next((i for i, m in enumerate(RANK) if m in d['demonstrator']), len(RANK))
    names = [s['action'].split('(', 1)[0] for s in d['steps']]
    rough = d.get('optimality', 4) < 4 or names.count('scroll') > 3 or bool(set(names) - LISTED)
    return (trust(d), rough, d['lite_template'], model, d['n_steps'], d['task_id'])


def assemble(args):
    groups, report = {}, {}
    for site in W.SITES:
        best = {}
        for f in sorted((args.work / 'converted' / site).glob('*.json')):
            d = json.loads(f.read_text())
            if d['task_id'] not in best or order(d) < order(best[d['task_id']]):  # one trajectory per task
                best[d['task_id']] = d
        rest = sorted(best.values(), key=order)
        # D: distinct templates; within a trust level a trajectory of two steps shows little and one of a single step
        # less, so those come last
        D, used = [], set()
        for d in sorted(rest, key=lambda d: order(d)[:2] + (max(0, 3 - d['n_steps']),) + order(d)[2:]):
            if len(D) < args.K and d['intent_template_id'] not in used:
                D.append(d)
                used.add(d['intent_template_id'])
        rest = [d for d in rest if d not in D]
        # after D: k-th trajectory of a template in round k, templates of D last within a round
        seen = collections.Counter()
        keyed = []
        for d in rest:
            keyed.append(((seen[d['intent_template_id']], d['intent_template_id'] in used) + order(d), d))
            seen[d['intent_template_id']] += 1
        groups[site] = D + [d for _, d in sorted(keyed, key=lambda x: x[0])]
        report[site] = dict(n=len(groups[site]), D=[d['id'] for d in D],
                            by_trust=dict(sorted(collections.Counter(trust(d) for d in groups[site]).items())),
                            templates=len({d['intent_template_id'] for d in groups[site]}))
        print(site, json.dumps(report[site]))
    atomic_json(args.out, dict(
        env='webarena', seed=0, created_utc=now(), K=args.K,
        source='non-Lite single-site WebArena tasks; successful trajectories of stronger agents: AgentRewardBench '
               '(human + official evaluator) and OpenHands BrowsingAgent (official evaluator); ver1/import_demos_webarena.py',
        groups=groups))


def propose(args):
    from boost.llm import LLM
    pool = json.loads(args.demos.read_text())
    llm = LLM.from_port(args.port, read_cache=not args.no_read_cache)
    for site, demos in pool['groups'].items():
        for d in demos[:args.first] if args.first else demos:
            for t, s in enumerate(d['steps']):
                if s.get('candidates'):
                    continue
                cands, _ = W.propose(llm, s['state'], (), n=args.proposals, temperature=0.7,
                                     seed=(args.seed + d['task_id'] * 101) * 1000 + t + 1)
                s['candidates'] = cands
            atomic_json(args.demos, pool)  # resumable
            hit = sum(s['action'] in s['candidates'] for s in d['steps'])
            print(f"{d['id']}: expert action among the proposals at {hit}/{d['n_steps']} steps", flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('arb', 'oh'):
        c = sub.add_parser(name)
        c.add_argument('--work', type=Path, required=True)
        c.add_argument('--site_set', default='b', help='container set whose site addresses replace the source addresses')
    sub.choices['arb'].add_argument('--cache', type=Path, default=None, help='directory of already downloaded <model>.<task>.json')
    for name in ('arb', 'oh'):
        sub.choices[name].add_argument('--keep_raw', action='store_true', help='keep the downloaded trajectories in --work')
    sub.choices['oh'].add_argument('--models', nargs='+', default=list(OH_MODELS))
    sub.choices['oh'].add_argument('--file', default=None, help='a local output.jsonl (with one --models) instead of streaming')
    a = sub.add_parser('assemble')
    a.add_argument('--work', type=Path, required=True)
    a.add_argument('--out', type=Path, default=Path('data/webarena_demos.json'))
    a.add_argument('--K', type=int, default=3)
    q = sub.add_parser('propose')
    q.add_argument('--demos', type=Path, default=Path('data/webarena_demos.json'))
    q.add_argument('--port', type=int, default=8000)
    q.add_argument('--proposals', type=int, default=5)
    q.add_argument('--seed', type=int, default=42)
    q.add_argument('--first', type=int, default=None, help='only the first n demonstrations of each site')
    q.add_argument('--no_read_cache', action='store_true')
    args = p.parse_args()
    dict(arb=arb, oh=oh, assemble=assemble, propose=propose)[args.cmd](args)


if __name__ == '__main__':
    main()
