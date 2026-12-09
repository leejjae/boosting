"""A deterministic stand-in for boost.llm.LLM: no network, no GPU. Used by the offline baseline tests."""
import json
import re
import zlib


class FakeLLM:
    def __init__(self, model='fake', judge_yes=False):
        self.model, self.judge_yes = model, judge_yes
        self.calls = []
        self.stats = {}

    @staticmethod
    def _h(*parts):
        return zlib.crc32('\x00'.join(map(str, parts)).encode()) / 2 ** 32

    def chat(self, sys_prompt, user_prompt, n=1, temperature=0.0, max_tokens=512, seed=None, stop=None):
        self.calls.append(('chat', (sys_prompt or '')[:40], user_prompt[-80:]))
        if 'Memory Item' in (sys_prompt or ''):  # ReasoningBank extraction
            return ['# Memory Item 1\n## Title Check first\n## Description always\n## Content Look before acting.\n\n'
                    '# Memory Item 2\n## Title Verify\n## Description at the end\n## Content Verify the result.'] * n
        if 'master curator' in user_prompt:  # ACE curator
            return ['{"reasoning": "new", "operations": [{"type": "ADD", "section": "strategies_and_hard_rules", '
                    '"content": "When the target is not visible, open the closed receptacles first."}]}'] * n
        if 'diagnose the current trajectory' in user_prompt:  # ACE reflector
            return ['{"reasoning": "r", "error_identification": "e", "root_cause_analysis": "Hypothesis: x", '
                    '"correct_approach": "c", "key_insight": "When A, do B."}'] * n
        if 'ADMISSIBLE ACTIONS:' in user_prompt:  # ALFWorld actor: pick one admissible line by hash
            adm = user_prompt.split('ADMISSIBLE ACTIONS:\n', 1)[1].split('\n\n', 1)[0].splitlines()
            a = adm[int(self._h(user_prompt, seed) * len(adm))]
            return [f'Think: try {a}.\nAction: {a}'] * n
        if 'ACCESSIBILITY TREE' in user_prompt:  # WebArena actor / proposals: click a bid on the page
            bids = re.findall(r'^\s*\[(\d+)\]', user_prompt.split('ACCESSIBILITY TREE:', 1)[1], re.M)
            outs = []
            # a note (boost/think.py: the ReAct-form teachers) moves the clicked bid; without notes the output is as before
            off = int(self._h(user_prompt.split('NOTES:\n', 1)[1]) * 97) if 'NOTES:\n' in user_prompt else 0
            for k in range(n):
                if 'Think' in (sys_prompt or ''):
                    b = bids[(k + off) % len(bids)] if bids else None
                    outs.append(f"Think: try click('{b}').\nAction: click('{b}')" if bids else "Action: send_msg_to_user('done')")
                else:
                    outs.append(f"click('{bids[(k + (seed or 0)) % len(bids)]}')" if bids else "send_msg_to_user('done')")
            return outs
        if 'Essential Actions' in user_prompt:
            return ['Essential Actions: go to the countertop first.\nActions to Avoid: loops.\nExploration Plan: cabinets.'] * n
        if 'extract the common workflows' in user_prompt:
            return ['Workflow: find object\nWhen to use: always\nSteps:\n1. go to {receptacle} (look)\n2. take {object} (hold)'] * n
        if 'New plan:' in user_prompt:
            return ['Plan: check the cabinets before the countertops.'] * n
        return ['ok'] * n

    def _post(self, path, body):
        msgs = body.get('messages') or []
        text = msgs[-1]['content'] if msgs else ''
        self.calls.append(('post', path, text[:60]))
        if body.get('logprobs') and body.get('max_tokens') == 1:  # YES/NO judge
            yes, no = (-0.1, -2.5) if self.judge_yes else (-2.5, -0.1)
            return {'choices': [{'logprobs': {'content': [{'top_logprobs': [
                {'token': 'YES', 'logprob': yes}, {'token': 'NO', 'logprob': no}, {'token': 'Maybe', 'logprob': -6.0}]}]}}]}
        if body.get('response_format'):  # JitRL step scores: one row per indexed step
            n = len(re.findall(r'^Step \d+:(?! State)', text, re.M))  # ALFWorld ends 'Step N: State', WebArena 'Step: N:'
            allowed = [-3, 0, 3, 6] if 'household' in msgs[0]['content'] else [-1, 0, 2, 3]
            rows = [dict(step=i, action='a', detailed_reasoning='r', score=allowed[i % len(allowed)]) for i in range(n)]
            return {'choices': [{'message': {'content': json.dumps(dict(step_analysis=rows, overall_assessment='x'))},
                                 'finish_reason': 'stop'}]}
        raise AssertionError(f'unexpected request {path}')

    def score_many(self, sys_prompt, user_prompts, actions):
        return [[-1.0 - 3.0 * self._h(u[-200:], a) for a in actions] for u in user_prompts]

    def complete(self, prefix_text, n=1, temperature=0.0, max_tokens=200, seed=None, stop=None):
        """Continuations of an assistant text that ends with 'Action:' (boost/think.py proposals)."""
        self.calls.append(('complete', prefix_text[-60:]))
        if 'ACCESSIBILITY TREE:' in prefix_text:
            bids = re.findall(r'^\s*\[(\d+)\]', prefix_text.split('ACCESSIBILITY TREE:')[-1], re.M)
            return [f" click('{bids[(k + (seed or 0)) % len(bids)]}')" if bids else " send_msg_to_user('done')" for k in range(n)]
        adm = prefix_text.split('ADMISSIBLE ACTIONS:\n')[-1].split('\n\n', 1)[0].splitlines()
        return [' ' + adm[int(self._h(prefix_text, seed, k) * len(adm))] for k in range(n)]

    def score_after(self, sys_prompt, user_prompt, lead, answers):
        """Sharp after a thought, as the real model: the action the thought ends on takes almost all of the mass."""
        self.calls.append(('score_after', lead[-40:]))
        m = re.search(r'try (.+?)\.\nAction:$', lead)
        named = m.group(1) if m else None
        return [(-0.01 if a.strip() == named else -6.0 - 3.0 * self._h(user_prompt[-200:], lead[-80:], a)) for a in answers]


class FakeEmbedder:
    """Deterministic unit vectors from character trigram hashes (no model, no network)."""

    def __call__(self, texts):
        import math
        out = []
        for s in texts:
            v = [0.0] * 64
            s = s.lower()
            for i in range(len(s) - 2):
                v[zlib.crc32(s[i:i + 3].encode()) % 64] += 1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out
