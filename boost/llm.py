"""vLLM client for both versions: chat generation, sequence log-probs (policy), per-token top-k log-probs (world model).

Every probability is a forward of the same frozen model pi_theta (Qwen3-32B-AWQ, thinking off). The prompt is the
Qwen3 chat template for [system, user] with the generation prompt; the scored text is the assistant message followed
by <|im_end|>.

  score_many(sys, users, actions)   [[log pi(a + <|im_end|> | prompt_b) for a in actions] for b]   (policy, spec 3.1)
  score_after(sys, user, lead, answers)   the same after an assistant text `lead` (the thought of a ReAct-form
                                    policy, boost/think.py)
  token_dists(sys, users, target)   per position of target + <|im_end|>: the observed token's log-prob and the
                                    top-k of the next-token distribution                          (world model, ver2 3.3)

Transport (adapted from jitrl-release experiments/alfworld_ace_sd/seq_scorer.py): with read_cache=True each sequence
is sent alone with vllm_xargs={"read_prefix_cache": 1} (needs scripts/vllm_serve_prompt_cache.py and
--enable-prompt-tokens-details); the shared context is read from the prefix cache and only the tail is computed.
A position whose log-prob was not computed in the request (served from the cache) is taken from a sibling request
with the identical token prefix, otherwise the sequence is recomputed with a full prefill. read_cache=False sends one
batched request (always a full prefill).
"""
import json
import math
import os
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

END_TOKEN = '<|im_end|>'
END_TOKEN_ID = 151645  # Qwen3 tokenizer; checked at runtime
MODEL = os.environ.get('BOOST_MODEL', 'qwen3-32b')


def render_chat_prefix(sys_prompt, user_prompt):
    """Qwen3 chat template output for [system, user] with add_generation_prompt=True, enable_thinking=False."""
    return (f'<|im_start|>system\n{sys_prompt}<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n'
            '<|im_start|>assistant\n<think>\n\n</think>\n\n')


class ScoringError(RuntimeError):
    pass


def _entry_logprob(entry, tok):
    hit = (entry or {}).get(str(tok), (entry or {}).get(tok))
    if hit is None:
        return None
    return hit['logprob'] if isinstance(hit, dict) else float(hit)


def _entry_topk(entry, k):
    """{token_id: logprob} of the top-k entries (vLLM adds the prompt token itself, with its rank, to the top-k)."""
    out = []
    for key, v in (entry or {}).items():
        lp = v['logprob'] if isinstance(v, dict) else float(v)
        rank = v.get('rank') if isinstance(v, dict) else None
        out.append((int(key), lp, rank))
    out.sort(key=lambda x: -x[1])
    top = {}
    for tid, lp, rank in out:
        if rank is not None and rank > k:
            continue
        top[tid] = lp
        if len(top) >= k:
            break
    return top


class LLM:
    def __init__(self, base_url, model=MODEL, timeout=900, retries=5, retry_sleep=5, read_cache=True, workers=32):
        host = base_url.rstrip('/')
        self.host = host[:-3] if host.endswith('/v1') else host
        self.model, self.timeout, self.retries, self.retry_sleep = model, timeout, retries, retry_sleep
        self.read_cache = read_cache
        self.stats = dict(requests=0, sequences=0, prompt_tokens=0, tokenize_calls=0, cached_tokens=0, cache_fallbacks=0,
                          warmups=0, reused_positions=0, chat_calls=0, chat_prompt_tokens=0, chat_completion_tokens=0,
                          complete_calls=0, boundary_moved=0)
        self._tok_cache = {}
        self._pool = ThreadPoolExecutor(max_workers=workers)
        self._lock = threading.Lock()

    @classmethod
    def from_port(cls, port, **kw):
        return cls(f'http://localhost:{port}/v1', **kw)

    # ---- transport -------------------------------------------------------------------------------------------
    def _post(self, path, body):
        last = None
        for attempt in range(self.retries):
            try:
                req = urllib.request.Request(self.host + path, data=json.dumps(body).encode(),
                                             headers={'Content-Type': 'application/json'}, method='POST')
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:  # a 400 (e.g. context length) will not succeed on retry
                msg = e.read().decode(errors='replace')[:2000]
                if e.code == 400:
                    raise ScoringError(f'{path} HTTP 400: {msg}')
                last = RuntimeError(f'HTTP {e.code}: {msg}')
            except Exception as e:  # transport errors only; the response content is never regenerated
                last = e
            time.sleep(self.retry_sleep * (attempt + 1))
        raise ScoringError(f'{path} failed after {self.retries} attempts: {last!r}')

    def _count(self, **kw):
        with self._lock:
            for k, v in kw.items():
                self.stats[k] += v

    # ---- chat generation -------------------------------------------------------------------------------------
    def chat(self, sys_prompt, user_prompt, n=1, temperature=0.0, max_tokens=512, seed=None, stop=None):
        """[text] of n samples (thinking off)."""
        messages = ([{'role': 'system', 'content': sys_prompt}] if sys_prompt else []) + [{'role': 'user', 'content': user_prompt}]
        body = dict(model=self.model, messages=messages, n=n, temperature=temperature, max_tokens=max_tokens,
                    chat_template_kwargs={'enable_thinking': False})
        if seed is not None:
            body['seed'] = int(seed)
        if stop:
            body['stop'] = stop
        res = self._post('/v1/chat/completions', body)
        u = res.get('usage') or {}
        self._count(chat_calls=1, chat_prompt_tokens=u.get('prompt_tokens', 0) or 0,
                    chat_completion_tokens=u.get('completion_tokens', 0) or 0)
        choices = sorted(res['choices'], key=lambda c: c['index'])
        return [(c['message'].get('content') or '') for c in choices]

    def complete(self, prefix_text, n=1, temperature=0.0, max_tokens=200, seed=None, stop=None):
        """[text] of n continuations of a raw prompt: the chat prefix plus the assistant text written so far (thinking
        off, as chat). Used to sample the action that follows a thought (boost/think.py)."""
        body = dict(model=self.model, prompt=[self.tokenize(prefix_text)], n=n, temperature=temperature, max_tokens=max_tokens)
        if seed is not None:
            body['seed'] = int(seed)
        if stop:
            body['stop'] = stop
        res = self._post('/v1/completions', body)
        self._count(complete_calls=1)
        choices = sorted(res['choices'], key=lambda c: c['index'])
        return [(c.get('text') or '') for c in choices]

    # ---- tokenization ----------------------------------------------------------------------------------------
    def tokenize(self, text):
        with self._lock:
            hit = self._tok_cache.get(text)
        if hit is not None:
            return hit
        toks = self._post('/tokenize', dict(model=self.model, prompt=text, add_special_tokens=False))['tokens']
        with self._lock:
            self.stats['tokenize_calls'] += 1
            self._tok_cache[text] = toks
            while len(self._tok_cache) > 8192:
                self._tok_cache.pop(next(iter(self._tok_cache)))
        return toks

    def count_tokens(self, text):
        return len(self.tokenize(text))

    def sequence(self, sys_prompt, user_prompt, answer):
        """(ids of prefix + answer + <|im_end|>, index of the first answer token)."""
        prefix_text = render_chat_prefix(sys_prompt, user_prompt)
        prefix = self.tokenize(prefix_text)
        full = self.tokenize(prefix_text + answer + END_TOKEN)
        if full[:len(prefix)] != prefix:
            raise ScoringError(f'token boundary moved for answer {answer[:80]!r}')
        if full[-1] != END_TOKEN_ID or len(full) < len(prefix) + 1:
            raise ScoringError(f'bad answer/end tokens for {answer[:80]!r}')
        return full, len(prefix)

    # ---- sequence log-probs (policy) -------------------------------------------------------------------------
    def score(self, sys_prompt, user_prompt, actions):
        return self.score_many(sys_prompt, [user_prompt], actions)[0]

    def score_many(self, sys_prompt, user_prompts, actions):
        """[[log pi(a + <|im_end|> | prompt_b) for a in actions] for prompt_b in user_prompts] (not renormalized)."""
        seqs = list(self._pool.map(lambda ua: self.sequence(sys_prompt, ua[0], ua[1]),
                                   [(u, a) for u in user_prompts for a in actions]))
        dists = self._positions(seqs, topk=0)
        scores = []
        for d in dists:
            total = sum(lp for lp, _ in d)
            scores.append(total if math.isfinite(total) else -math.inf)
        self._count(sequences=len(seqs), prompt_tokens=sum(len(s) for s, _ in seqs))
        n = len(actions)
        return [scores[b * n:(b + 1) * n] for b in range(len(user_prompts))]

    def sequence_after(self, sys_prompt, user_prompt, lead, answer):
        """(ids of prefix + lead + answer + <|im_end|>, index of the first answer token): the answer continues an
        assistant message that already holds `lead`. If the tokenizer merges across the lead/answer boundary, scoring
        starts at the first token that differs (counted in stats['boundary_moved'])."""
        prefix_text = render_chat_prefix(sys_prompt, user_prompt) + lead
        prefix = self.tokenize(prefix_text)
        full = self.tokenize(prefix_text + answer + END_TOKEN)
        if full[-1] != END_TOKEN_ID or len(full) < 2:
            raise ScoringError(f'bad answer/end tokens for {answer[:80]!r}')
        start = len(prefix)
        if full[:start] != prefix:
            start = next((i for i, (a, b) in enumerate(zip(full, prefix)) if a != b), min(len(full), len(prefix)) - 1)
            self._count(boundary_moved=1)
        return full, max(1, min(start, len(full) - 1))

    def score_after(self, sys_prompt, user_prompt, lead, answers):
        """[log pi(answer + <|im_end|> | prompt, assistant text so far = lead) for answer in answers] (not renormalized)."""
        seqs = list(self._pool.map(lambda a: self.sequence_after(sys_prompt, user_prompt, lead, a), answers))
        dists = self._positions(seqs, topk=0)
        scores = []
        for d in dists:
            total = sum(lp for lp, _ in d)
            scores.append(total if math.isfinite(total) else -math.inf)
        self._count(sequences=len(seqs), prompt_tokens=sum(len(s) for s, _ in seqs))
        return scores

    # ---- per-token distributions (world model) ---------------------------------------------------------------
    def token_dists(self, sys_prompt, user_prompts, target, topk=20):
        """For each prompt: dict(ids=[observed token ids of target + <|im_end|>], logprobs=[their log-probs],
        topk=[{token_id: logprob} top-k per position]). One forward per prompt; nothing is generated."""
        seqs = list(self._pool.map(lambda u: self.sequence(sys_prompt, u, target), user_prompts))
        dists = self._positions(seqs, topk=topk)
        out = []
        for (ids, start), d in zip(seqs, dists):
            out.append(dict(ids=ids[start:], logprobs=[lp for lp, _ in d], topk=[t for _, t in d]))
        self._count(sequences=len(seqs), prompt_tokens=sum(len(s) for s, _ in seqs))
        return out

    # ---- shared machinery ------------------------------------------------------------------------------------
    def _request(self, prompts, read_cache, topk):
        body = dict(model=self.model, prompt=prompts, max_tokens=1, temperature=0.0, prompt_logprobs=topk)
        if read_cache:
            body['vllm_xargs'] = {'read_prefix_cache': 1}
        self._count(requests=1)
        return self._post('/v1/completions', body)

    def _parse(self, ids, start, lps, cached, topk):
        """{pos: (logprob of ids[pos], top-k dict)} for every position >= start computed in this request."""
        out = {}
        for pos in range(max(start, cached + 1), len(ids)):
            entry = lps[pos - cached]
            lp = _entry_logprob(entry, ids[pos])
            if lp is None:
                raise ScoringError(f'no logprob for prompt token {ids[pos]} at {pos}')
            out[pos] = (lp, _entry_topk(entry, topk) if topk else None)
        return out

    def _full(self, seq, topk):
        ids, start = seq
        res = self._request([ids], False, topk)
        lps = res['choices'][0].get('prompt_logprobs')
        if not lps or len(lps) != len(ids):
            raise ScoringError('prompt_logprobs missing or of the wrong length (full prefill)')
        return self._parse(ids, start, lps, 0, topk)

    def _computed(self, seq, topk):
        ids, start = seq
        res = self._request([ids], True, topk)
        cached = ((res.get('usage') or {}).get('prompt_tokens_details') or {}).get('cached_tokens')
        if cached is None:
            raise ScoringError('server did not report cached_tokens (start it with scripts/vllm_serve_prompt_cache.py '
                               'and --enable-prompt-tokens-details, or use read_cache=False)')
        lps = res['choices'][0].get('prompt_logprobs')
        if not lps or len(lps) != len(ids) - cached:
            raise ScoringError(f'prompt_logprobs of the wrong length ({None if not lps else len(lps)} for {len(ids)} - {cached})')
        self._count(cached_tokens=cached)
        return self._parse(ids, start, lps, cached, topk)

    def _warm(self, prefix):
        self._count(requests=1, warmups=1)
        self._post('/v1/completions', dict(model=self.model, prompt=[list(prefix)], max_tokens=1, temperature=0.0))

    def _positions(self, seqs, topk):
        """Per sequence: [(logprob, topk or None) for each position from its start]."""
        if not seqs:
            return []
        if not self.read_cache:
            res = self._request([s for s, _ in seqs], False, topk)
            choices = sorted(res['choices'], key=lambda c: c['index'])
            got = [self._parse(ids, start, ch.get('prompt_logprobs'), 0, topk) for (ids, start), ch in zip(seqs, choices)]
            return [[got_i[p] for p in range(start, len(ids))] for (ids, start), got_i in zip(seqs, got)]
        prefixes = list(dict.fromkeys(tuple(ids[:start - 1]) for ids, start in seqs))
        list(self._pool.map(self._warm, prefixes))
        computed = list(self._pool.map(lambda s: self._computed(s, topk), seqs))
        table = {}  # (prompt prefix, answer tokens up to and including pos) -> (logprob, topk) of that last token
        for (ids, start), got in zip(seqs, computed):
            key = tuple(ids[:start])
            for pos, v in got.items():
                table[(key, tuple(ids[start:pos + 1]))] = v
        out = []
        for (ids, start), got in zip(seqs, computed):
            key, row, missing = tuple(ids[:start]), [], False
            for pos in range(start, len(ids)):
                v = got.get(pos)
                if v is None:
                    v = table.get((key, tuple(ids[start:pos + 1])))
                    if v is None:
                        missing = True
                        break
                    self._count(reused_positions=1)
                row.append(v)
            if missing:
                self._count(cache_fallbacks=1)
                full = self._full((ids, start), topk)
                row = [full[p] for p in range(start, len(ids))]
            out.append(row)
        return out
