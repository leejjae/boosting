"""vLLM OpenAI server with opt-in prefix-cache reading for prompt-logprob requests.

vLLM skips the prefix cache for every request with prompt_logprobs, because positions served from the cache get no
logprobs. A /v1/completions request that sets vllm_xargs={"read_prefix_cache": 1} reads the cache anyway; the client
(experiments/alfworld_ace_sd/seq_scorer.py) must then use only positions >= usage.prompt_tokens_details.cached_tokens
and recompute without the flag otherwise. Requests without the flag are unchanged. Start with the usual api_server
arguments plus --enable-prompt-tokens-details:

  /workspace/venvs/vllm/bin/python scripts/vllm_serve_prompt_cache.py --model Qwen/Qwen3-32B-AWQ ... --enable-prompt-tokens-details
"""
import runpy
import sys

from vllm.entrypoints.openai.completion.protocol import CompletionRequest

_orig = CompletionRequest.to_sampling_params


def to_sampling_params(self, *args, **kwargs):
    params = _orig(self, *args, **kwargs)
    if (self.vllm_xargs or {}).get('read_prefix_cache') and params.prompt_logprobs is not None:
        params.skip_reading_prefix_cache = False
    return params


CompletionRequest.to_sampling_params = to_sampling_params

if __name__ == '__main__':
    sys.argv = ['vllm.entrypoints.openai.api_server'] + sys.argv[1:]
    runpy.run_module('vllm.entrypoints.openai.api_server', run_name='__main__', alter_sys=True)
