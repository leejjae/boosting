"""CPU embedding server for the ReasoningBank baseline: Qwen/Qwen3-Embedding-8B, mean pooling over the attention mask
and L2 normalization, max 1024 tokens (reasoning-bank WebArena/memory_management.py embed_query_with_qwen).

Runs in the vLLM venv (the baseline venvs have no torch) with the GPUs hidden, one per server, shared by every stream:
  CUDA_VISIBLE_DEVICES= /workspace/venvs/vllm/bin/python baselines/embed_server.py --port 8010
POST /embed {"texts": [...]} -> {"embeddings": [[...], ...], "model": ...};  GET /health -> {"ok": true, ...}
bfloat16 by default (16 GB of RAM instead of 32 GB in float32); --dtype float32 for the original precision.
"""
import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = 'Qwen/Qwen3-Embedding-8B'
REVISION = '1d8ad4ca9b3dd8059ad90a75d4983776a23d44af'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--port', type=int, default=8010)
    p.add_argument('--model', default=MODEL)
    p.add_argument('--revision', default=REVISION)
    p.add_argument('--dtype', default='bfloat16', choices=('bfloat16', 'float32'))
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--batch', type=int, default=8)
    args = p.parse_args()

    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer
    torch.set_num_threads(args.threads)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision, padding_side='left')
    model = AutoModel.from_pretrained(args.model, revision=args.revision, dtype=getattr(torch, args.dtype)).eval()
    print(f'loaded {args.model}@{args.revision[:8]} {args.dtype} on CPU in {time.time() - t0:.0f}s', flush=True)
    lock = threading.Lock()

    def embed(texts):
        out = []
        for i in range(0, len(texts), args.batch):
            batch = tok(texts[i:i + args.batch], max_length=1024, padding=True, truncation=True, return_tensors='pt')
            with torch.no_grad():
                hidden = model(**batch).last_hidden_state
                mask = batch['attention_mask'][..., None].bool()
                pooled = hidden.masked_fill(~mask, 0.0).sum(dim=1) / batch['attention_mask'].sum(dim=1)[..., None]
                out.extend(F.normalize(pooled.float(), p=2, dim=1).tolist())
        return out

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            self._send(200, dict(ok=True, model=args.model, revision=args.revision, dtype=args.dtype))

        def do_POST(self):  # noqa: N802
            try:
                req = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                with lock:
                    t = time.time()
                    emb = embed([str(x) for x in req['texts']])
                print(f'embedded {len(emb)} texts in {time.time() - t:.1f}s', flush=True)
                self._send(200, dict(embeddings=emb, model=args.model, revision=args.revision, dtype=args.dtype))
            except Exception as e:  # noqa: BLE001
                self._send(500, dict(error=f'{type(e).__name__}: {e}'))

        def log_message(self, *a):
            pass

    print(f'serving on :{args.port}', flush=True)
    ThreadingHTTPServer(('0.0.0.0', args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
