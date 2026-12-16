"""Check that the converted gate gives the same label probabilities as the MLX original.

Two halves, run with different Python environments:
  mlx:          python scripts/parity_check.py mlx  --adapter MLX_DIR  --prompts P.jsonl --out mlx.json
                (needs mlx + mlx_lm; same scoring as askgate/gate.py)
  transformers: python scripts/parity_check.py hf   --adapter PEFT_DIR --prompts P.jsonl --out hf.json --base BASE
  compare:      python scripts/parity_check.py compare mlx.json hf.json
P.jsonl has one {"id", "prompt", "label"} per line.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pilot.prompt import LABELS, chat_ids, label_token_ids  # noqa: E402


def run_mlx(adapter: str, rows: list[dict], base: str) -> list[list[float]]:
    import mlx.core as mx
    from mlx_lm import load

    mx.set_memory_limit(int(3e9))
    model, tok = load(base, adapter_path=adapter)
    model.eval()
    ids = mx.array(label_token_ids(tok))
    out = []
    for r in rows:
        x = mx.array([chat_ids(tok, r["prompt"])])
        h = model.model(x)[:, -1]
        logits = model.model.embed_tokens.as_linear(h) if model.args.tie_word_embeddings else model.lm_head(h)
        z = mx.logsumexp(logits[:, ids].astype(mx.float32), axis=-1)
        p = mx.softmax(z, axis=-1)[0]
        mx.eval(p)
        out.append([float(v) for v in p.tolist()])
    return out


def run_hf(adapter: str, rows: list[dict], base: str, dtype: str) -> list[list[float]]:
    import torch

    from pilot.gate import ModelGate
    g = ModelGate(adapter, base=base, dtype=dtype)
    return [g.probs(r["prompt"]) for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("mlx", "hf", "compare"))
    ap.add_argument("files", nargs="*")
    ap.add_argument("--adapter")
    ap.add_argument("--prompts")
    ap.add_argument("--out")
    ap.add_argument("--base", default="mlx-community/Qwen3-0.6B-bf16")
    ap.add_argument("--dtype", default="float32")
    a = ap.parse_args()
    if a.mode == "compare":
        m, h = (json.loads(Path(f).read_text()) for f in a.files)
        diffs = [max(abs(x - y) for x, y in zip(pm, ph)) for pm, ph in zip(m["probs"], h["probs"])]
        agree = sum(LABELS[max(range(3), key=pm.__getitem__)] == LABELS[max(range(3), key=ph.__getitem__)]
                    for pm, ph in zip(m["probs"], h["probs"]))
        print(json.dumps({"n": len(diffs), "max_abs_diff": round(max(diffs), 4),
                          "mean_max_abs_diff": round(sum(diffs) / len(diffs), 4),
                          "same_argmax": f"{agree}/{len(diffs)}", "per_prompt": [round(d, 4) for d in diffs]}))
        return
    rows = [json.loads(line) for line in open(a.prompts)]
    t0 = time.time()
    probs = run_mlx(a.adapter, rows, a.base) if a.mode == "mlx" else run_hf(a.adapter, rows, a.base, a.dtype)
    Path(a.out).write_text(json.dumps({"mode": a.mode, "ids": [r["id"] for r in rows], "probs": probs,
                                       "seconds": round(time.time() - t0, 1)}, indent=1))
    print(f"{a.mode}: {len(rows)} prompts in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
