"""The gate: for a question the agent wants to ask, decide use / ask / assume.

Backends share one interface, `decide(task, question, snippets) -> (label, info)`:
- rule:  the word-overlap baseline from askgate/rules.py (threshold 0.12, tuned
         on askgate's validation split). No model, no dependencies.
- model: Qwen3-0.6B + the askgate LoRA adapter, converted to PEFT and run on CPU
         with transformers (scripts/convert_mlx_adapter.py makes the adapter).
"""

from __future__ import annotations

import math
import os
import re

from .prompt import LABELS, build_prompt, chat_ids, label_token_ids

# ---- rule backend (ported from askgate/rules.py) ----
WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_\.]{3,}")
STOP = set("""this that with from have when what which where your there their about would could should
into does been were they them then than also only just like code issue example provide full exact
error message traceback version versions output expected behavior happens happen using used please
specific missing details detail question user agent task problem current currently""".split())
ASSUME_HINT = re.compile(r"version|environment|platform|operating system|install|setup|background|context|motivation|why|history|previous", re.I)


def words(text: str) -> set[str]:
    return {w.lower().strip(".") for w in WORD.findall(text)} - STOP


def overlaps(task: str, question: str, snippets: list[dict]) -> list[float]:
    q = words(task + " " + question)
    out = []
    for s in snippets:
        w = words(s["text"])
        out.append(len(w & q) / (len(w) * len(q)) ** 0.5 if w and q else 0.0)
    return out


class RuleGate:
    name = "rule"

    def __init__(self, threshold: float = 0.12):
        self.threshold = threshold

    def decide(self, task: str, question: str, snippets: list[dict]) -> tuple[str, dict]:
        ov = overlaps(task, question, snippets)
        best = max(ov, default=0.0)
        if best >= self.threshold:
            return "use", {"overlap": round(best, 3), "snippet": ov.index(best)}
        label = "assume" if ASSUME_HINT.search(question) else "ask"
        return label, {"overlap": round(best, 3)}


# ---- model backend ----
class ModelGate:
    """Qwen3-0.6B + askgate LoRA (PEFT format), CPU. Same prompt and scoring as askgate/gate.py."""

    name = "model"

    def __init__(self, adapter: str, base: str | None = None, offsets: dict | None = None, dtype: str = "float32"):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        base = base or os.environ.get("ASKGATE_BASE", "Qwen/Qwen3-0.6B")
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(base)
        model = AutoModelForCausalLM.from_pretrained(base, dtype=getattr(torch, dtype))
        self.model = PeftModel.from_pretrained(model, adapter).eval()
        self.label_ids = torch.tensor(label_token_ids(self.tok))
        # Calibration offsets added to log-probs (askgate/scripts/calibrate.py); 0 = argmax.
        self.offsets = [float((offsets or {}).get(k, 0.0)) for k in LABELS]

    def probs(self, prompt: str) -> list[float]:
        torch = self.torch
        ids = torch.tensor([chat_ids(self.tok, prompt)])
        with torch.no_grad():
            logits = self.model(input_ids=ids).logits[0, -1].float()
        z = torch.logsumexp(logits[self.label_ids], dim=-1)          # (3,) over both spellings
        return torch.softmax(z, dim=-1).tolist()

    def decide(self, task: str, question: str, snippets: list[dict]) -> tuple[str, dict]:
        p = self.probs(build_prompt(task, question, snippets))
        scores = [math.log(max(x, 1e-9)) + o for x, o in zip(p, self.offsets)]
        if not snippets:
            scores[0] = -math.inf                                   # nothing found: "use" is impossible
        label = LABELS[max(range(3), key=lambda i: scores[i])]
        info = {"probs": dict(zip(LABELS, [round(x, 4) for x in p]))}
        if label == "use" and snippets:
            info["snippet"] = 0      # the gate doesn't say which result; show the top search hit
        return label, info


def make_gate(backend: str, adapter: str | None = None, offsets: dict | None = None):
    if backend == "rule":
        return RuleGate()
    if backend == "model":
        if not adapter:
            raise SystemExit("--gate-adapter is required for the model backend")
        return ModelGate(adapter, offsets=offsets)
    raise SystemExit(f"unknown gate backend {backend!r}")
