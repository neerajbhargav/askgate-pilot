"""The askgate prompt, identical to askgate/prompt.py so the trained gate sees what it was trained on."""

from __future__ import annotations

LABELS = ("use", "ask", "assume")

TEMPLATE = """A coding agent is about to work on this task:
<task>
{task}
</task>

Before starting, it needs to know:
{question}

It searched the repo and its saved memory and found:
{evidence}

Reply with one word:
use - one of the results above answers the question, so use it instead of asking.
ask - none of them answers it, and a wrong guess would likely break the fix.
assume - none of them answers it, but a sensible default is safe; state the assumption and continue."""


def render_evidence(snippets: list[dict]) -> str:
    if not snippets:
        return "(nothing relevant)"
    parts = []
    for i, s in enumerate(snippets, 1):
        if s["source"] == "repo":
            head = f"[{i}] repo file {s['path']}"
        else:
            head = f"[{i}] memory saved {s['date']}: the user said"
        parts.append(f"{head}\n{s['text']}")
    return "\n\n".join(parts)


def build_prompt(task: str, question: str, snippets: list[dict]) -> str:
    return TEMPLATE.format(task=task.strip(), question=question.strip(), evidence=render_evidence(snippets))


def chat_ids(tokenizer, prompt: str) -> list[int]:
    """Token ids for the prompt, ending exactly where the one-word answer starts."""
    msgs = [{"role": "user", "content": prompt}]
    ids = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False)
    if hasattr(ids, "keys"):                  # newer transformers return a BatchEncoding
        ids = ids["input_ids"]
    return list(ids)


def label_token_ids(tokenizer) -> list[list[int]]:
    """First token of each spelling of each label: [[use, Use], [ask, Ask], [assume, Ass(ume)]]."""
    ids = [[tokenizer.encode(v, add_special_tokens=False)[0] for v in (w, w.capitalize())] for w in LABELS]
    flat = [i for row in ids for i in row]
    assert len(set(flat)) == len(flat), f"label spellings share a first token: {ids}"
    return ids
