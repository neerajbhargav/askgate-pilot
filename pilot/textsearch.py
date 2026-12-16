"""Tiny BM25 search used by the simulated user and by the gate's repo search."""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)*")
STOP = set("""a an the and or of to in on for with is are was were be been it its this that these those
i you we they he she do does did can could should would will what which who how when where why
please provide share give tell me your my our any some there here from by as at if not no yes
exact exactly specific example full complete details detail information info more about get got
happen happens happening when using use used""".split())


def tokens(text: str) -> list[str]:
    out = []
    for t in TOKEN.findall(text):
        t = t.lower()
        parts = [t] + ([p for p in t.split("_") if p] if "_" in t else [])
        out += [p for p in parts if len(p) > 1 and p not in STOP]
    return out


class Index:
    def __init__(self, docs: list[str]):
        self.docs = docs
        toks = [tokens(d) for d in docs]
        self.bm25 = BM25Okapi([t or ["_empty_"] for t in toks]) if docs else None

    def search(self, query: str, k: int = 3) -> list[tuple[int, float]]:
        if not self.bm25:
            return []
        q = tokens(query)
        if not q:
            return []
        scores = self.bm25.get_scores(q)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [(i, float(scores[i])) for i in order if scores[i] > 0]
