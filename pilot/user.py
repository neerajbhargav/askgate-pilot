"""The simulated user: answers questions from the original (full) GitHub issue.

It knows only what the issue's author wrote. The issue is cut into pieces and each
piece gets a type with askgate's extractor rules (error, repro, behavior, env,
context). A question is matched two ways: BM25 on its words, plus a bonus for
pieces of the type it asks for ("the traceback" -> error pieces, "a code example"
-> repro pieces). The best piece (and a close second) is the reply; if nothing
matches, the user says they don't know. Deterministic and free: no model.
"""

from __future__ import annotations

import re

from .segments import segments
from .textsearch import Index, tokens

MAX_PIECE = 1500
DONT_KNOW = "I'm not sure about that, sorry. Please use your best judgment."
TYPE_BONUS = 3.0

# Piece types (from askgate/extract.py).
ERROR = re.compile(r"Traceback \(most recent call last\)|\b\w*(Error|Exception|Warning)\b\s*[:(]"
                   r"|\b[A-Z]\d{3}\b|\braises?\b|\bsegfault|\bcrash", re.I)
CODEISH = re.compile(r"^\s*(import |from \w+ import|def |class |>>>|In \[\d+\]|\$ )|\w+\s*=\s*\S|\w\(.*\)", re.M)
BEHAVIOR = re.compile(r"\bexpect|\bshould\b|\binstead\b|\bpropos|\bsuggest|\b(in)?correct\b|\bwrong\b|\bactual(ly)?\b|\bresult(s|ed)?\b|\boutputs?\b|\breturns?\b", re.I)
ENV = re.compile(r"\b(python|numpy|scipy|django|matplotlib|pandas|version|platform|windows|macos|mac os|linux|ubuntu|conda|pip|backend|installed)\b", re.I)
VERSION_LINE = re.compile(r"^\s*(python|numpy|scipy|astropy|matplotlib|pandas|django|sympy|xarray|platform|macos|windows|linux|darwin|backend|pytest|sphinx|requests|flask|seaborn)\b.*\d+\.\d+|(windows|macos|linux)-\d", re.I | re.M)

# What a question asks for.
WANTS = {
    "error": re.compile(r"traceback|error|exception|stack ?trace|warning|message|crash|fail", re.I),
    "repro": re.compile(r"reproduc|example|snippet|code|script|steps|minimal|mcve|command|test case|input", re.I),
    "env": re.compile(r"version|environment|platform|operating system|\bos\b|install|setup", re.I),
    "behavior": re.compile(r"expect|should|instead|output|result|behaviou?r|happen|actual|return|want|intend", re.I),
}


def piece_type(kind: str, text: str) -> str:
    if len(VERSION_LINE.findall(text)) >= 2:
        return "env"
    if kind == "block":
        if ERROR.search(text):
            return "error"
        return "repro" if CODEISH.search(text) else "behavior"
    if ERROR.search(text) and len(text) < 400:
        return "error"
    if ENV.search(text) and re.search(r"\d+\.\d+", text):
        return "env"
    if BEHAVIOR.search(text):
        return "behavior"
    return "context"


class SimulatedUser:
    def __init__(self, original_issue: str, min_score: float = 1.0):
        segs = segments(original_issue)
        title = original_issue.split("\n", 1)[0].strip()
        segs = [(k, t) for k, t in segs if t != title and len(t) >= 15] or segs
        self.pieces = [t for _, t in segs]
        self.types = [piece_type(k, t) for k, t in segs]
        # a code block that also shows an error still answers "how do I reproduce it?"
        self.tags = [{ty} | ({"repro"} if k == "block" and CODEISH.search(t) else set())
                     for (k, t), ty in zip(segs, self.types)]
        self.index = Index(self.pieces)
        self.min_score = min_score

    def answer(self, question: str) -> dict:
        wants = [t for t, rx in WANTS.items() if rx.search(question)]
        bm = dict(self.index.search(question, k=len(self.pieces)))
        q = set(tokens(question))
        scored = []
        for i, p in enumerate(self.pieces):
            hit = bool(self.tags[i] & set(wants))
            s = bm.get(i, 0.0) + (TYPE_BONUS if hit else 0.0)
            if s >= self.min_score and (hit or q & set(tokens(p))):
                scored.append((s, i))
        scored.sort(reverse=True)
        if not scored:
            return {"reply": DONT_KNOW, "matched": False, "wants": wants}
        top = scored[0][0]
        keep = [i for s, i in scored[:2] if s >= 0.6 * top]
        parts = [self.pieces[i][:MAX_PIECE] + (" ..." if len(self.pieces[i]) > MAX_PIECE else "") for i in keep]
        return {"reply": "Here is what I have:\n\n" + "\n\n".join(parts), "matched": True, "wants": wants,
                "pieces": keep, "types": [self.types[i] for i in keep], "scores": [round(s, 2) for s, _ in scored[:2]]}
