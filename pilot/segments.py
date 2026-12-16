"""Cut a GitHub issue into pieces (code blocks, tracebacks, paragraphs).

Ported from askgate/extract.py so the simulated user answers from the same
pieces the askgate benchmark was built from.
"""

from __future__ import annotations

import re

FENCE = re.compile(r"```[^\n]*\n(.*?)```", re.S)
HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)


def clean(issue: str) -> str:
    issue = HTML_COMMENT.sub("", issue)
    issue = re.sub(r"^\s*- \[[ xX]\] .*$", "", issue, flags=re.M)   # template checkboxes
    issue = issue.replace("\r\n", "\n")
    title, _, body = issue.partition("\n")
    return title + "\n\n" + body


def segments(issue: str) -> list[tuple[str, str]]:
    """Return (kind, text) pieces. kind is 'block' for code/output, 'para' for prose."""
    issue = clean(issue)
    out: list[tuple[str, str]] = []
    for m in FENCE.finditer(issue):
        out.append(("block", m.group(1)))
    rest = FENCE.sub("\n\n", issue)
    lines, para = rest.split("\n"), []

    def flush_para():
        if para:
            out.append(("para", " ".join(p.strip() for p in para)))
            para.clear()

    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith(("\t", "    ")) and line.strip():
            flush_para()
            buf = []
            while i < len(lines) and (lines[i].startswith(("\t", "    ")) or not lines[i].strip()):
                buf.append(lines[i])
                i += 1
            out.append(("block", "\n".join(buf).strip("\n")))
            continue
        if line.startswith("Traceback (most recent call last)"):
            flush_para()
            buf = []
            while i < len(lines) and lines[i].strip():
                buf.append(lines[i])
                i += 1
            out.append(("block", "\n".join(buf)))
            continue
        if not line.strip() or line.lstrip().startswith("#"):
            flush_para()
        else:
            para.append(line)
        i += 1
    flush_para()
    return [(k, t.strip()) for k, t in out if t.strip()]
