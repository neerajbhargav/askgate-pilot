"""Index the task's repository (as checked out in the container) for the gate's search."""

from __future__ import annotations

import io
import subprocess
import tarfile

from .textsearch import Index

EXTS = (".py", ".rst", ".md", ".txt", ".cfg", ".ini", ".toml", ".yml", ".yaml", ".pyi")
MAX_FILE = 400_000
WINDOW = 15            # lines per chunk
MAX_CHARS = 700        # same cap as the askgate benchmark's snippets


def tracked_files(container: str, root: str = "/testbed") -> dict[str, str]:
    """Tracked text files of the repo, read once before the agent changes anything."""
    cmd = ["docker", "exec", "-w", root, container, "bash", "-c",
           "git ls-files -z | tar --null -T - -cf - 2>/dev/null"]
    raw = subprocess.run(cmd, capture_output=True, check=True, timeout=600).stdout
    out = {}
    with tarfile.open(fileobj=io.BytesIO(raw)) as tf:
        for m in tf.getmembers():
            if not m.isfile() or m.size > MAX_FILE or not m.name.endswith(EXTS):
                continue
            try:
                out[m.name] = tf.extractfile(m).read().decode("utf-8")
            except UnicodeDecodeError:
                continue
    return out


class RepoSearch:
    def __init__(self, files: dict[str, str]):
        self.chunks: list[dict] = []
        for path, text in sorted(files.items()):
            lines = text.split("\n")
            for start in range(0, len(lines), WINDOW):
                body = "\n".join(lines[start : start + WINDOW]).strip("\n")
                if len(body.strip()) < 40:
                    continue
                if len(body) > MAX_CHARS:
                    body = body[:MAX_CHARS].rsplit("\n", 1)[0]
                self.chunks.append({"source": "repo", "path": f"{path}:{start + 1}", "text": body})
        self.index = Index([c["path"] + "\n" + c["text"] for c in self.chunks])

    def search(self, query: str, k: int = 3) -> list[dict]:
        return [dict(self.chunks[i], score=round(s, 2)) for i, s in self.index.search(query, k)]
