"""OpenAI-compatible chat client for NVIDIA's free endpoint, with a rate limiter.

The free tier allows 40 requests per minute per account, shared by every job and
by anything else using the same key. Each job gets a share of the workflow's total
(rpm / max_parallel) and spaces its own request starts to stay under it. 429 and
5xx answers (including "queue full" 503s) are retried with backoff.
"""

from __future__ import annotations

import json
import os
import random
import time
import urllib.error
import urllib.request

BASE = os.environ.get("LLM_BASE_URL", "https://integrate.api.nvidia.com/v1")
RETRY_CODES = {408, 409, 429, 500, 502, 503, 504}


class Limiter:
    def __init__(self, rpm: float):
        self.gap = 60.0 / rpm if rpm > 0 else 0.0
        self.next = time.monotonic() + random.uniform(0, self.gap)   # jobs start out of phase

    def wait(self):
        now = time.monotonic()
        if self.next > now:
            time.sleep(self.next - now)
        self.next = max(now, self.next) + self.gap


class LLM:
    def __init__(self, model: str, rpm: float, temperature: float = 0.0, max_tokens: int = 8192,
                 max_calls: int | None = None, timeout: int = 300, api_key: str | None = None):
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.key = api_key or os.environ.get("NVIDIA_API_KEY") or ""
        if not self.key:
            raise SystemExit("NVIDIA_API_KEY is not set")
        self.limiter, self.timeout, self.max_calls = Limiter(rpm), timeout, max_calls
        self.stats = {"calls": 0, "attempts": 0, "retries": 0, "prompt_tokens": 0, "completion_tokens": 0,
                      "reasoning_tokens": 0, "seconds": 0.0, "errors": [], "error_counts": {}}

    def _count(self, key: str):
        c = self.stats["error_counts"]
        c[key] = c.get(key, 0) + 1

    def chat(self, messages: list[dict], tries: int = 8) -> dict:
        if self.max_calls is not None and self.stats["calls"] >= self.max_calls:
            raise RuntimeError("API call budget for this job is used up")
        # Only role and content go to the API; the agent keeps trajectory notes ("clarify", "ask") on messages.
        payload = [{"role": m["role"], "content": m["content"]} for m in messages]
        body = json.dumps({"model": self.model, "messages": payload, "temperature": self.temperature,
                           "max_tokens": self.max_tokens}).encode()
        delay = 10.0
        for attempt in range(tries):
            self.limiter.wait()
            self.stats["attempts"] += 1
            t0 = time.time()
            req = urllib.request.Request(f"{BASE}/chat/completions", data=body, headers={
                "Authorization": f"Bearer {self.key}", "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    d = json.load(r)
                msg = d["choices"][0]["message"]
                usage = d.get("usage") or {}
                self.stats["calls"] += 1
                self.stats["seconds"] += time.time() - t0
                self.stats["prompt_tokens"] += usage.get("prompt_tokens", 0) or 0
                self.stats["completion_tokens"] += usage.get("completion_tokens", 0) or 0
                self.stats["reasoning_tokens"] += ((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
                return {"content": msg.get("content") or "", "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
                        "finish_reason": d["choices"][0].get("finish_reason"), "usage": usage,
                        "seconds": round(time.time() - t0, 1)}
            except urllib.error.HTTPError as e:
                code, text = e.code, e.read()[:300].decode("utf-8", "replace")
                self.stats["errors"].append(f"{code}: {text[:120]}")
                self._count(str(code))
                if code not in RETRY_CODES:
                    raise RuntimeError(f"HTTP {code}: {text}") from None
                retry_after = e.headers.get("Retry-After") if e.headers else None
                wait = float(retry_after) if retry_after and retry_after.replace(".", "").isdigit() else delay
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError, KeyError) as e:
                self.stats["errors"].append(f"{type(e).__name__}: {str(e)[:120]}")
                self._count(type(e).__name__)
                wait = delay
            self.stats["retries"] += 1
            time.sleep(min(120.0, wait) + random.uniform(0, 3))
            delay = min(120.0, delay * 2)
        raise RuntimeError(f"model call failed after {tries} tries: {self.stats['errors'][-3:]}")
