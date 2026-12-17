import io
import json
import unittest
import urllib.error
from unittest import mock

from pilot import llm


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _ok():
    return _Resp(json.dumps({"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}], "usage": {}}).encode())


class RetryCountTest(unittest.TestCase):
    def test_429_and_network_errors_are_counted(self):
        seq = [urllib.error.HTTPError("u", 429, "Too Many Requests", {}, io.BytesIO(b'{"status":429}')),
               urllib.error.HTTPError("u", 429, "Too Many Requests", {}, io.BytesIO(b'{"status":429}')),
               TimeoutError("slow"), _ok()]

        def fake(req, timeout=None):
            x = seq.pop(0)
            if isinstance(x, Exception):
                raise x
            return x

        with mock.patch.object(llm.urllib.request, "urlopen", side_effect=fake), mock.patch.object(llm.time, "sleep"):
            c = llm.LLM("m", rpm=0, api_key="k")
            out = c.chat([{"role": "user", "content": "x", "note": "kept local"}])
        self.assertEqual(out["content"], "hi")
        self.assertEqual((c.stats["calls"], c.stats["attempts"], c.stats["retries"]), (1, 4, 3))
        self.assertEqual(c.stats["error_counts"], {"429": 2, "TimeoutError": 1})

    def test_non_retry_code_raises(self):
        err = urllib.error.HTTPError("u", 401, "Unauthorized", {}, io.BytesIO(b"no"))
        with mock.patch.object(llm.urllib.request, "urlopen", side_effect=err), mock.patch.object(llm.time, "sleep"):
            c = llm.LLM("m", rpm=0, api_key="k")
            with self.assertRaises(RuntimeError):
                c.chat([{"role": "user", "content": "x"}])
        self.assertEqual(c.stats["error_counts"], {"401": 1})


if __name__ == "__main__":
    unittest.main()
