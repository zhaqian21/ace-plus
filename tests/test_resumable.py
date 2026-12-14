"""Offline unit tests for eval.finance.resumable (no API calls).

Run with:  python -m unittest tests.test_resumable -v
"""
import os
import tempfile
import threading
import unittest

from eval.finance.resumable import (
    AdaptiveConcurrencyLimiter,
    CallCache,
    RateLimitAwareClient,
    is_rate_limit_error,
    text_hash,
)


class TestCallCache(unittest.TestCase):
    def test_persists_and_reloads(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "cache.jsonl")
            cache = CallCache(path)
            key = CallCache.make_key(text_hash("playbook"), text_hash("question"))
            cache.put(key, True)
            cache.close()
            reloaded = CallCache(path)
            self.assertEqual(reloaded.get(key), True)
            self.assertEqual(len(reloaded), 1)
            reloaded.close()

    def test_skips_truncated_last_line(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "cache.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                f.write('{"key": "a:b", "correct": false}\n{"key": "c:d", "corr')
            cache = CallCache(path)
            self.assertEqual(cache.get("a:b"), False)
            self.assertIsNone(cache.get("c:d"))
            cache.close()

    def test_key_changes_with_playbook_text(self):
        q = text_hash("same question")
        self.assertNotEqual(CallCache.make_key(text_hash("pb v1"), q),
                            CallCache.make_key(text_hash("pb v2"), q))


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class TestAdaptiveConcurrencyLimiter(unittest.TestCase):
    def test_multiplicative_decrease_with_cooldown(self):
        clock = FakeClock()
        lim = AdaptiveConcurrencyLimiter(max_limit=100, min_limit=4, cooldown=10, clock=clock, verbose=False)
        for _ in range(3):  # a burst of 429s within the cooldown counts once
            lim.acquire()
            lim.release(rate_limited=True)
        self.assertEqual(lim.limit, 70)
        clock.t = 11
        lim.acquire()
        lim.release(rate_limited=True)
        self.assertEqual(lim.limit, 49)

    def test_floor_and_additive_increase(self):
        clock = FakeClock()
        lim = AdaptiveConcurrencyLimiter(max_limit=10, min_limit=4, start=4, increase_every=2,
                                         cooldown=0, clock=clock, verbose=False)
        lim.acquire()
        lim.release(rate_limited=True)
        self.assertEqual(lim.limit, 4)  # never below the floor
        for _ in range(4):
            lim.acquire()
            lim.release()
        self.assertEqual(lim.limit, 6)

    def test_limit_bounds_in_flight_requests(self):
        lim = AdaptiveConcurrencyLimiter(max_limit=3, min_limit=1, verbose=False)
        peak = [0]
        lock = threading.Lock()
        gate = threading.Event()

        def worker():
            lim.acquire()
            with lock:
                peak[0] = max(peak[0], lim.in_flight)
            gate.wait(0.05)
            lim.release()

        threads = [threading.Thread(target=worker) for _ in range(12)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertLessEqual(peak[0], 3)
        self.assertEqual(lim.in_flight, 0)


class _RateLimit(Exception):
    pass


class _FakeCompletions:
    def __init__(self, fail_times):
        self.fail_times = fail_times

    def create(self, **kwargs):
        if self.fail_times > 0:
            self.fail_times -= 1
            raise _RateLimit("Error code: 429 - rate limit exceeded")
        return {"ok": True, **kwargs}


class _FakeClient:
    def __init__(self, fail_times=0):
        self.chat = type("Chat", (), {})()
        self.chat.completions = _FakeCompletions(fail_times)
        self.base_url = "http://fake"


class TestRateLimitAwareClient(unittest.TestCase):
    def test_detects_rate_limit_and_reraises(self):
        lim = AdaptiveConcurrencyLimiter(max_limit=10, min_limit=2, cooldown=0, verbose=False)
        client = RateLimitAwareClient(_FakeClient(fail_times=1), lim)
        with self.assertRaises(_RateLimit):
            client.chat.completions.create(model="m")
        self.assertEqual(lim.rate_limited, 1)
        self.assertEqual(lim.limit, 7)
        self.assertEqual(client.chat.completions.create(model="m")["ok"], True)
        self.assertEqual(lim.in_flight, 0)
        self.assertEqual(client.base_url, "http://fake")  # attribute passthrough

    def test_is_rate_limit_error(self):
        self.assertTrue(is_rate_limit_error(Exception("HTTP 429 Too Many Requests")))
        self.assertFalse(is_rate_limit_error(Exception("connection reset")))


if __name__ == "__main__":
    unittest.main()
