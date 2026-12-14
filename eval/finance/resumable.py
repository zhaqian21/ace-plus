"""
Resumable, rate-limit-aware LLM evaluation helpers.

- ``CallCache``: append-only JSONL cache of per-call scores keyed by
  ``(playbook hash, question hash)``. Every finished call is written (and
  flushed) immediately, so an interrupted run loses at most the calls that
  were in flight. Because keys are content-addressed, a resumed run reuses
  any result whose playbook text and question are unchanged.
- ``AdaptiveConcurrencyLimiter``: AIMD limit on in-flight API requests.
  It shrinks the limit multiplicatively when the provider returns a rate-limit
  error and grows it additively after a run of successful calls.
- ``RateLimitAwareClient``: wraps an OpenAI-compatible client so every
  ``chat.completions.create`` call goes through the limiter. The original
  exception is re-raised unchanged, so the existing retry logic in
  ``llm.timed_llm_call`` keeps working (and its back-off sleep does not hold
  a concurrency slot).
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from types import SimpleNamespace
from typing import Dict, Optional


def text_hash(text: str) -> str:
    """Short, stable content hash."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


class CallCache:
    """
    Thread-safe append-only JSONL cache of per-call scores in [0, 1].

    Records are ``{"key": ..., "score": float}``; older ``{"correct": bool}``
    records are still read (as 1.0 / 0.0).
    """

    def __init__(self, path: str):
        self.path = path
        self._lock = threading.Lock()
        self._data: Dict[str, float] = {}
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        # A partially written last line from a hard kill is skipped.
                        continue
                    if "score" in rec:
                        self._data[rec["key"]] = float(rec["score"])
                    else:
                        self._data[rec["key"]] = 1.0 if rec["correct"] else 0.0
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._fh = open(path, "a", encoding="utf-8")

    @staticmethod
    def make_key(playbook_hash: str, question_hash: str) -> str:
        return f"{playbook_hash}:{question_hash}"

    def __contains__(self, key: str) -> bool:
        with self._lock:
            return key in self._data

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    def get(self, key: str) -> Optional[float]:
        with self._lock:
            return self._data.get(key)

    def put(self, key: str, score: float) -> None:
        score = float(score)
        with self._lock:
            self._data[key] = score
            self._fh.write(json.dumps({"key": key, "score": score}) + "\n")
            self._fh.flush()
            os.fsync(self._fh.fileno())

    def close(self) -> None:
        with self._lock:
            self._fh.close()


def is_rate_limit_error(exc: BaseException) -> bool:
    """Same detection rule as llm.timed_llm_call."""
    try:
        import openai  # local import keeps this module importable without openai
        if isinstance(exc, getattr(openai, "RateLimitError", ())):
            return True
    except ImportError:
        pass
    msg = str(exc).lower()
    return any(k in msg for k in ("rate limit", "429", "rate_limit_exceeded"))


class AdaptiveConcurrencyLimiter:
    """
    AIMD limit on concurrent requests.

    Args:
        max_limit: Upper bound (and starting value unless ``start`` is given).
        min_limit: Lower bound.
        start: Initial limit.
        decrease: Multiplicative factor applied on a rate-limit error.
        increase_every: Successful calls needed for a +1 increase.
        cooldown: Minimum seconds between two decreases (one burst of 429s
            counts once).
        clock: Injectable time source for tests.
    """

    def __init__(
        self,
        max_limit: int,
        min_limit: int = 4,
        start: Optional[int] = None,
        decrease: float = 0.7,
        increase_every: int = 20,
        cooldown: float = 10.0,
        clock=time.monotonic,
        verbose: bool = True,
    ):
        self.max_limit = max(1, int(max_limit))
        self.min_limit = max(1, min(int(min_limit), self.max_limit))
        self.limit = min(self.max_limit, max(self.min_limit, int(start or self.max_limit)))
        self.decrease = decrease
        self.increase_every = max(1, int(increase_every))
        self.cooldown = cooldown
        self.clock = clock
        self.verbose = verbose
        self.in_flight = 0
        self.rate_limited = 0
        self.succeeded = 0
        self._streak = 0
        self._last_decrease = float("-inf")
        self._cond = threading.Condition()

    def acquire(self) -> None:
        with self._cond:
            while self.in_flight >= self.limit:
                self._cond.wait()
            self.in_flight += 1

    def release(self, rate_limited: bool = False) -> None:
        with self._cond:
            self.in_flight = max(0, self.in_flight - 1)
            if rate_limited:
                self.rate_limited += 1
                self._streak = 0
                now = self.clock()
                if now - self._last_decrease >= self.cooldown:
                    old = self.limit
                    self.limit = max(self.min_limit, int(self.limit * self.decrease))
                    self._last_decrease = now
                    if self.verbose and self.limit != old:
                        print(f"[limiter] rate limited -> concurrency {old} -> {self.limit}")
            else:
                self.succeeded += 1
                self._streak += 1
                if self._streak >= self.increase_every and self.limit < self.max_limit:
                    self.limit += 1
                    self._streak = 0
            self._cond.notify_all()

    def snapshot(self) -> Dict[str, int]:
        with self._cond:
            return {"limit": self.limit, "in_flight": self.in_flight,
                    "succeeded": self.succeeded, "rate_limited": self.rate_limited}


class RateLimitAwareClient:
    """Route ``client.chat.completions.create`` through an adaptive limiter."""

    def __init__(self, client, limiter: AdaptiveConcurrencyLimiter, request_timeout: Optional[float] = None):
        # A per-request timeout (and no hidden SDK-level retries) turns a stuck
        # connection into an exception that llm.timed_llm_call retries, instead
        # of stalling a whole valuation wave.
        if request_timeout and hasattr(client, "with_options"):
            client = client.with_options(timeout=request_timeout, max_retries=0)
        self._client = client
        self.limiter = limiter
        self.request_timeout = request_timeout
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.limiter.acquire()
        try:
            response = self._client.chat.completions.create(**kwargs)
        except Exception as exc:
            self.limiter.release(rate_limited=is_rate_limit_error(exc))
            raise
        self.limiter.release(rate_limited=False)
        return response

    def __getattr__(self, name):
        return getattr(self._client, name)
