"""Thread-safe round-robin rotation and cooldown for Gemini API keys."""
from __future__ import annotations

import os
import threading
import time
from typing import Iterable


class GeminiKeyPool:
    def __init__(self, keys: Iterable[str]):
        cleaned = []
        seen = set()
        for key in keys:
            value = str(key).strip()
            if value and value not in seen:
                seen.add(value)
                cleaned.append(value)
        if not cleaned:
            raise ValueError("At least one Gemini API key is required")
        self._keys = tuple(cleaned)
        self._next_index = 0
        self._cooldowns = {}
        self._lock = threading.Lock()

    @classmethod
    def from_environment(cls):
        # New keys may be separated by commas or newlines. Keep the legacy
        # single-key variable as a backwards-compatible fallback/addition.
        raw = os.environ.get("GEMINI_API_KEYS", "")
        keys = raw.replace(",", "\n").splitlines()
        legacy = os.environ.get("GEMINI_API_KEY", "")
        if legacy:
            keys.append(legacy)
        return cls(keys)

    @property
    def size(self):
        return len(self._keys)

    def candidates(self, now=None):
        """Return keys in a rotating order, preferring keys outside cooldown."""
        current = time.monotonic() if now is None else now
        with self._lock:
            start = self._next_index
            self._next_index = (self._next_index + 1) % len(self._keys)
            ordered = [
                self._keys[(start + offset) % len(self._keys)]
                for offset in range(len(self._keys))
            ]
            ready = [
                key for key in ordered
                if self._cooldowns.get(key, 0) <= current
            ]
            # If every key is cooling down, still return the rotation so the
            # caller can make one final attempt and report a useful error.
            return ready or ordered

    def cool_down(self, key, seconds, now=None):
        current = time.monotonic() if now is None else now
        with self._lock:
            self._cooldowns[key] = max(
                self._cooldowns.get(key, 0),
                current + max(0.0, float(seconds)),
            )

    def cooldown_remaining(self, key, now=None):
        current = time.monotonic() if now is None else now
        with self._lock:
            return max(0.0, self._cooldowns.get(key, 0) - current)
