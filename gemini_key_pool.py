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
        self._service_cooldown_until = 0.0
        self._lock = threading.Lock()

    @classmethod
    def from_environment(cls):
        # GEMINI_API_KEYS contains the additional keys; the legacy key is
        # always appended so the existing Render key remains in the pool.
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
        """Return a rotating list of ready keys, or [] while all are cooling down."""
        current = time.monotonic() if now is None else now
        with self._lock:
            if self._service_cooldown_until > current:
                return []

            start = self._next_index
            self._next_index = (self._next_index + 1) % len(self._keys)
            ordered = [
                self._keys[(start + offset) % len(self._keys)]
                for offset in range(len(self._keys))
            ]
            return [
                key for key in ordered
                if self._cooldowns.get(key, 0) <= current
            ]

    def cool_down(self, key, seconds, now=None):
        current = time.monotonic() if now is None else now
        with self._lock:
            self._cooldowns[key] = max(
                self._cooldowns.get(key, 0),
                current + max(0.0, float(seconds)),
            )

    def cool_down_service(self, seconds, now=None):
        """Pause new Gemini calls briefly after service-wide 5xx overload."""
        current = time.monotonic() if now is None else now
        with self._lock:
            self._service_cooldown_until = max(
                self._service_cooldown_until,
                current + max(0.0, float(seconds)),
            )

    def cooldown_remaining(self, key, now=None):
        current = time.monotonic() if now is None else now
        with self._lock:
            return max(0.0, self._cooldowns.get(key, 0) - current)

    def service_cooldown_remaining(self, now=None):
        current = time.monotonic() if now is None else now
        with self._lock:
            return max(0.0, self._service_cooldown_until - current)
