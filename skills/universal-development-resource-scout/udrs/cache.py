from __future__ import annotations

import threading
import time
import sys
from dataclasses import fields, is_dataclass
from copy import deepcopy
from collections import OrderedDict
from collections.abc import Mapping
from typing import Any


class BoundedTTLCache:
    """Small in-memory cache with separate freshness windows by information type."""

    DEFAULT_TTLS = {"search": 300.0, "metadata": 3600.0, "security": 900.0}

    def __init__(self, max_entries: int = 64, ttls: dict[str, float] | None = None,
                 clock=time.monotonic, max_total_bytes: int = 16 * 1024 * 1024,
                 max_entry_bytes: int = 2 * 1024 * 1024):
        if max_entries < 1:
            raise ValueError("max_entries must be positive")
        if max_total_bytes < 1 or max_entry_bytes < 1:
            raise ValueError("cache byte limits must be positive")
        self.max_entries = max_entries
        self.max_total_bytes = max_total_bytes
        self.max_entry_bytes = min(max_entry_bytes, max_total_bytes)
        self.ttls = {**self.DEFAULT_TTLS, **(ttls or {})}
        self._clock = clock
        self._entries: OrderedDict[tuple[str, str], tuple[float, Any, int]] = OrderedDict()
        self._total_bytes = 0
        self._lock = threading.RLock()

    @staticmethod
    def _size(value: Any, seen: set[int] | None = None) -> int:
        seen = seen or set()
        identity = id(value)
        if identity in seen:
            return 0
        seen.add(identity)
        size = sys.getsizeof(value)
        if is_dataclass(value) and not isinstance(value, type):
            size += sum(BoundedTTLCache._size(getattr(value, field.name), seen) for field in fields(value))
        elif isinstance(value, Mapping):
            size += sum(BoundedTTLCache._size(key, seen) + BoundedTTLCache._size(item, seen)
                        for key, item in value.items())
        elif isinstance(value, (list, tuple, set, frozenset)):
            size += sum(BoundedTTLCache._size(item, seen) for item in value)
        return size

    def get(self, category: str, key: str) -> Any | None:
        composite = (category, key)
        with self._lock:
            item = self._entries.get(composite)
            if item is None:
                return None
            expires_at, value, _ = item
            if self._clock() >= expires_at:
                self._total_bytes -= item[2]
                del self._entries[composite]
                return None
            self._entries.move_to_end(composite)
            return deepcopy(value)

    def set(self, category: str, key: str, value: Any, ttl: float | None = None) -> None:
        lifetime = self.ttls.get(category, 300.0) if ttl is None else ttl
        if lifetime <= 0:
            return
        composite = (category, key)
        copied = deepcopy(value)
        size = self._size(copied)
        if size > self.max_entry_bytes:
            return
        with self._lock:
            existing = self._entries.pop(composite, None)
            if existing:
                self._total_bytes -= existing[2]
            self._entries[composite] = (self._clock() + lifetime, copied, size)
            self._total_bytes += size
            self._entries.move_to_end(composite)
            while len(self._entries) > self.max_entries or self._total_bytes > self.max_total_bytes:
                _, (_, _, removed_size) = self._entries.popitem(last=False)
                self._total_bytes -= removed_size

    def __len__(self) -> int:
        with self._lock:
            now = self._clock()
            expired = [key for key, (deadline, _, _) in self._entries.items() if deadline <= now]
            for key in expired:
                self._total_bytes -= self._entries[key][2]
                del self._entries[key]
            return len(self._entries)
