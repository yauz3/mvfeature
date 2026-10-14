"""Small shared helpers: seeding, array hashing and an in-memory memo."""
from __future__ import annotations

import hashlib
from collections import OrderedDict

import numpy as np


def as_seed(random_state) -> int:
    """Turn None / int / RandomState into a plain int seed."""
    if random_state is None:
        return int(np.random.SeedSequence().generate_state(1)[0] % (2**31 - 1))
    if isinstance(random_state, (int, np.integer)):
        return int(random_state)
    if isinstance(random_state, np.random.RandomState):
        return int(random_state.randint(0, 2**31 - 1))
    if isinstance(random_state, np.random.Generator):
        return int(random_state.integers(0, 2**31 - 1))
    raise ValueError(f"Unsupported random_state: {random_state!r}")


def array_digest(*arrays) -> str:
    """Content hash of one or more arrays (used as a cache key)."""
    h = hashlib.blake2b(digest_size=16)
    for a in arrays:
        if a is None:
            h.update(b"<none>")
            continue
        a = np.ascontiguousarray(a)
        h.update(str(a.shape).encode())
        h.update(str(a.dtype).encode())
        h.update(a.tobytes())
    return h.hexdigest()


class Memo:
    """Tiny LRU memo for expensive, deterministic, train-data-only computations.

    Feature graphs and selector runs are pure functions of (training data,
    parameters, seed). Several strategies in one benchmark run ask for exactly
    the same computation, so results are reused. Nothing is shared between
    different training folds: the key contains a hash of the data itself.
    """

    def __init__(self, maxsize: int = 32):
        self.maxsize = maxsize
        self._d: OrderedDict = OrderedDict()
        self.enabled = True

    def get(self, key, compute):
        if not self.enabled:
            return compute()
        if key in self._d:
            self._d.move_to_end(key)
            return self._d[key]
        val = compute()
        self._d[key] = val
        while len(self._d) > self.maxsize:
            self._d.popitem(last=False)
        return val

    def clear(self):
        self._d.clear()


MEMO = Memo()
