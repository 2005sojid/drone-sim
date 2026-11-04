"""Small-vector helpers for the 500 Hz loop.

``np.clip`` and ``np.cross`` carry several microseconds of Python overhead per call, which
adds up to a third of the physics time at 500 Hz. These give bit-identical results for
finite inputs.
"""

from __future__ import annotations

import numpy as np


def clamp(x: float, lo: float, hi: float) -> float:
    """Scalar clip."""
    return min(max(x, lo), hi)


def clip(a, lo, hi) -> np.ndarray:
    """Array clip (same as ``np.clip`` for finite values)."""
    return np.minimum(np.maximum(a, lo), hi)


def cross3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cross product of two 3-vectors."""
    return np.array(
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    )
