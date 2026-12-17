"""Strong triangular fuzzy partition with three linguistic terms.

On the scaled axis u in [0, 1] a partition is three ordered points l < m < h:

    LOW    = 1 for u <= l, falls linearly to 0 at m
    MEDIUM = 0 at l, rises to 1 at m, falls to 0 at h
    HIGH   = 0 for u <= m, rises linearly to 1 at h

The memberships always sum to 1 (a Ruspini partition), and LOW < MEDIUM < HIGH
holds by construction, so tuning can move what a word means but can never swap
the order of the words. Default: (0, 0.5, 1).
"""
from __future__ import annotations

import numpy as np

from . import TERMS

DEFAULT = (0.0, 0.5, 1.0)
MIN_GAP = 0.05
TERM_INDEX = {t: i for i, t in enumerate(TERMS)}


def decode(p) -> tuple:
    """Map any 3 numbers in [0,1] to a valid ordered partition with minimum gaps."""
    l, m, h = sorted(float(np.clip(v, 0.0, 1.0)) for v in p)
    l = min(l, 1.0 - 2 * MIN_GAP)
    m = max(m, l + MIN_GAP)
    h = max(h, m + MIN_GAP)
    if h > 1.0:
        h = 1.0
        m = min(m, h - MIN_GAP)
        l = min(l, m - MIN_GAP)
    return (l, m, h)


def memberships(u: np.ndarray, part) -> np.ndarray:
    """Return a (3, n) array: membership of each value in LOW, MEDIUM, HIGH."""
    l, m, h = part
    u = np.asarray(u, dtype=float)
    low = np.clip((m - u) / (m - l), 0.0, 1.0)
    high = np.clip((u - m) / (h - m), 0.0, 1.0)
    med = 1.0 - low - high
    return np.vstack([low, np.clip(med, 0.0, 1.0), high])


def membership(u, part, term: str) -> np.ndarray:
    return memberships(u, part)[TERM_INDEX[term]]


def shift(part) -> float:
    """Mean absolute distance of a partition from the default (0, 0.5, 1)."""
    return float(np.mean(np.abs(np.asarray(part) - np.asarray(DEFAULT))))


def describe(part, to_orig, fmt) -> dict:
    """Describe the three terms in original units. to_orig maps scaled u -> original value."""
    l, m, h = part
    return {
        "LOW": f"fully up to {fmt(to_orig(l))}, gone by {fmt(to_orig(m))}",
        "MEDIUM": f"from {fmt(to_orig(l))} to {fmt(to_orig(h))}, peak at {fmt(to_orig(m))}",
        "HIGH": f"starts at {fmt(to_orig(m))}, fully from {fmt(to_orig(h))}",
    }
