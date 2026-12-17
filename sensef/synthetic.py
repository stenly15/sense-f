"""Synthetic data with known fuzzy rules, to check rule recovery.

"fault": machine readings; a fault is likely when
    temperature is HIGH AND vibration is HIGH,   or
    pressure is LOW AND load is HIGH.
Labels are drawn with probability = max of the two rule firings (so the
boundary is genuinely gradual), then 3% of labels are flipped. "humidity" is
an irrelevant feature. The true rules and word meanings are in briefs/fault.json.
"""
from __future__ import annotations

import numpy as np

from .data import Dataset


def _ramp(x, a, b):
    return np.clip((x - a) / (b - a), 0.0, 1.0)


def make_dataset(kind="fault", n=600, seed=7) -> Dataset:
    if kind != "fault":
        raise ValueError(f"unknown synthetic dataset '{kind}'")
    rng = np.random.default_rng(seed)
    temperature = rng.uniform(40, 110, n)
    vibration = rng.uniform(0, 12, n)
    pressure = rng.uniform(1, 9, n)
    load = rng.uniform(10, 100, n)
    humidity = rng.uniform(20, 90, n)
    r1 = _ramp(temperature, 80, 95) * _ramp(vibration, 5, 8)
    r2 = (1 - _ramp(pressure, 2.5, 4)) * _ramp(load, 70, 85)
    p = np.maximum(r1, r2)
    y = (rng.random(n) < p).astype(int)
    flip = rng.random(n) < 0.03
    y[flip] = 1 - y[flip]
    X = np.column_stack([temperature, vibration, pressure, load, humidity])
    return Dataset("synthetic:fault", ["temperature", "vibration", "pressure", "load", "humidity"],
                   ["normal", "fault"], X, y)
