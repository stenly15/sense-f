"""Feature expressions, scaling to [0, 1], and name aliases for the LLM.

A feature expression is either a base attribute name ("Plas") or a composite
of two base attributes with one operator: "Plas/Mass", "Plas-Age", "A+B".
Base attributes are min-max scaled with the training-fold range; composites
with their 1st-99th percentile range (ratios can be extreme). Values are
clipped to [0, 1].
"""
from __future__ import annotations

import re

import numpy as np

OPS = ("-", "/", "+")


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


class FeatureSpace:
    def __init__(self, base_names, X_ref, anonymize=False):
        self.base = list(base_names)
        self.index = {n: i for i, n in enumerate(self.base)}
        self.X_ref = np.asarray(X_ref, dtype=float)
        self.shown = {n: (f"x{i + 1}" if anonymize else n) for i, n in enumerate(self.base)}
        self._from_shown = {}
        for real, shown in self.shown.items():
            self._from_shown[_norm(shown)] = real
            if not anonymize:
                self._from_shown.setdefault(_norm(real), real)
        self._range = {}
        self._splits = {}
        self._cache = {}

    # ------------------------------------------------------------- data splits
    def add_split(self, name, X):
        self._splits[name] = np.asarray(X, dtype=float)
        for k in [k for k in self._cache if k[1] == name]:
            del self._cache[k]

    def n(self, split):
        return self._splits[split].shape[0]

    # ------------------------------------------------------------- parsing
    def parse(self, expr: str):
        """Return (a, op, b) for a composite or (a, None, None) for a base feature (real names)."""
        if expr in self.index:
            return expr, None, None
        # try every operator position, so base names that contain '/', '-' or '+' still work
        for i, ch in enumerate(expr):
            if ch in OPS:
                a, b = expr[:i], expr[i + 1:]
                if a in self.index and b in self.index:
                    return a, ch, b
        raise KeyError(expr)

    def resolve(self, text: str, allow_composites=True) -> str:
        """Map a feature written by the LLM (shown names) to a canonical expression (real names)."""
        t = str(text).strip()
        n = _norm(t)
        if n in self._from_shown:
            return self._from_shown[n]
        if allow_composites:
            # try every split position at an operator so names containing '/' or '-' still work
            for m in re.finditer(r"[-/+]", t):
                left, right = t[:m.start()].strip(), t[m.end():].strip()
                ln, rn = _norm(left), _norm(right)
                if ln in self._from_shown and rn in self._from_shown:
                    a, b = self._from_shown[ln], self._from_shown[rn]
                    if a == b:
                        raise ValueError(f"composite of a feature with itself: '{text}'")
                    return f"{a}{m.group(0)}{b}"
        raise ValueError(f"unknown feature '{text}'")

    def show(self, expr: str) -> str:
        a, op, b = self.parse(expr)
        if op is None:
            return self.shown[a]
        return f"{self.shown[a]}{op}{self.shown[b]}"

    def is_composite(self, expr):
        return self.parse(expr)[1] is not None

    # ------------------------------------------------------------- values
    def _raw_from(self, expr, X):
        a, op, b = self.parse(expr)
        va = X[:, self.index[a]]
        if op is None:
            return va
        vb = X[:, self.index[b]]
        if op == "-":
            return va - vb
        if op == "+":
            return va + vb
        # ratio: keep sign of the denominator, avoid division by ~0
        eps = 1e-6 * (np.nanmax(np.abs(self.X_ref[:, self.index[b]])) + 1.0)
        den = np.where(np.abs(vb) < eps, np.where(vb < 0, -eps, eps), vb)
        return va / den

    def range(self, expr):
        if expr not in self._range:
            r = self._raw_from(expr, self.X_ref)
            if self.is_composite(expr):
                lo, hi = np.nanpercentile(r, [1, 99])
            else:
                lo, hi = np.nanmin(r), np.nanmax(r)
            if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-12:
                hi = lo + 1.0
            self._range[expr] = (float(lo), float(hi))
        return self._range[expr]

    def raw(self, expr, split):
        return self._raw_from(expr, self._splits[split])

    def scaled(self, expr, split):
        key = (expr, split)
        if key not in self._cache:
            lo, hi = self.range(expr)
            u = (self.raw(expr, split) - lo) / (hi - lo)
            self._cache[key] = np.clip(u, 0.0, 1.0)
        return self._cache[key]

    def to_original(self, expr, u):
        lo, hi = self.range(expr)
        return lo + float(u) * (hi - lo)

    def to_scaled(self, expr, v):
        lo, hi = self.range(expr)
        return float(np.clip((float(v) - lo) / (hi - lo), 0.0, 1.0))


def fmt_num(v) -> str:
    """Compact human-readable number (3 significant digits)."""
    v = float(v)
    if v == 0 or not np.isfinite(v):
        return f"{v:g}"
    mag = abs(v)
    if mag >= 1000:
        return f"{v:.0f}"
    if mag >= 100:
        return f"{v:.1f}".rstrip("0").rstrip(".")
    return f"{v:.3g}"
