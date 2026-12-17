"""Rules, rule bases and fuzzy / crisp inference.

Inference (both modes): single winner rule. Each rule j has firing F_j(x) in
[0, 1] and a certainty factor CF_j. The rule base also has an implicit ELSE
rule for the default class (majority of the fit data) with firing
1 - max_j F_j(x) and weight 1. The class of the strongest of
{F_j(x) * CF_j} and the ELSE score is predicted.

* crisp mode: F_j is 0 or 1, so the ELSE rule wins exactly when no rule fires.
* fuzzy mode: a rule wins only where it fires clearly enough to beat
  "no rule applies" (with ELSE weight w, a rule with CF c needs F > w / (w + c)).
  w = 1 by default; fit_else=True fits it with the partitions (an option: on wine and
  iris with fixed rule structures it did not help).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from . import fuzzy
from .features import fmt_num

SOFT_WIDTH = 0.03   # crisp soft-threshold width on the scaled axis (fitting only)


@dataclass
class Cond:
    feature: str                 # canonical feature expression (real names)
    term: str | None = None      # fuzzy mode: LOW / MEDIUM / HIGH
    op: str | None = None        # crisp mode: '>' or '<'
    thr: float | None = None     # crisp mode: threshold on the scaled axis


@dataclass
class Rule:
    conds: list
    cls: int
    cf: float = 0.0
    meta: dict = field(default_factory=dict)

    def key(self):
        return (tuple(sorted((c.feature, c.term or c.op) for c in self.conds)), self.cls)

    def features(self):
        return [c.feature for c in self.conds]

    def copy(self):
        return copy.deepcopy(self)


class RuleBase:
    def __init__(self, mode: str, n_classes: int, default_cls: int):
        assert mode in ("fuzzy", "crisp")
        self.mode = mode
        self.n_classes = n_classes
        self.default_cls = default_cls
        self.rules: list = []
        self.partitions: dict = {}      # fuzzy: feature -> (l, m, h)
        self.else_w: float = 1.0          # strength of the ELSE rule (fitted in fuzzy mode)

    def copy(self):
        return copy.deepcopy(self)

    def features_used(self):
        seen = []
        for r in self.rules:
            for f in r.features():
                if f not in seen:
                    seen.append(f)
        return seen

    def n_conditions(self):
        return sum(len(r.conds) for r in self.rules)

    def partition(self, feature):
        return self.partitions.get(feature, fuzzy.DEFAULT)

    # ------------------------------------------------------------------ firing
    def firing(self, U: dict, soft=False) -> np.ndarray:
        """U: feature -> scaled values for one data split. Returns (n_rules, n)."""
        n = len(next(iter(U.values()))) if U else 0
        F = np.ones((len(self.rules), n))
        for j, r in enumerate(self.rules):
            for c in r.conds:
                u = U[c.feature]
                if self.mode == "fuzzy":
                    F[j] *= fuzzy.membership(u, self.partition(c.feature), c.term)
                else:
                    if soft:
                        z = (u - c.thr) / SOFT_WIDTH if c.op == ">" else (c.thr - u) / SOFT_WIDTH
                        F[j] *= 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))
                    else:
                        F[j] *= (u > c.thr) if c.op == ">" else (u <= c.thr)
        return F

    def cls_array(self):
        return np.array([r.cls for r in self.rules], dtype=int)

    def cf_array(self):
        return np.array([r.cf for r in self.rules], dtype=float)


def gather(fs, split, features) -> dict:
    return {f: fs.scaled(f, split) for f in features}


# ---------------------------------------------------------------------- certainty factors
def class_weights(y, n_classes):
    counts = np.bincount(y, minlength=n_classes).astype(float)
    w = np.zeros(n_classes)
    nz = counts > 0
    w[nz] = len(y) / (nz.sum() * counts[nz])
    return w


def certainty_factors(F, rule_cls, y, n_classes, balanced=True, rest="mean"):
    """Penalized certainty factor per rule (class-balanced by default).

    With s_c the (weighted) firing on points of the rule's class, s_rest the firing on all
    other points and C the number of classes present in y:
      rest="mean" (default): CF_j = (s_c - s_rest / (C - 1)) / (s_c + s_rest)
                             = c_j - mean of the other classes' confidences
                             (Ishibuchi & Yamamoto's CF_IV). Positive when the rule's class
                             confidence beats 1/C.
      rest="sum":            CF_j = (s_c - s_rest) / (s_c + s_rest)  (CF_II; positive only when
                             the class confidence beats 0.5, which is very strict with many
                             classes, especially when class weights make rare classes heavy).
    Both are identical for two classes.
    Also returns the (unweighted) support on the rule's own class.
    """
    if F.shape[0] == 0:
        return np.zeros(0), np.zeros(0)
    w = class_weights(y, n_classes) if balanced else np.ones(n_classes)
    wy = w[y]
    own = (y[None, :] == rule_cls[:, None])
    s_c = (F * own * wy).sum(axis=1)
    s_r = (F * (~own) * wy).sum(axis=1)
    tot = s_c + s_r
    if rest == "mean":
        c_eff = max(2, int((np.bincount(y, minlength=n_classes) > 0).sum()))
        pen = s_r / (c_eff - 1)
    elif rest == "sum":
        pen = s_r
    else:
        raise ValueError(f"rest must be 'mean' or 'sum', not {rest!r}")
    cf = np.where(tot > 1e-12, (s_c - pen) / np.maximum(tot, 1e-12), 0.0)
    support = (F * own).sum(axis=1)
    return cf, support


# ---------------------------------------------------------------------- inference
def class_scores(F, cf, rule_cls, n_classes, default_cls, else_w=1.0):
    """(C, n) class scores of the single-winner scheme including the ELSE rule."""
    n = F.shape[1] if F.ndim == 2 and F.shape[0] else None
    if n is None:
        raise ValueError("class_scores needs at least one rule; handle empty rule bases outside")
    W = F * np.maximum(cf, 0.0)[:, None]
    S = np.zeros((n_classes, n))
    for c in range(n_classes):
        m = rule_cls == c
        if m.any():
            S[c] = W[m].max(axis=0)
    else_score = else_w * (1.0 - F.max(axis=0))
    S[default_cls] = np.maximum(S[default_cls], else_score) + 1e-12
    return S


def predict_from(F, cf, rule_cls, n_classes, default_cls, n_points=None, else_w=1.0):
    if F.shape[0] == 0:
        return np.full(n_points, default_cls, dtype=int), np.full(n_points, -1, dtype=int)
    S = class_scores(F, cf, rule_cls, n_classes, default_cls, else_w)
    pred = S.argmax(axis=0)
    W = F * np.maximum(cf, 0.0)[:, None]
    win = W.argmax(axis=0)
    winner = np.where(pred == rule_cls[win], win, -1)
    winner = np.where(W.max(axis=0) >= else_w * (1.0 - F.max(axis=0)), winner, -1)
    return pred, winner


def soft_balanced_accuracy(F, cf, rule_cls, y, n_classes, default_cls, tau=0.1, else_w=1.0):
    if F.shape[0] == 0:
        p = (y == default_cls).astype(float)
    else:
        S = class_scores(F, cf, rule_cls, n_classes, default_cls, else_w) / tau
        S = S - S.max(axis=0, keepdims=True)
        E = np.exp(S)
        P = E / E.sum(axis=0, keepdims=True)
        p = P[y, np.arange(len(y))]
    vals = [p[y == c].mean() for c in range(n_classes) if (y == c).any()]
    return float(np.mean(vals))


def balanced_accuracy(y, pred, n_classes=None):
    classes = np.unique(y)
    return float(np.mean([(pred[y == c] == c).mean() for c in classes]))


# ---------------------------------------------------------------------- whole-rule-base helpers
def evaluate(rb: RuleBase, fs, split, y=None, soft=False):
    """Return dict with pred, winner, firing (and BA if y is given)."""
    n = fs.n(split)
    U = gather(fs, split, rb.features_used())
    F = rb.firing(U, soft=soft) if rb.rules else np.zeros((0, n))
    pred, winner = predict_from(F, rb.cf_array(), rb.cls_array(), rb.n_classes, rb.default_cls, n_points=n,
                                else_w=rb.else_w)
    out = {"pred": pred, "winner": winner, "F": F}
    if y is not None:
        out["ba"] = balanced_accuracy(y, pred)
        out["acc"] = float((pred == y).mean())
    return out


def refresh_cf(rb: RuleBase, fs, split, y, balanced=True, rest="mean"):
    """Recompute CFs on a split; returns supports."""
    if not rb.rules:
        return np.zeros(0)
    U = gather(fs, split, rb.features_used())
    F = rb.firing(U)
    cf, sup = certainty_factors(F, rb.cls_array(), y, rb.n_classes, balanced, rest)
    for r, v in zip(rb.rules, cf):
        r.cf = float(v)
    return sup


# ---------------------------------------------------------------------- rendering
def cond_text(c: Cond, fs, show=False, original=True):
    name = fs.show(c.feature) if show else c.feature
    if c.term is not None:
        return f"{name} is {c.term}"
    thr = fs.to_original(c.feature, c.thr) if original else c.thr
    return f"{name} {c.op} {fmt_num(thr)}"


def rule_text(r: Rule, fs, class_names, show=False, with_cf=True, class_alias=None):
    cname = class_names[r.cls]
    if class_alias:
        cname = class_alias[cname]
    s = "IF " + " AND ".join(cond_text(c, fs, show) for c in r.conds) + f" THEN {cname}"
    if with_cf:
        s += f" (CF {r.cf:.2f})"
    return s


def rulebase_report(rb: RuleBase, fs, class_names) -> list:
    """Rules in original units, plus what each word means after tuning (fuzzy)."""
    lines = []
    for r in rb.rules:
        line = rule_text(r, fs, class_names)
        if rb.mode == "fuzzy":
            means = []
            for c in r.conds:
                d = fuzzy.describe(rb.partition(c.feature), lambda u, f=c.feature: fs.to_original(f, u), fmt_num)
                means.append(f"{c.feature} {c.term} = {d[c.term]}")
            line += "   [" + "; ".join(means) + "]"
        lines.append(line)
    cname = class_names[rb.default_cls]
    lines.append(f"ELSE {cname}" + (f" (weight {rb.else_w:.2f})" if abs(rb.else_w - 1.0) > 1e-9 else ""))
    return lines
