"""Metrics: accuracy, complexity and semantic consistency."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score

from . import fuzzy
from .features import fmt_num


def classification_metrics(y, pred):
    classes = np.unique(y)
    return {
        "accuracy": float((pred == y).mean()),
        "balanced_accuracy": float(np.mean([(pred[y == c] == c).mean() for c in classes])),
        "macro_f1": float(f1_score(y, pred, labels=classes, average="macro", zero_division=0)),
    }


def complexity(rb):
    n = len(rb.rules)
    k = rb.n_conditions()
    return {"n_rules": n, "n_conditions": k, "avg_conditions": (k / n) if n else 0.0}


def semantic_consistency(rb, fs, split, y):
    """Do the words the proposer chose agree with the data?

    word_agreement (stored as direction_agreement): share of conditions whose word,
    in its everyday meaning (the default partition), fits the rule's class better
    than the other classes. Each condition is read the way the rule uses it: among
    the points where the rule's other conditions hold (weighted by their firing),
    the mean membership of the word must be higher for the rule's class than for the
    other classes. Crisp conditions are read as words too: '>' = HIGH, '<' = LOW.
    Example: in "PetalWidth > 0.7 AND PetalLength < 5.1 -> versicolor", PetalLength
    is judged among wide-petalled flowers, where versicolor's petals are indeed shorter.
    For fuzzy rule bases also: how far tuning moved each used partition from the
    default (mean |shift| on the scaled axis), and how many used words were squeezed
    below 0.15 of the range (a word that no longer means much).
    """
    total = agree = 0
    per_cond = []
    for r in rb.rules:
        own = y == r.cls
        if own.all() or not own.any():
            continue
        for i, c in enumerate(r.conds):
            w = np.ones(len(y))
            for j, d in enumerate(r.conds):
                if j == i:
                    continue
                u = fs.scaled(d.feature, split)
                if d.term is not None:
                    w = w * fuzzy.membership(u, rb.partition(d.feature), d.term)
                else:
                    w = w * ((u > d.thr) if d.op == ">" else (u <= d.thr))
            if w[own].sum() < 1e-9 or w[~own].sum() < 1e-9:
                continue          # the other conditions leave nothing to compare against
            word = c.term if c.term is not None else ("HIGH" if c.op == ">" else "LOW")
            mu = fuzzy.membership(fs.scaled(c.feature, split), fuzzy.DEFAULT, word)
            m_own = float((mu * w)[own].sum() / w[own].sum())
            m_oth = float((mu * w)[~own].sum() / w[~own].sum())
            ok = m_own > m_oth
            total += 1
            agree += int(ok)
            per_cond.append({"feature": c.feature, "word": word, "class": int(r.cls), "agrees": bool(ok),
                             "membership_class": round(m_own, 3), "membership_others": round(m_oth, 3)})
    out = {"direction_agreement": (agree / total) if total else None, "n_conditions_checked": total,
           "conditions": per_cond}
    if rb.mode == "fuzzy" and rb.rules:
        used = rb.features_used()
        shifts = [fuzzy.shift(rb.partition(f)) for f in used]
        squeezed = 0
        for r in rb.rules:
            for c in r.conds:
                l, m, h = rb.partition(c.feature)
                width = {"LOW": m, "MEDIUM": h - l, "HIGH": 1 - m}[c.term]
                squeezed += int(width < 0.15)
        out.update(partition_shift_mean=float(np.mean(shifts)), partition_shift_max=float(np.max(shifts)),
                   squeezed_terms=squeezed)
    return out


def partitions_report(rb, fs):
    rep = {}
    for f in rb.features_used():
        p = rb.partition(f)
        rep[f] = {"scaled": [round(v, 4) for v in p],
                  "original": [float(fs.to_original(f, v)) for v in p],
                  "terms": fuzzy.describe(p, lambda u, f=f: fs.to_original(f, u), fmt_num)}
    return rep
