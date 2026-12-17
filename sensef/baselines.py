"""Baselines on the same outer folds.

chi       Chi et al. (1996) fuzzy rule classifier (the classification counterpart of
          Wang-Mendel): one rule per occupied cell of the 3-term grid, class and
          certainty factor from data, single winner rule. Same partitions as SENSE-F
          (default, untuned) and the same class-balanced penalized CF.
ripper    RIPPER (wittgenstein) one-vs-rest: classes learned from rarest to most
          frequent; the first class whose rule set fires is predicted, else the
          most frequent class (JRip-style ordering).
cart4     decision tree, depth <= 4 (rules = leaves).
rf        random forest, 300 trees (accuracy reference; not interpretable).
majority  always the most frequent training class.
FURIA is run in WEKA, see scripts/run_furia.py.
"""
from __future__ import annotations

import warnings

import numpy as np

from . import fuzzy
from .metrics import classification_metrics
from .model import certainty_factors


def _minmax(Xtr, Xte):
    lo, hi = Xtr.min(axis=0), Xtr.max(axis=0)
    span = np.where(hi - lo < 1e-12, 1.0, hi - lo)
    return np.clip((Xtr - lo) / span, 0, 1), np.clip((Xte - lo) / span, 0, 1)


def chi(Xtr, ytr, Xte, n_classes, seed=0):
    Utr, Ute = _minmax(Xtr, Xte)
    d = Utr.shape[1]
    Mtr = np.stack([fuzzy.memberships(Utr[:, j], fuzzy.DEFAULT) for j in range(d)])   # (d, 3, n)
    Mte = np.stack([fuzzy.memberships(Ute[:, j], fuzzy.DEFAULT) for j in range(d)])
    cells = np.unique(Mtr.argmax(axis=1).T, axis=0)                                   # (R, d)

    def firing(M, cells):
        F = np.ones((len(cells), M.shape[2]))
        for j in range(d):
            F *= M[j][cells[:, j]]
        return F

    Ftr = firing(Mtr, cells)
    # class per cell: the class with the largest (balanced) firing mass
    w = np.bincount(ytr, minlength=n_classes).astype(float)
    w = np.where(w > 0, len(ytr) / (np.maximum(w, 1) * (w > 0).sum()), 0.0)
    mass = np.stack([(Ftr * (ytr == c) * w[c]).sum(axis=1) for c in range(n_classes)], axis=1)
    cls = mass.argmax(axis=1)
    cf, _ = certainty_factors(Ftr, cls, ytr, n_classes, balanced=True, rest="sum")  # unchanged since the first runs
    keep = cf > 0
    cells, cls, cf = cells[keep], cls[keep], cf[keep]
    Fte = firing(Mte, cells)
    W = Fte * cf[:, None]
    majority = int(np.bincount(ytr).argmax())
    pred = np.where(W.max(axis=0) > 0, cls[W.argmax(axis=0)], majority)
    return pred, {"n_rules": int(len(cells)), "n_conditions": int(len(cells) * d), "avg_conditions": float(d)}


def ripper(Xtr, ytr, Xte, n_classes, seed=0, feature_names=None):
    import pandas as pd
    import wittgenstein as lw
    names = [f"f{i}" for i in range(Xtr.shape[1])]
    dtr = pd.DataFrame(Xtr, columns=names)
    dte = pd.DataFrame(Xte, columns=names)
    order = list(np.argsort(np.bincount(ytr, minlength=n_classes), kind="stable"))
    order = [c for c in order if (ytr == c).any()]
    default = order[-1]
    models = []
    for c in order[:-1]:
        df = dtr.copy()
        df["_y"] = (ytr == c).astype(int)
        clf = lw.RIPPER(random_state=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf.fit(df, class_feat="_y", pos_class=1)
        models.append((c, clf))
    pred = np.full(len(Xte), default)
    decided = np.zeros(len(Xte), bool)
    n_rules = n_conds = 0
    for c, clf in models:
        hit = np.asarray(clf.predict(dte), bool) & ~decided
        pred[hit] = c
        decided |= hit
        n_rules += len(clf.ruleset_.rules)
        n_conds += sum(len(r.conds) for r in clf.ruleset_.rules)
    return pred, {"n_rules": n_rules, "n_conditions": n_conds, "avg_conditions": n_conds / n_rules if n_rules else 0.0}


def cart4(Xtr, ytr, Xte, n_classes, seed=0):
    from sklearn.tree import DecisionTreeClassifier
    t = DecisionTreeClassifier(max_depth=4, random_state=seed, class_weight=None).fit(Xtr, ytr)
    tree = t.tree_
    depths, stack = [], [(0, 0)]
    while stack:
        node, dpt = stack.pop()
        if tree.children_left[node] == -1:
            depths.append(dpt)
        else:
            stack += [(tree.children_left[node], dpt + 1), (tree.children_right[node], dpt + 1)]
    return t.predict(Xte), {"n_rules": len(depths), "n_conditions": int(sum(depths)),
                            "avg_conditions": float(np.mean(depths))}


def rf(Xtr, ytr, Xte, n_classes, seed=0):
    from sklearn.ensemble import RandomForestClassifier
    m = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1).fit(Xtr, ytr)
    return m.predict(Xte), {"n_rules": None, "n_conditions": None, "avg_conditions": None}


def majority(Xtr, ytr, Xte, n_classes, seed=0):
    return np.full(len(Xte), int(np.bincount(ytr).argmax())), {"n_rules": 0, "n_conditions": 0, "avg_conditions": 0.0}


METHODS = {"chi": chi, "ripper": ripper, "cart4": cart4, "rf": rf, "majority": majority}


def run_baseline(name, fold, seed=0):
    C = len(fold.class_names)
    pred, cx = METHODS[name](fold.X_train, fold.y_train, fold.X_test, C, seed=seed)
    return {"dataset": fold.dataset, "fold": fold.fold, "seed": seed, "method": name,
            "test": classification_metrics(fold.y_test, np.asarray(pred, int)), **cx}
