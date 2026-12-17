"""Fit the numbers of a rule base with CMA-ES (the LLM never sets them).

fuzzy: the shared partition (l, m, h) of every feature used by the rule base,
       with a small pull toward the default partition ("semantic anchor"), so a
       word keeps roughly its everyday meaning unless the data insists.
crisp: one threshold per condition, starting from the LLM's number. During
       fitting thresholds are softened with a sigmoid (soft margins); the
       final rule base uses hard thresholds.

The objective is a soft balanced accuracy on the fit data (softmax over the
class scores of the single-winner scheme). Certainty factors are recomputed
from the data inside every evaluation.
"""
from __future__ import annotations

import warnings

import numpy as np

from . import fuzzy
from .model import (SOFT_WIDTH, RuleBase, certainty_factors, gather, refresh_cf,
                    soft_balanced_accuracy)


def _cma(f, x0, sigma0, max_evals, seed):
    import cma
    x0 = np.clip(np.asarray(x0, float), 0.0, 1.0)
    best_x, best_f = x0.copy(), f(x0)
    if len(x0) == 1:
        for v in np.linspace(0.0, 1.0, 201):
            fv = f(np.array([v]))
            if fv < best_f - 1e-12:
                best_x, best_f = np.array([v]), fv
        return best_x, best_f
    opts = {"bounds": [0.0, 1.0], "seed": int(seed) % (2**31 - 1) + 1, "maxfevals": int(max_evals),
            "verbose": -9, "tolfun": 1e-7, "tolx": 1e-5}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        es = cma.CMAEvolutionStrategy(x0, sigma0, opts)
        es.optimize(f)
    if es.result.fbest is not None and es.result.fbest < best_f:
        best_x, best_f = np.asarray(es.result.xbest), float(es.result.fbest)
    return best_x, best_f


def fit_rulebase(rb: RuleBase, fs, split, y, *, tune=True, lam=0.1, tau=0.1, balanced_cf=True,
                 max_evals=1500, seed=1, fit_else=False, cf_rest="mean") -> tuple:
    """Return (fitted copy of rb, info dict). The input rule base is not modified."""
    rb = rb.copy()
    info = {"evals": 0, "objective": None}
    if not rb.rules:
        return rb, info
    feats = rb.features_used()
    U = gather(fs, split, feats)
    cls = rb.cls_array()
    C, d = rb.n_classes, rb.default_cls

    if rb.mode == "fuzzy":
        if tune:
            f_idx = {f: i for i, f in enumerate(feats)}
            plan = [[(f_idx[c.feature], fuzzy.TERM_INDEX[c.term]) for c in r.conds] for r in rb.rules]
            Uarr = [U[f] for f in feats]
            default = np.asarray(fuzzy.DEFAULT)
            counter = {"n": 0}

            def objective(x):
                counter["n"] += 1
                parts = [fuzzy.decode(x[3 * i:3 * i + 3]) for i in range(len(feats))]
                ew = float(np.clip(x[-1], 0.0, 1.0)) if fit_else else rb.else_w
                M = [fuzzy.memberships(Uarr[i], parts[i]) for i in range(len(feats))]
                F = np.ones((len(plan), len(y)))
                for j, conds in enumerate(plan):
                    for fi, ti in conds:
                        F[j] *= M[fi][ti]
                cf, _ = certainty_factors(F, cls, y, C, balanced_cf, cf_rest)
                sba = soft_balanced_accuracy(F, cf, cls, y, C, d, tau, ew)
                reg = np.mean([np.sum((np.asarray(p) - default) ** 2) for p in parts])
                return -sba + lam * reg

            x0 = np.concatenate([rb.partition(f) for f in feats] + ([[rb.else_w]] if fit_else else []))
            dim = len(x0)
            xb, fb = _cma(objective, x0, 0.1, min(max_evals, 100 + 40 * dim), seed)
            for i, f in enumerate(feats):
                rb.partitions[f] = fuzzy.decode(xb[3 * i:3 * i + 3])
            if fit_else:
                rb.else_w = float(np.clip(xb[-1], 0.0, 1.0))
            info.update(evals=counter["n"], objective=float(fb))
        refresh_cf(rb, fs, split, y, balanced_cf, cf_rest)
        return rb, info

    # crisp
    conds = [c for r in rb.rules for c in r.conds]
    if tune:
        owner = []
        for j, r in enumerate(rb.rules):
            owner.extend([j] * len(r.conds))
        owner = np.array(owner)
        signs = np.array([1.0 if c.op == ">" else -1.0 for c in conds])
        Uc = np.vstack([U[c.feature] for c in conds])
        counter = {"n": 0}

        def objective(x):
            counter["n"] += 1
            z = signs[:, None] * (Uc - np.asarray(x)[:, None]) / SOFT_WIDTH
            S = 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))
            F = np.ones((len(rb.rules), len(y)))
            for k in range(len(conds)):
                F[owner[k]] *= S[k]
            cf, _ = certainty_factors(F, cls, y, C, balanced_cf, cf_rest)
            return -soft_balanced_accuracy(F, cf, cls, y, C, d, tau)

        x0 = np.array([c.thr if c.thr is not None else 0.5 for c in conds])
        xb, fb = _cma(objective, x0, 0.1, min(max_evals, 100 + 60 * len(x0)), seed)
        for c, v in zip(conds, xb):
            c.thr = float(np.clip(v, 0.0, 1.0))
        info.update(evals=counter["n"], objective=float(fb))
    refresh_cf(rb, fs, split, y, balanced_cf, cf_rest)
    return rb, info
