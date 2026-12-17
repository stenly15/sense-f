"""Semantic gradient: code that describes what the current rule base gets wrong.

It is computed on the fit data only and is identical in fuzzy and crisp mode
(only the rule language the LLM must answer in differs), so the fuzzy-vs-crisp
comparison isolates the rule language.

Contents:
  * per-class recall and the current rules (how often each wins, precision, CF)
  * the largest confusions (true class -> predicted class); for each, the
    features that best separate the missed points from the points correctly
    given the predicted class (rank-based separation, medians in original
    units, share of LOW/MEDIUM/HIGH), a few composite candidates (A-B, A/B)
    that separate better than either part, and example rows
  * false alarms: rules that win on many points of other classes
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.stats import rankdata

from . import fuzzy
from .features import fmt_num
from .model import evaluate


def separation(a, b):
    """2*|AUC-0.5| in [0,1] and direction (+1 if a tends to be higher than b)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) == 0 or len(b) == 0:
        return 0.0, 0
    r = rankdata(np.concatenate([a, b]))
    auc = (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))
    return float(abs(auc - 0.5) * 2), (1 if auc > 0.5 else -1)


def _shares(u, part):
    return fuzzy.memberships(u, part).mean(axis=1)


def _feature_stats(fs, rb, split, idx_a, idx_b, features):
    rows = []
    for f in features:
        u = fs.scaled(f, split)
        raw = fs.raw(f, split)
        sep, direction = separation(u[idx_a], u[idx_b])
        rows.append({
            "feature": f, "sep": sep, "dir": direction,
            "med_a": float(np.median(raw[idx_a])), "med_b": float(np.median(raw[idx_b])),
            "shares_a": _shares(u[idx_a], rb.partition(f)).tolist(),
            "shares_b": _shares(u[idx_b], rb.partition(f)).tolist(),
        })
    rows.sort(key=lambda d: -d["sep"])
    return rows


def _composites(fs, split, idx_a, idx_b, stats, top=5, keep=2, margin=0.05):
    base = [s for s in stats if not fs.is_composite(s["feature"])][:top]
    sep_of = {s["feature"]: s["sep"] for s in stats}
    out = []
    for s1, s2 in itertools.combinations(base, 2):
        a, b = s1["feature"], s2["feature"]
        for expr in (f"{a}-{b}", f"{a}/{b}", f"{b}/{a}"):
            u = fs.scaled(expr, split)
            sep, d = separation(u[idx_a], u[idx_b])
            if sep > max(sep_of[a], sep_of[b]) + margin:
                out.append({"feature": expr, "sep": sep, "dir": d,
                            "med_a": float(np.median(fs.raw(expr, split)[idx_a])),
                            "med_b": float(np.median(fs.raw(expr, split)[idx_b]))})
    out.sort(key=lambda d: -d["sep"])
    # one composite per feature pair
    seen, res = set(), []
    for c in out:
        pair = frozenset(fs.parse(c["feature"])[0::2])
        if pair not in seen:
            seen.add(pair)
            res.append(c)
    return res[:keep]


def build_gradient(rb, fs, y, class_names, split="fit", max_pairs=3, top_feats=4, n_examples=4, seed=0):
    rng = np.random.default_rng(seed)
    ev = evaluate(rb, fs, split, y)
    pred, winner = ev["pred"], ev["winner"]
    C = rb.n_classes
    feats = list(fs.base)
    g = {"ba": ev["ba"], "acc": ev["acc"], "n": len(y), "classes": [], "rules": [], "confusions": [],
         "false_alarms": [], "else": {}, "composites": []}
    for c in range(C):
        m = y == c
        if m.any():
            g["classes"].append({"cls": c, "n": int(m.sum()), "recall": float((pred[m] == c).mean())})
    for j, r in enumerate(rb.rules):
        w = winner == j
        g["rules"].append({"j": j, "wins": int(w.sum()),
                           "precision": float((y[w] == r.cls).mean()) if w.any() else None, "cf": r.cf})
    e = winner == -1
    g["else"] = {"n": int(e.sum()), "by_class": {int(c): int((y[e] == c).sum()) for c in range(C) if (y[e] == c).any()}}

    # confusions
    pairs = {}
    for t, p in zip(y, pred):
        if t != p:
            pairs[(int(t), int(p))] = pairs.get((int(t), int(p)), 0) + 1
    for (t, p), cnt in sorted(pairs.items(), key=lambda kv: -kv[1])[:max_pairs]:
        A = np.where((y == t) & (pred == p))[0]
        B = np.where((y == p) & (pred == p))[0]
        if len(B) < 3:
            B = np.where(y == p)[0]
        stats = _feature_stats(fs, rb, split, A, B, feats)
        comps = _composites(fs, split, A, B, stats)
        show_feats = [s["feature"] for s in stats[:6]]
        ex_a = rng.choice(A, size=min(n_examples, len(A)), replace=False)
        ex_b = rng.choice(B, size=min(2, len(B)), replace=False) if len(B) else []
        g["confusions"].append({
            "true": t, "pred": p, "count": cnt, "stats": stats[:top_feats], "composites": comps,
            "example_features": show_feats,
            "examples_missed": [[float(fs.raw(f, split)[i]) for f in show_feats] for i in ex_a],
            "examples_ref": [[float(fs.raw(f, split)[i]) for f in show_feats] for i in ex_b],
        })
        for c in comps:
            if c["feature"] not in g["composites"]:
                g["composites"].append(c["feature"])

    # false alarms
    for j, r in enumerate(rb.rules):
        w = winner == j
        wrong = np.where(w & (y != r.cls))[0]
        right = np.where(w & (y == r.cls))[0]
        if len(wrong) >= 3 and len(wrong) / max(w.sum(), 1) > 0.25:
            stats = _feature_stats(fs, rb, split, wrong, right if len(right) >= 3 else np.where(y == r.cls)[0], feats)
            g["false_alarms"].append({"j": j, "wrong": int(len(wrong)), "wins": int(w.sum()), "stats": stats[:3]})
    return g


# ---------------------------------------------------------------------- text
def _shares_txt(s):
    return f"LOW {s[0]:.0%} / MED {s[1]:.0%} / HIGH {s[2]:.0%}"


def gradient_text(g, fs, rb, class_show, rule_texts):
    """Render the gradient for the prompt. class_show: list of class names as shown to the LLM."""
    L = []
    L.append(f"Fit data: {g['n']} points. Balanced accuracy {g['ba']:.3f}, accuracy {g['acc']:.3f}.")
    L.append("Recall per class: " + ", ".join(f"{class_show[c['cls']]} {c['recall']:.0%} (n={c['n']})"
                                              for c in g["classes"]))
    L.append("")
    L.append("## Current rule base")
    if not rb.rules:
        L.append(f"(empty) Every point gets the default class {class_show[rb.default_cls]}.")
    for r, txt in zip(g["rules"], rule_texts):
        prec = "n/a" if r["precision"] is None else f"{r['precision']:.0%}"
        L.append(f"R{r['j'] + 1}: {txt} | wins on {r['wins']} points, {prec} correct")
    if rb.rules:
        bc = ", ".join(f"{class_show[c]} {n}" for c, n in g["else"]["by_class"].items())
        L.append(f"ELSE {class_show[rb.default_cls]} | used on {g['else']['n']} points ({bc})")
    L.append("")
    L.append("## Largest errors")
    if not g["confusions"]:
        L.append("No errors on the fit data.")
    for k, cf in enumerate(g["confusions"], 1):
        t, p = class_show[cf["true"]], class_show[cf["pred"]]
        L.append(f"E{k}: {cf['count']} points of class {t} are predicted as {p}.")
        L.append(f"  How these missed points differ from points correctly predicted as {p}:")
        for s in cf["stats"]:
            word = "higher" if s["dir"] > 0 else "lower"
            L.append(f"  - {fs.show(s['feature'])}: {word} in the missed points "
                     f"(median {fmt_num(s['med_a'])} vs {fmt_num(s['med_b'])}; separation {s['sep']:.2f}); "
                     f"missed: {_shares_txt(s['shares_a'])}; correct {p}: {_shares_txt(s['shares_b'])}")
        for c in cf["composites"]:
            word = "higher" if c["dir"] > 0 else "lower"
            L.append(f"  - composite {fs.show(c['feature'])} separates better than its parts: {word} in the missed "
                     f"points (median {fmt_num(c['med_a'])} vs {fmt_num(c['med_b'])}; separation {c['sep']:.2f})")
        hdr = ", ".join(fs.show(f) for f in cf["example_features"])
        L.append(f"  Examples ({hdr}):")
        for row in cf["examples_missed"]:
            L.append(f"    missed {t}: " + ", ".join(fmt_num(v) for v in row))
        for row in cf["examples_ref"]:
            L.append(f"    correct {p}: " + ", ".join(fmt_num(v) for v in row))
    if g["false_alarms"]:
        L.append("")
        L.append("## False alarms (rules that win on points of other classes)")
        for fa in g["false_alarms"]:
            L.append(f"R{fa['j'] + 1} wins on {fa['wins']} points, {fa['wrong']} of them wrong. "
                     f"Wrong vs right points:")
            for s in fa["stats"]:
                word = "higher" if s["dir"] > 0 else "lower"
                L.append(f"  - {fs.show(s['feature'])}: {word} in the wrong points "
                         f"(median {fmt_num(s['med_a'])} vs {fmt_num(s['med_b'])}; separation {s['sep']:.2f})")
    return "\n".join(L)
