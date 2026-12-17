#!/usr/bin/env python3
"""Tables, statistics and figures for the paper.

  python scripts/analyze.py --results results --control sensef_llm --crisp crisp_llm

Reads every results/<variant>/ folder (SENSE variants and baselines) and writes to
results/analysis/:
  main_table.{csv,md,tex}   balanced accuracy (and rules) per dataset x method, mean and average rank
  stats.md                  Wilcoxon fuzzy vs crisp; Friedman + Holm (control vs each method)
  ablation.{md,csv}         each ablation vs its full method on the same runs (dataset, fold, seed)
  semantic.csv / llm_usage.csv
  rules.md                  final rule bases (fold 1, seed 0), next to the true rules for synthetic data
  fig_accuracy_vs_rules.{png,pdf}, fig_learning_curves.{png,pdf}, fig_partitions_<dataset>.{png,pdf}
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sensef import fuzzy                     # noqa: E402
from sensef.data import BRIEF_DIR            # noqa: E402
from sensef.results import collect           # noqa: E402

LABELS = {
    "sensef_llm": "SENSE-F", "crisp_llm": "SENSE (crisp)", "sensef_llm_anon": "SENSE-F, names hidden",
    "crisp_llm_anon": "SENSE crisp, names hidden", "sensef_random": "SENSE-F, no LLM",
    "crisp_random": "SENSE crisp, no LLM", "sensef_llm_notune": "SENSE-F, no tuning",
    "sensef_llm_fitelse": "SENSE-F, fitted ELSE weight",
    "crisp_llm_notune": "SENSE crisp, no tuning", "chi": "Chi", "ripper": "RIPPER", "cart4": "CART (depth 4)",
    "rf": "Random forest", "majority": "Majority", "furia": "FURIA",
}
# validated with the dataviz skill's validator (all-pairs, light): blue, orange, aqua
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8c8c8c"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def label(v):
    return LABELS.get(v, v)


def load_all(root: Path) -> pd.DataFrame:
    frames = []
    for d in sorted(p for p in root.iterdir() if p.is_dir() and p.name not in ("analysis", "dry_run")):
        df = collect(d)
        if len(df):
            df["variant"] = d.name
            frames.append(df)
    if not frames:
        raise SystemExit(f"no results under {root}")
    df = pd.concat(frames, ignore_index=True)
    # Columns such as n_rules are None for random forest, which makes pandas store them as text-like
    # "object" columns; scipy's tests then refuse them. Turn every column whose values are all numbers
    # (or missing) back into a numeric column.
    for c in df.columns:
        if df[c].dtype == object:
            conv = pd.to_numeric(df[c], errors="coerce")
            if conv.notna().sum() == df[c].notna().sum():
                df[c] = conv
    return df


def style(ax):
    ax.set_facecolor("white")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def spread(values, min_gap):
    """Return positions close to `values` but at least `min_gap` apart (1-D label de-overlap)."""
    order = np.argsort(values)
    pos = np.asarray(values, float)[order].copy()
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + min_gap)
    shift = (np.asarray(values, float)[order] - pos).mean()      # keep the group centred
    pos += shift
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + min_gap)
    out = np.empty_like(pos)
    out[order] = pos
    return out


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight", facecolor="white")


# ---------------------------------------------------------------------------- tables
def fold_warnings(df):
    """Methods compared on a dataset should cover the same folds."""
    msgs = []
    fb = df.groupby(["dataset", "variant"])["fold"].apply(lambda s: tuple(sorted(set(s))))
    for ds, sub in fb.groupby(level=0):
        if sub.nunique() > 1:
            parts = ", ".join(f"{label(v)} {list(f)}" for (_, v), f in sub.items())
            msgs.append(f"WARNING {ds}: methods cover different folds ({parts}); finish the runs before comparing.")
    return msgs


def main_table(df, out, order):
    g = df.groupby(["dataset", "variant"]).agg(ba=("test_ba", "mean"), ba_sd=("test_ba", "std"),
                                               acc=("test_acc", "mean"), rules=("n_rules", "mean"),
                                               conds=("avg_conditions", "mean")).reset_index()
    g.to_csv(out / "per_dataset_method.csv", index=False)
    ba = g.pivot(index="dataset", columns="variant", values="ba")[order]
    rules = g.pivot(index="dataset", columns="variant", values="rules")[order]
    ablation_set = {abl for abl, _, _ in ABLATIONS}
    # ablations are compared in ablation.md; the majority-class baseline is shown for reference only
    main_methods = [v for v in order if v not in ablation_set and v != "majority"]
    complete = ba[main_methods].dropna()
    ranks = complete.rank(axis=1, ascending=False).mean()
    cells = ba.copy().astype(object)
    for ds in ba.index:
        for v in order:
            b, r = ba.loc[ds, v], rules.loc[ds, v]
            cells.loc[ds, v] = "-" if pd.isna(b) else (f"{b:.3f}" + ("" if pd.isna(r) else f" ({r:.1f})"))
    cells.loc["Mean"] = [f"{ba[v].mean():.3f}" + ("" if pd.isna(rules[v].mean()) else f" ({rules[v].mean():.1f})")
                         for v in order]
    cells.loc["Avg. rank"] = [f"{ranks[v]:.2f}" if v in ranks else "-" for v in order]
    cells.columns = [label(v) for v in order]
    cells.to_csv(out / "main_table.csv")
    md = ["| Dataset | " + " | ".join(cells.columns) + " |", "|---" * (len(cells.columns) + 1) + "|"]
    for ds, row in cells.iterrows():
        md.append(f"| {ds} | " + " | ".join(row.values) + " |")
    note = ("\nBalanced accuracy on the test folds (mean over folds and seeds); number of rules in brackets. "
            f"Average rank over the {len(complete)} datasets where every main method has results (1 = best); "
            "ablations (compared with their full method in ablation.md) and the majority baseline have no rank.\n")
    seeds = df.groupby("variant")["seed"].apply(lambda s: tuple(sorted(set(s))))
    common = seeds.mode().iloc[0] if len(seeds) else ()
    odd = [f"{label(v)} {list(s)}" for v, s in seeds.items() if v in order and s != common]
    if odd:
        note += (f"\nMost methods use seeds {list(common)}, but: {', '.join(odd)}. Their means here are not fully "
                 "comparable; ablation.md compares each ablation with its full method on the same runs.\n")
    warn = fold_warnings(df)
    if warn:
        note += "\n" + "\n".join(warn) + "\n"
    (out / "main_table.md").write_text("\n".join(md) + note, encoding="utf-8")
    tex = cells.to_latex(escape=True, column_format="l" + "c" * len(cells.columns))
    (out / "main_table.tex").write_text(tex, encoding="utf-8")
    return ba, rules, complete


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def statistics(df, ba, rules, complete, control, crisp, out):
    L = ["# Statistical tests", ""]
    if control in ba and crisp in ba:
        pair = ba[[control, crisp]].astype(float).dropna()
        L.append(f"## {label(control)} vs {label(crisp)} (RQ1)")
        if len(pair) >= 5:
            w = stats.wilcoxon(pair[control], pair[crisp], zero_method="zsplit")
            L.append(f"- Balanced accuracy, dataset means (n={len(pair)}): mean difference "
                     f"{(pair[control] - pair[crisp]).mean():+.4f}, Wilcoxon p = {w.pvalue:.4f}; "
                     f"wins/ties/losses {(pair[control] > pair[crisp]).sum()}/"
                     f"{(pair[control] == pair[crisp]).sum()}/{(pair[control] < pair[crisp]).sum()}")
        pr = rules[[control, crisp]].astype(float).dropna()
        if len(pr) >= 5:
            w = stats.wilcoxon(pr[control], pr[crisp], zero_method="zsplit")
            L.append(f"- Number of rules, dataset means: mean difference {(pr[control] - pr[crisp]).mean():+.2f}, "
                     f"Wilcoxon p = {w.pvalue:.4f}")
        a = df[df.variant == control].set_index(["dataset", "fold", "seed"])["test_ba"]
        b = df[df.variant == crisp].set_index(["dataset", "fold", "seed"])["test_ba"]
        j = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
        if len(j) >= 10:
            w = stats.wilcoxon(j["a"], j["b"], zero_method="zsplit")
            L.append(f"- Fold-level pairs (n={len(j)}, not independent; secondary): mean difference "
                     f"{(j['a'] - j['b']).mean():+.4f}, Wilcoxon p = {w.pvalue:.4f}")
        L.append("")
    complete = complete.astype(float)
    methods = list(complete.columns)
    if len(methods) >= 3 and len(complete) >= 5:
        fr = stats.friedmanchisquare(*[complete[m] for m in methods])
        L.append(f"## Friedman test over {len(methods)} methods and {len(complete)} datasets (balanced accuracy)")
        L.append(f"- chi2 = {fr.statistic:.2f}, p = {fr.pvalue:.4g}")
        ranks = complete.rank(axis=1, ascending=False).mean().sort_values()
        L.append("- Average ranks: " + ", ".join(f"{label(m)} {r:.2f}" for m, r in ranks.items()))
        if control in methods:
            raw = {}
            for m in methods:
                if m == control:
                    continue
                d = complete[control] - complete[m]
                raw[m] = 1.0 if np.allclose(d, 0) else stats.wilcoxon(complete[control], complete[m],
                                                                         zero_method="zsplit").pvalue
            adj = holm(raw)
            L.append(f"- {label(control)} vs each method (Wilcoxon on dataset means, Holm-adjusted):")
            for m in sorted(raw, key=lambda k: raw[k]):
                diff = (complete[control] - complete[m]).mean()
                L.append(f"  - vs {label(m)}: mean difference {diff:+.4f}, p = {raw[m]:.4f}, Holm p = {adj[m]:.4f}")
    (out / "stats.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


ABLATIONS = [  # (ablation variant, the full method it is compared with, what the ablation removes)
    ("sensef_random", "sensef_llm", "LLM replaced by random rule proposals (fuzzy)"),
    ("crisp_random", "crisp_llm", "LLM replaced by random rule proposals (crisp)"),
    ("sensef_llm_anon", "sensef_llm", "feature and class names hidden from the LLM (fuzzy)"),
    ("crisp_llm_anon", "crisp_llm", "feature and class names hidden from the LLM (crisp)"),
    ("sensef_llm_notune", "sensef_llm", "no CMA-ES tuning (fuzzy)"),
    ("crisp_llm_notune", "crisp_llm", "no CMA-ES tuning (crisp)"),
    ("sensef_llm_fitelse", "sensef_llm", "fitted ELSE weight (fuzzy)"),
]


def ablation_table(df, out):
    """Compare each ablation with its full method on the SAME runs (dataset, fold, seed).

    Ablations are usually run with one seed while the main methods have three, so the main
    table's means are not a fair comparison; this table is.
    """
    L = ["# Ablations on matched runs", "",
         "Each ablation is compared with its full method only on the runs both have (same dataset, fold and seed). "
         "Balanced accuracy on the test folds; number of rules in brackets. Positive difference = the ablation is better.",
         ""]
    rows = []
    key = ["dataset", "fold", "seed"]
    for abl, full, what in ABLATIONS:
        if abl not in set(df.variant) or full not in set(df.variant):
            continue
        a = df[df.variant == abl].set_index(key)[["test_ba", "n_rules"]]
        f = df[df.variant == full].set_index(key)[["test_ba", "n_rules"]]
        j = f.join(a, lsuffix="_full", rsuffix="_abl", how="inner").dropna(subset=["test_ba_full", "test_ba_abl"])
        if not len(j):
            continue
        j["diff"] = j.test_ba_abl - j.test_ba_full
        L.append(f"## {label(abl)} vs {label(full)}: {what}")
        L.append(f"Matched runs: {len(j)} (seeds {sorted(set(j.index.get_level_values('seed')))})")
        L.append("")
        L.append(f"| Dataset | {label(full)} | {label(abl)} | Difference |")
        L.append("|---|---|---|---|")
        per = j.groupby(level="dataset").mean()
        for ds, r in per.iterrows():
            L.append(f"| {ds} | {r.test_ba_full:.3f} ({r.n_rules_full:.1f}) | {r.test_ba_abl:.3f} ({r.n_rules_abl:.1f}) "
                     f"| {r['diff']:+.3f} |")
            rows.append({"ablation": label(abl), "full": label(full), "dataset": ds, "runs": int((j.index.get_level_values("dataset") == ds).sum()),
                         "ba_full": r.test_ba_full, "ba_ablation": r.test_ba_abl, "diff": r["diff"],
                         "rules_full": r.n_rules_full, "rules_ablation": r.n_rules_abl})
        L.append(f"| Mean | {per.test_ba_full.mean():.3f} ({per.n_rules_full.mean():.1f}) | "
                 f"{per.test_ba_abl.mean():.3f} ({per.n_rules_abl.mean():.1f}) | {per['diff'].mean():+.3f} |")
        L.append("")
        w_t_l = ((j["diff"] > 1e-12).sum(), (j["diff"].abs() <= 1e-12).sum(), (j["diff"] < -1e-12).sum())
        line = f"- Runs where the ablation is better / equal / worse: {w_t_l[0]} / {w_t_l[1]} / {w_t_l[2]}"
        if len(j) >= 10 and not np.allclose(j["diff"], 0):
            p_run = stats.wilcoxon(j.test_ba_abl, j.test_ba_full, zero_method="zsplit").pvalue
            line += f"; Wilcoxon over runs p = {p_run:.4f} (runs share datasets, so treat as secondary)"
        L.append(line)
        if len(per) >= 5 and not np.allclose(per["diff"], 0):
            p_ds = stats.wilcoxon(per.test_ba_abl, per.test_ba_full, zero_method="zsplit").pvalue
            L.append(f"- Wilcoxon over dataset means (n={len(per)}): p = {p_ds:.4f}")
        else:
            L.append(f"- Only {len(per)} datasets: no test over datasets yet (needs at least 5).")
        L.append("")
    if rows:
        pd.DataFrame(rows).round(4).to_csv(out / "ablation.csv", index=False)
        (out / "ablation.md").write_text("\n".join(L) + "\n", encoding="utf-8")
        print("\n".join(L))


def usage_tables(df, out):
    sem = df[df["mode"].notna()].groupby("variant").agg(
        direction_agreement=("dir_agreement", "mean"), partition_shift=("partition_shift", "mean"),
        squeezed_terms=("squeezed_terms", "mean"), avg_conditions=("avg_conditions", "mean"),
        else_rate=("else_rate", "mean")).round(3)
    sem.index = [label(v) for v in sem.index]
    sem.to_csv(out / "semantic.csv")
    llm = df[df["proposer"] == "llm"].groupby("variant").agg(
        runs=("test_ba", "size"), llm_calls=("llm_calls", "sum"), cached=("llm_cached", "sum"),
        prompt_tokens=("prompt_tokens", "sum"), completion_tokens=("completion_tokens", "sum"),
        proposed=("n_proposed", "sum"), invalid=("n_invalid", "sum"), accepted=("n_accepted", "sum"),
        repairs=("n_repairs", "sum"), truncated=("llm_truncated", "sum"),
        rounds=("rounds_run", "mean"))
    if len(llm):
        llm = llm.astype(float)
        llm["invalid_rate"] = (llm.invalid / llm.proposed.replace(0, np.nan)).round(3)
        llm["acceptance_rate"] = (llm.accepted / (llm.proposed - llm.invalid).replace(0, np.nan)).round(3)
        llm.index = [label(v) for v in llm.index]
        llm.to_csv(out / "llm_usage.csv")
    return sem, llm


# ---------------------------------------------------------------------------- figures
def fig_accuracy_vs_rules(ba, rules, control, crisp, out):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    style(ax)
    pts = []
    for v in ba.columns:
        r = rules[v].mean()
        if pd.isna(r) or v == "majority" or r <= 0:
            continue
        pts.append((v, r, ba[v].mean()))
    if not pts:
        plt.close(fig)
        return
    for v, x, y in pts:
        color = BLUE if v == control else ORANGE if v == crisp else GRAY
        ax.scatter([x], [y], s=64, color=color, edgecolor="white", linewidth=2, zorder=3)
    xs = np.array([p[1] for p in pts])
    ys = np.array([p[2] for p in pts] + ([ba["rf"].mean()] if "rf" in ba.columns else []))
    ax.set_xscale("log")
    ax.set_xlim(xs.min() / 1.6, xs.max() * 3.5)                 # room for labels on the right
    pad = max(0.02, (ys.max() - ys.min()) * 0.15)
    ax.set_ylim(ys.min() - pad, ys.max() + pad)
    # labels to the right of each point, spread vertically so they never overlap
    yl = spread([p[2] for p in pts], (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.055)
    for (v, x, y), ylab in zip(pts, yl):
        ax.annotate(label(v), (x, y), xytext=(x * 1.12, ylab), textcoords="data", va="center", fontsize=9,
                    color=TEXT if v in (control, crisp) else TEXT2,
                    arrowprops=dict(arrowstyle="-", color="#bdbdbd", linewidth=0.6) if abs(ylab - y) > 1e-9 else None)
    if "rf" in ba.columns:
        y = ba["rf"].mean()
        ax.axhline(y, color=GRAY, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        ax.annotate("Random forest (no rules)", (ax.get_xlim()[0], y), xytext=(4, 4), textcoords="offset points",
                    ha="left", fontsize=8, color=TEXT2)
    ax.set_xlabel("Number of rules (mean over datasets, log scale)", color=TEXT, fontsize=10)
    ax.set_ylabel("Balanced accuracy (mean over datasets)", color=TEXT, fontsize=10)
    ax.set_title("Accuracy vs rule-base size", loc="left", color=TEXT, fontsize=11)
    save(fig, out, "fig_accuracy_vs_rules")
    plt.close(fig)


def _trajectories(root, variant):
    rows = []
    for p in (root / variant).rglob("fold*_seed*.json"):
        d = json.loads(p.read_text(encoding="utf-8"))
        t = d.get("trajectory")
        if t:
            rows.append([x["val_ba"] for x in t])
    return rows


def fig_learning_curves(root, variants, out, rounds=15):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    style(ax)
    colors = [BLUE, ORANGE, AQUA]
    drawn, ends = 0, []
    for v, c in zip(variants, colors):
        rows = _trajectories(root, v)
        if not rows:
            continue
        M = np.full((len(rows), rounds + 1), np.nan)
        for i, r in enumerate(rows):
            r = r[:rounds + 1]
            M[i, :len(r)] = r
            M[i, len(r):] = r[-1]          # carry the final value forward after early stopping
        gain = M - M[:, [0]]
        mean = gain.mean(axis=0)
        ax.plot(range(rounds + 1), mean, color=c, linewidth=2, label=label(v))
        ends.append((label(v), mean[-1]))
        drawn += 1
    if not drawn:
        plt.close(fig)
        return
    lo, hi = ax.get_ylim()
    for (name, y), yl in zip(ends, spread([e[1] for e in ends], (hi - lo) * 0.06)):
        ax.annotate(name, (rounds, y), xytext=(rounds + 0.4, yl), textcoords="data", va="center", fontsize=9,
                    color=TEXT)
    ax.set_xlim(0, rounds + 4.5)
    ax.set_xticks(range(0, rounds + 1, 3))
    ax.set_xlabel("Round (one LLM proposal each)", color=TEXT, fontsize=10)
    ax.set_ylabel("Validation balanced accuracy gain", color=TEXT, fontsize=10)
    ax.set_title("Is it learning? Mean gain over the empty rule base", loc="left", color=TEXT, fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    save(fig, out, "fig_learning_curves")
    plt.close(fig)


def fig_partitions(root, variant, dataset, out, fold=1, seed=0):
    import matplotlib.pyplot as plt
    p = root / variant / dataset.replace(":", "_") / f"fold{fold}_seed{seed}.json"
    if not p.exists():
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    parts = d.get("partitions") or {}
    feats = list(parts)[:4]
    if not feats:
        return
    fig, axes = plt.subplots(1, len(feats), figsize=(3.2 * len(feats), 2.6), squeeze=False)
    for ax, f in zip(axes[0], feats):
        style(ax)
        lo_o, m_o, hi_o = parts[f]["original"]
        sc = parts[f]["scaled"]
        # recover the original-unit axis from the scaled points: x_orig = a + b*u
        b = (hi_o - lo_o) / (sc[2] - sc[0]) if sc[2] != sc[0] else 1.0
        a = lo_o - b * sc[0]
        u = np.linspace(0, 1, 400)
        x = a + b * u
        Md = fuzzy.memberships(u, fuzzy.DEFAULT)
        Mt = fuzzy.memberships(u, sc)
        for k, (name, c) in enumerate(zip(("LOW", "MEDIUM", "HIGH"), (BLUE, ORANGE, AQUA))):
            ax.plot(x, Md[k], color=GRAY, linewidth=1, linestyle=(0, (3, 3)),
                    label="default partition" if k == 0 else None)
            ax.plot(x, Mt[k], color=c, linewidth=2, label=f"{name} (tuned)")
        ax.set_ylim(0, 1.05)
        ax.set_title(f, loc="left", fontsize=10, color=TEXT)
        ax.set_xlabel("original units", fontsize=8, color=TEXT2)
    axes[0][0].set_ylabel("membership", fontsize=9, color=TEXT)
    handles, labels_ = axes[0][0].get_legend_handles_labels()
    order = [1, 2, 3, 0] if len(handles) == 4 else list(range(len(handles)))
    fig.legend([handles[i] for i in order], [labels_[i] for i in order], loc="upper right", ncol=4,
               frameon=False, fontsize=8, bbox_to_anchor=(1.0, 1.02))
    fig.suptitle(f"{dataset}: what the words mean after tuning ({label(variant)}, fold {fold})", x=0.01,
                 ha="left", fontsize=10, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, out, f"fig_partitions_{dataset.replace(':', '_')}")
    plt.close(fig)


def rules_md(root, variants, out, fold=1, seed=0):
    L = ["# Final rule bases (fold 1, seed 0)", ""]
    datasets = sorted({p.parent.name for v in variants for p in (root / v).rglob("fold*_seed*.json")})
    for ds in datasets:
        L.append(f"## {ds}")
        brief = BRIEF_DIR / f"{ds.split('_', 1)[-1] if ds.startswith('synthetic_') else ds}.json"
        if brief.exists():
            tr = json.loads(brief.read_text(encoding="utf-8")).get("true_rules")
            if tr:
                L.append("True rules:")
                L += [f"    {r}" for r in tr]
        for v in variants:
            p = root / v / ds / f"fold{fold}_seed{seed}.json"
            if not p.exists():
                continue
            d = json.loads(p.read_text(encoding="utf-8"))
            L.append(f"{label(v)} (test balanced accuracy {d['test']['balanced_accuracy']:.3f}):")
            L += [f"    {r}" for r in d["rules_text"]]
            whys = []
            for r in d["rules"]:
                m = r.get("meta", {})
                if m.get("why"):
                    whys.append(m["why"] + (f" [said about the longer rule it was pruned from: {m['pruned_from']}]"
                                            if m.get("pruned_from") else ""))
            if whys:
                L.append("  LLM's reasons:")
                L += [f"    - {w}" for w in whys]
        L.append("")
    (out / "rules.md").write_text("\n".join(L), encoding="utf-8")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--control", default="sensef_llm")
    p.add_argument("--crisp", default="crisp_llm")
    p.add_argument("--no-llm", default="sensef_random", help="variant used as third learning curve")
    p.add_argument("--partition-datasets", default="", help="datasets for membership plots (default: up to 3)")
    a = p.parse_args(argv)
    root = Path(a.results)
    out = root / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    df = load_all(root)
    df.to_csv(out / "all_runs.csv", index=False)
    preferred = [a.control, a.crisp, "sensef_llm_fitelse", "sensef_llm_anon", "sensef_random", "sensef_llm_notune",
                 "crisp_random",
                 "furia", "chi", "ripper", "cart4", "rf", "majority"]
    present = list(df.variant.unique())
    preferred = list(dict.fromkeys(preferred))          # control may also be one of the defaults
    order = [v for v in preferred if v in present] + sorted(v for v in present if v not in preferred)
    ba, rules, complete = main_table(df, out, order)
    print(open(out / "main_table.md", encoding="utf-8").read())
    statistics(df, ba, rules, complete, a.control, a.crisp, out)
    ablation_table(df, out)
    sem, llm = usage_tables(df, out)
    print("\nSemantic consistency:\n", sem.to_string())
    if len(llm):
        print("\nLLM usage:\n", llm.to_string())
    fig_accuracy_vs_rules(ba, rules, a.control, a.crisp, out)
    fig_learning_curves(root, [v for v in (a.control, a.crisp, a.no_llm) if v in present], out)
    ds_list = [d for d in a.partition_datasets.split(",") if d] or sorted(df[df.variant == a.control].dataset.unique())[:3]
    for ds in ds_list:
        fig_partitions(root, a.control, ds, out)
    rules_md(root, [v for v in (a.control, a.crisp) if v in present], out)
    print(f"\nWrote tables, stats and figures to {out}/")


if __name__ == "__main__":
    main()
