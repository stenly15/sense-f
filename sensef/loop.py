"""The SENSE-F loop for one outer fold.

    split the training fold into fit (75%) and validation (25%)
    rule base = {} (ELSE = majority class)
    repeat for R rounds:
        semantic gradient on the fit data          (code)
        proposer writes k rules                     (LLM, or random for the ablation)
        for each proposed rule and its 1-condition variants:
            fit the numbers jointly with the rule base on fit data   (CMA-ES)
            drop it if CF <= 0 or support is too small
        champion vs challenger on validation: accept the best rule if it raises
        balanced accuracy; then try the next ones on top of the new champion
        try removing each rule; keep the removal if validation does not drop
        stop early after `patience` rounds without an accepted rule, or when validation
        balanced accuracy is 1.0 (then no rule can pass the gate)
    final refit of the numbers on the whole training fold; score the test fold once
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np

from .features import FeatureSpace
from .fit import fit_rulebase
from .gradient import build_gradient, gradient_text
from .metrics import classification_metrics, complexity, partitions_report, semantic_consistency
from .model import RuleBase, evaluate, gather, refresh_cf, rule_text, rulebase_report
from .prompts import classes_block, features_block, history_block, system_prompt, user_prompt


@dataclass
class Config:
    mode: str = "fuzzy"            # fuzzy | crisp
    proposer: str = "llm"          # llm | random
    rounds: int = 15
    k: int = 3                     # rules proposed per round
    max_rules: int = 15
    max_conds: int = 2
    patience: int = 4
    val_frac: float = 0.25
    min_gain: float = 1e-9         # strict improvement of validation balanced accuracy
    min_support: float = 2.0       # minimum firing mass on the rule's own class (fit data)
    tune: bool = True              # CMA-ES on partitions / thresholds
    lam: float = 0.1               # semantic anchor (fuzzy)
    tau: float = 0.1               # softmax temperature of the fitting objective
    balanced_cf: bool = True
    cf_rest: str = "mean"          # certainty factor: "mean" (CF_IV, default) or "sum" (CF_II, the first runs)
    max_evals: int = 1500
    anonymize: bool = False
    final_refit: bool = True
    history_len: int = 10
    fit_else: bool = False         # fuzzy: also fit the ELSE rule's weight (option; default keeps it at 1)


def inner_split(y, val_frac, seed):
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(y))
    try:
        return train_test_split(idx, test_size=val_frac, random_state=seed, stratify=y)
    except ValueError:
        return train_test_split(idx, test_size=val_frac, random_state=seed)


def _rule_dict(r, fs, class_names):
    conds = []
    for c in r.conds:
        d = {"feature": c.feature}
        if c.term is not None:
            d["term"] = c.term
        else:
            d.update(op=c.op, thr_scaled=c.thr, thr_original=fs.to_original(c.feature, c.thr))
        conds.append(d)
    return {"conds": conds, "class": class_names[r.cls], "cf": r.cf, "meta": r.meta}


def run_sense(fold, brief, cfg: Config, seed: int, proposer, log=print):
    t0 = time.time()
    C = len(fold.class_names)
    class_names = fold.class_names
    fit_idx, val_idx = inner_split(fold.y_train, cfg.val_frac, seed)
    fs = FeatureSpace(fold.feature_names, fold.X_train, anonymize=cfg.anonymize)
    fs.add_split("fit", fold.X_train[fit_idx])
    fs.add_split("val", fold.X_train[val_idx])
    fs.add_split("train", fold.X_train)
    fs.add_split("test", fold.X_test)
    y_fit, y_val = fold.y_train[fit_idx], fold.y_train[val_idx]
    y_tr, y_te = fold.y_train, fold.y_test
    counts_fit = np.bincount(y_fit, minlength=C)
    default_cls = int(np.argmax(counts_fit))

    class_show = [f"class_{i + 1}" for i in range(C)] if cfg.anonymize else list(class_names)
    alias = dict(zip(class_names, class_show))
    task = ("Classify anonymous records into the listed classes." if cfg.anonymize
            else (brief.get("task") or f"Classify records of the '{fold.dataset}' dataset into the listed classes."))
    system = system_prompt(cfg.mode, cfg.max_conds)

    rb = RuleBase(cfg.mode, C, default_cls)
    champ_val = evaluate(rb, fs, "val", y_val)["ba"]
    history, tried, rounds_log = [], set(), []
    trajectory = [{"round": 0, "val_ba": champ_val, "fit_ba": evaluate(rb, fs, "fit", y_fit)["ba"], "n_rules": 0}]
    no_gain = 0
    stop_reason = "rounds"
    fits = 0

    def fit(rbx, split, yy, s):
        nonlocal fits
        fits += 1
        return fit_rulebase(rbx, fs, split, yy, tune=cfg.tune, lam=cfg.lam, tau=cfg.tau,
                            balanced_cf=cfg.balanced_cf, max_evals=cfg.max_evals, seed=s,
                            fit_else=cfg.fit_else and cfg.mode == "fuzzy", cf_rest=cfg.cf_rest)

    def support_ok(rbx, j, split, yy):
        U = gather(fs, split, rbx.features_used())
        F = rbx.firing(U)
        r = rbx.rules[j]
        own = yy == r.cls
        need = min(cfg.min_support, max(1.0, own.sum() / 2))
        sup = float(F[j][own].sum())
        if r.cf <= 0:
            return False, sup, "cf"
        if sup < need:
            return False, sup, "support"
        return True, sup, ""

    def reject_texts(reason, cls_name):
        """(log outcome, message for the LLM) for a rule that failed the certainty or support check."""
        if reason == "support":
            return ("rejected: covers almost no points after fitting",
                    "rejected: after fitting it covers almost no points, so it adds nothing to the current rules")
        return ("rejected: fires at least as much on other classes (certainty <= 0)",
                f"rejected: it fires at least as much on other classes as on {cls_name} (certainty <= 0); "
                "it needs a condition that excludes those classes")

    for rnd in range(1, cfg.rounds + 1):
        g = build_gradient(rb, fs, y_fit, class_names, "fit", seed=seed * 1000 + rnd)
        if not g["confusions"]:
            stop_reason = "no errors on fit data"
            break
        rtexts = [rule_text(r, fs, class_names, show=True, class_alias=alias) for r in rb.rules]
        user = user_prompt(task=task, features_txt=features_block(fs, rb, brief, cfg.anonymize),
                           classes_txt=classes_block(class_names, class_show, brief, cfg.anonymize, counts_fit),
                           gradient_txt=gradient_text(g, fs, rb, class_show, rtexts),
                           history_txt=history_block(history, cfg.history_len), k=cfg.k, mode=cfg.mode)
        tag = f"{fold.dataset}|fold{fold.fold}|seed{seed}|round{rnd}|{cfg.mode}|anon{int(cfg.anonymize)}"
        proposals, invalid, raw = proposer.propose(system=system, user=user, fs=fs, class_show=class_show, tag=tag,
                                                   gradient=g, n_classes=C, k=cfg.k)
        rlog = {"round": rnd, "n_proposed": len(proposals) + len(invalid), "invalid": invalid, "candidates": [],
                "repairs": max(0, len(raw) - 1)}
        if rlog["repairs"]:
            rlog["first_answer_problem"] = getattr(proposer, "last_error", None)
        for reason in invalid[:3]:
            history.append({"text": "(invalid rule)", "outcome": reason})

        # ---- evaluate each candidate and its shorter variants against the current champion
        existing = {r.key() for r in rb.rules}
        evals = []
        for ci, cand in enumerate(proposals):
            ctext = rule_text(cand, fs, class_names, show=True, with_cf=False, class_alias=alias)
            entry = {"rule": rule_text(cand, fs, class_names, with_cf=False), "why": cand.meta.get("why", "")}
            if cand.key() in existing or cand.key() in tried:
                entry["outcome"] = "duplicate"
                history.append({"text": ctext, "outcome": "rejected: duplicate of a current rule or earlier attempt"})
                rlog["candidates"].append(entry)
                continue
            tried.add(cand.key())
            variants = [cand]
            if len(cand.conds) > 1:
                for drop in range(len(cand.conds)):
                    v = cand.copy()
                    del v.conds[drop]
                    variants.append(v)
            best, reasons = None, set()
            for vi, v in enumerate(variants):
                if v.key() in existing:
                    continue
                rb2 = rb.copy()
                rb2.rules.append(v.copy())
                rb2f, _ = fit(rb2, "fit", y_fit, seed * 100000 + rnd * 100 + ci * 10 + vi + 1)
                ok, sup, why_not = support_ok(rb2f, len(rb2f.rules) - 1, "fit", y_fit)
                if not ok:
                    reasons.add(why_not)
                    continue
                val = evaluate(rb2f, fs, "val", y_val)["ba"]
                cand_score = (val, -len(v.conds))
                if best is None or cand_score > best[0]:
                    best = (cand_score, v, rb2f, vi)
            if best is None:
                log_txt, llm_txt = reject_texts("cf" if "cf" in reasons else "support", alias[class_names[cand.cls]])
                entry["outcome"] = log_txt
                history.append({"text": ctext, "outcome": llm_txt})
                rlog["candidates"].append(entry)
                continue
            evals.append({"cand": cand, "ctext": ctext, "variant": best[1], "rb": best[2], "val": best[0][0],
                          "pruned": best[3] > 0, "entry": entry})

        # ---- greedy acceptance
        accepted = 0
        evals.sort(key=lambda e: -e["val"])
        for i, e in enumerate(evals):
            if len(rb.rules) >= cfg.max_rules:
                e["entry"]["outcome"] = "rejected: rule base full"
                history.append({"text": e["ctext"], "outcome": "rejected: rule base is full"})
                rlog["candidates"].append(e["entry"])
                continue
            if accepted == 0:
                new_rb, new_val = e["rb"], e["val"]
            else:  # champion changed: refit on top of it
                if e["variant"].key() in {r.key() for r in rb.rules}:
                    e["entry"]["outcome"] = "duplicate"
                    rlog["candidates"].append(e["entry"])
                    continue
                rb2 = rb.copy()
                rb2.rules.append(e["variant"].copy())
                new_rb, _ = fit(rb2, "fit", y_fit, seed * 100000 + rnd * 100 + 90 + i)
                ok, _, why_not = support_ok(new_rb, len(new_rb.rules) - 1, "fit", y_fit)
                if not ok:
                    log_txt, llm_txt = reject_texts(why_not, alias[class_names[e["variant"].cls]])
                    e["entry"]["outcome"] = log_txt + " (once this round's accepted rule was added)"
                    history.append({"text": e["ctext"], "outcome": llm_txt + " (given the rule accepted this round)"})
                    rlog["candidates"].append(e["entry"])
                    continue
                new_val = evaluate(new_rb, fs, "val", y_val)["ba"]
            gain = new_val - champ_val
            short = ""
            if e["pruned"]:
                short = " after dropping a useless condition: " + rule_text(e["variant"], fs, class_names, show=True,
                                                                             with_cf=False, class_alias=alias)
            if gain > cfg.min_gain:
                if e["pruned"]:
                    new_rb.rules[-1].meta["pruned_from"] = rule_text(e["cand"], fs, class_names, with_cf=False)
                rb, champ_val = new_rb, new_val
                accepted += 1
                e["entry"]["outcome"] = f"accepted (+{gain:.3f} val BA)" + (" [pruned]" if e["pruned"] else "")
                e["entry"]["accepted_rule"] = rule_text(e["variant"], fs, class_names, with_cf=False)
                history.append({"text": e["ctext"], "outcome": f"accepted{short} (validation +{gain:.3f})"})
            else:
                e["entry"]["outcome"] = f"rejected: no validation gain ({gain:+.3f})"
                history.append({"text": e["ctext"], "outcome": f"rejected: no gain on held-out data ({gain:+.3f})"
                                                               + (f"; best form was{short}" if short else "")})
            rlog["candidates"].append(e["entry"])

        # ---- try removing rules (smaller is better at equal validation score)
        removed = []
        if accepted and len(rb.rules) > 1:
            for j in reversed(range(len(rb.rules))):
                rb3 = rb.copy()
                gone = rb3.rules.pop(j)
                refresh_cf(rb3, fs, "fit", y_fit, cfg.balanced_cf, cfg.cf_rest)
                if any(r.cf <= 0 for r in rb3.rules):
                    continue
                v = evaluate(rb3, fs, "val", y_val)["ba"]
                if v >= champ_val:
                    removed.append(rule_text(gone, fs, class_names, with_cf=False))
                    history.append({"text": rule_text(gone, fs, class_names, show=True, with_cf=False,
                                                      class_alias=alias),
                                    "outcome": "removed later: not needed once newer rules were added"})
                    rb, champ_val = rb3, v
        if rb.mode == "fuzzy":
            used = set(rb.features_used())
            rb.partitions = {f: p for f, p in rb.partitions.items() if f in used}
        rlog.update(accepted=accepted, removed=removed, val_ba=champ_val, n_rules=len(rb.rules))
        rounds_log.append(rlog)
        trajectory.append({"round": rnd, "val_ba": champ_val, "fit_ba": evaluate(rb, fs, "fit", y_fit)["ba"],
                           "n_rules": len(rb.rules)})
        log(f"  round {rnd:2d}: proposed {rlog['n_proposed']}, invalid {len(invalid)}, accepted {accepted}, "
            f"rules {len(rb.rules)}, val BA {champ_val:.3f}")
        no_gain = 0 if accepted else no_gain + 1
        if champ_val >= 1.0 - 1e-9:
            stop_reason = "validation balanced accuracy is 1.0, so no new rule can pass the gate"
            break
        if no_gain >= cfg.patience:
            stop_reason = f"no accepted rule in {cfg.patience} rounds"
            break

    # ---- final refit on the whole training fold, then score the test fold once
    rb_final = rb
    if cfg.final_refit and rb.rules:
        rb_final, _ = fit(rb, "train", y_tr, seed * 100000 + 99999)
        keep = [r for r in rb_final.rules if r.cf > 0]
        if len(keep) < len(rb_final.rules):
            rb_final.rules = keep
            refresh_cf(rb_final, fs, "train", y_tr, cfg.balanced_cf, cfg.cf_rest)
    ev_te = evaluate(rb_final, fs, "test", y_te)
    ev_tr = evaluate(rb_final, fs, "train", y_tr)
    res = {
        "dataset": fold.dataset, "fold": fold.fold, "seed": seed, "config": asdict(cfg),
        "proposer": getattr(proposer, "name", "?"), "classes": class_names, "default_class": class_names[default_cls],
        "n_train": int(len(y_tr)), "n_test": int(len(y_te)),
        "test": classification_metrics(y_te, ev_te["pred"]),
        "train": classification_metrics(y_tr, ev_tr["pred"]),
        "val_ba_final_loop": champ_val,
        "else_rate_test": float((ev_te["winner"] == -1).mean()),
        **complexity(rb_final),
        "semantic": semantic_consistency(rb_final, fs, "train", y_tr),
        "rules": [_rule_dict(r, fs, class_names) for r in rb_final.rules],
        "rules_text": rulebase_report(rb_final, fs, class_names),
        "partitions": partitions_report(rb_final, fs) if cfg.mode == "fuzzy" else {},
        "else_weight": rb_final.else_w,
        "trajectory": trajectory, "rounds": rounds_log, "stop_reason": stop_reason,
        "fits": fits, "runtime_s": time.time() - t0, "data_notes": fold.notes,
    }
    return res
