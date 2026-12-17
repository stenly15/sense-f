#!/usr/bin/env python3
"""Run SENSE-F (fuzzy) or crisp SENSE over datasets x folds x seeds.

Examples
  # check data, briefs and the LLM budget (no API calls)
  python scripts/run_sensef.py --datasets all --dry-run

  # main runs
  python scripts/run_sensef.py --datasets all --mode fuzzy --seeds 0,1,2 --workers 6
  python scripts/run_sensef.py --datasets all --mode crisp --seeds 0,1,2 --workers 6

  # ablations
  python scripts/run_sensef.py --datasets all --mode fuzzy --anonymize
  python scripts/run_sensef.py --datasets all --mode fuzzy --proposer random
  python scripts/run_sensef.py --datasets all --mode fuzzy --no-tune

Results go to results/<variant>/<dataset>/fold<k>_seed<s>.json (+ .llm.jsonl with
every prompt and answer) and results/<variant>/runs.csv. Finished runs are
skipped, so an interrupted command can simply be started again.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sensef.data import load_brief, load_folds           # noqa: E402
from sensef.loop import Config, run_sense                 # noqa: E402
from sensef.results import collect                        # noqa: E402

DEFAULT_DATASETS = ["iris", "wine", "pima", "wisconsin", "heart", "bupa", "haberman", "newthyroid", "glass", "ecoli"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", default="all", help="comma list, or 'all' (the 10 KEEL sets); "
                   "also sk:iris, sk:wine, synthetic:fault, csv:file.csv:target")
    p.add_argument("--data-dir", default="data/keel")
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--folds", default="", help="subset of folds, e.g. 1,2 (default: all)")
    p.add_argument("--seeds", default="0")
    p.add_argument("--mode", choices=["fuzzy", "crisp"], default="fuzzy")
    p.add_argument("--proposer", choices=["llm", "random"], default="llm")
    p.add_argument("--anonymize", action="store_true", help="hide feature/class names and descriptions (RQ4)")
    p.add_argument("--no-tune", action="store_true", help="no CMA-ES (fuzzy: default partitions; crisp: LLM numbers)")
    p.add_argument("--rounds", type=int, default=15)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--max-rules", type=int, default=15)
    p.add_argument("--max-conds", type=int, default=2)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--lam", type=float, default=0.1, help="semantic anchor strength (fuzzy)")
    p.add_argument("--val-frac", type=float, default=0.25)
    p.add_argument("--max-evals", type=int, default=1500)
    p.add_argument("--no-final-refit", action="store_true")
    p.add_argument("--cf-rest", choices=["mean", "sum"], default="mean",
                   help="certainty factor: mean = CF_IV (default), sum = CF_II (used by the first runs)")
    p.add_argument("--fit-else", action="store_true",
                   help="fuzzy: also fit the ELSE rule's weight (default: fixed at 1)")
    # LLM
    p.add_argument("--backend", default=None, help="openai | anthropic (env SENSEF_BACKEND)")
    p.add_argument("--model", default=None, help="env SENSEF_MODEL")
    p.add_argument("--base-url", default=None, help="env SENSEF_BASE_URL")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-tokens", type=int, default=4000, help="answer length limit (you pay only for tokens used)")
    p.add_argument("--cache-dir", default=".cache/llm")
    # bookkeeping
    p.add_argument("--out", default="results")
    p.add_argument("--name", default="", help="variant folder name (default: built from the options)")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--dry-run", action="store_true", help="print the first prompt and a budget estimate; no LLM calls")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def variant_name(a):
    if a.name:
        return a.name
    parts = ["sensef" if a.mode == "fuzzy" else "crisp", a.proposer]
    if a.anonymize:
        parts.append("anon")
    if a.no_tune:
        parts.append("notune")
    if a.mode == "fuzzy" and abs(a.lam - 0.1) > 1e-12:
        parts.append(f"lam{a.lam:g}")
    if a.mode == "fuzzy" and a.fit_else:
        parts.append("fitelse")
    if a.cf_rest != "mean":
        parts.append(f"cf{a.cf_rest}")
    return "_".join(parts)


def make_config(a):
    return Config(mode=a.mode, proposer=a.proposer, rounds=a.rounds, k=a.k, max_rules=a.max_rules,
                  max_conds=a.max_conds, patience=a.patience, val_frac=a.val_frac, tune=not a.no_tune,
                  lam=a.lam, max_evals=a.max_evals, anonymize=a.anonymize, final_refit=not a.no_final_refit,
                  fit_else=a.fit_else, cf_rest=a.cf_rest)


def _job(a, dataset, fold_no, seed, out_file):
    from sensef.llm import LLMClient
    from sensef.proposers import LLMProposer, RandomProposer
    folds = load_folds(dataset, a.data_dir, a.n_folds)
    fold = next(f for f in folds if f.fold == fold_no)
    brief = load_brief(dataset, fold.feature_names, fold.class_names)
    cfg = make_config(a)
    client = None
    if a.proposer == "llm":
        client = LLMClient(backend=a.backend, model=a.model, base_url=a.base_url, temperature=a.temperature,
                           max_tokens=a.max_tokens, cache_dir=a.cache_dir,
                           log_path=str(out_file).replace(".json", ".llm.jsonl"))
        proposer = LLMProposer(client, cfg.mode, cfg.max_conds)
    else:
        proposer = RandomProposer(cfg.mode, cfg.max_conds, seed=seed * 7919 + fold_no)
    prefix = f"[{dataset} fold{fold_no} seed{seed}]"
    log = (lambda *m: None) if a.quiet else (lambda *m: print(prefix, *m, flush=True))
    res = run_sense(fold, brief, cfg, seed, proposer, log=log)
    res["variant"] = variant_name(a)
    res["llm_usage"] = dict(client.usage) if client else None
    res["llm_model"] = client.model if client else None
    res["llm_settings"] = client.settings() if client else None
    res["brief_unmatched"] = brief["unmatched"]
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    os.replace(tmp, out_file)
    return f"{prefix} test BA {res['test']['balanced_accuracy']:.3f}, rules {res['n_rules']}, " \
           f"{res['runtime_s']:.0f}s"


class _Stop(Exception):
    pass


class _Capture:
    name = "capture"

    def __init__(self):
        self.system = self.user = None

    def propose(self, *, system, user, **_):
        self.system, self.user = system, user
        raise _Stop()


def dry_run(a, datasets, folds_sel, seeds):
    out = Path(a.out) / "dry_run"
    out.mkdir(parents=True, exist_ok=True)
    cfg = make_config(a)
    tot_tokens = tot_calls = 0
    print(f"Variant: {variant_name(a)}   rounds={cfg.rounds} k={cfg.k} patience={cfg.patience}")
    for ds in datasets:
        folds = load_folds(ds, a.data_dir, a.n_folds)
        f = folds[0]
        brief = load_brief(ds, f.feature_names, f.class_names)
        cap = _Capture()
        try:
            run_sense(f, brief, cfg, 0, cap, log=lambda *m: None)
        except _Stop:
            pass
        n_folds = len([x for x in folds if not folds_sel or x.fold in folds_sel])
        prompt_tok = (len(cap.system or "") + len(cap.user or "")) / 3.5 if cap.user else 0
        # later prompts grow with rules and history: assume +40% on average
        per_call = prompt_tok * 1.4 + 450
        calls = n_folds * len(seeds) * cfg.rounds * 1.1
        tot_tokens += calls * per_call
        tot_calls += calls
        (out / f"prompt_{ds.replace(':', '_')}.txt").write_text(
            f"=== SYSTEM ===\n{cap.system}\n\n=== USER ===\n{cap.user}\n", encoding="utf-8")
        cls_counts = {c: int((f.y_train == i).sum() + (f.y_test == i).sum()) for i, c in enumerate(f.class_names)}
        print(f"\n{ds}: {len(folds)} folds ({f.source}), {f.X_train.shape[0] + f.X_test.shape[0]} rows, "
              f"{len(f.feature_names)} features, classes {cls_counts}")
        print(f"  brief: {brief['path'] or 'MISSING'}; unmatched features: {brief['unmatched'] or 'none'}")
        if f.notes:
            print(f"  notes: {'; '.join(f.notes)}")
        print(f"  first prompt ~{prompt_tok:.0f} tokens; up to {calls:.0f} calls (early stopping usually cuts this)")
    print(f"\nUpper bound for this command: ~{tot_calls:.0f} LLM calls, ~{tot_tokens / 1e6:.1f}M tokens in total "
          f"(input + output). Typical runs stop early at roughly half of that.")
    print(f"First prompts written to {out}/")


def main(argv=None):
    a = parse_args(argv)
    datasets = DEFAULT_DATASETS if a.datasets == "all" else [d.strip() for d in a.datasets.split(",") if d.strip()]
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    folds_sel = [int(s) for s in a.folds.split(",") if s.strip()]
    if a.dry_run:
        return dry_run(a, datasets, folds_sel, seeds)
    name = variant_name(a)
    vdir = Path(a.out) / name
    jobs = []
    for ds in datasets:
        folds = load_folds(ds, a.data_dir, a.n_folds)
        for f in folds:
            if folds_sel and f.fold not in folds_sel:
                continue
            for s in seeds:
                out_file = vdir / ds.replace(":", "_") / f"fold{f.fold}_seed{s}.json"
                if out_file.exists():
                    continue
                jobs.append((ds, f.fold, s, out_file))
    print(f"{name}: {len(jobs)} runs to do (finished runs are skipped)", flush=True)
    t0 = time.time()
    failures = 0
    if a.workers <= 1:
        for j in jobs:
            try:
                print(_job(a, *j), flush=True)
            except Exception:
                failures += 1
                traceback.print_exc()
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            futs = {ex.submit(_job, a, *j): j for j in jobs}
            for fu in as_completed(futs):
                try:
                    print(fu.result(), flush=True)
                except Exception:
                    failures += 1
                    print(f"FAILED {futs[fu][:3]}", flush=True)
                    traceback.print_exc()
    df = collect(vdir)
    if len(df):
        df.to_csv(vdir / "runs.csv", index=False)
        print(f"\n{name}: {len(df)} runs in {vdir / 'runs.csv'}; this command took {time.time() - t0:.0f}s; "
              f"failures: {failures}")
        print(df.groupby("dataset")[["test_ba", "test_acc", "n_rules"]].mean().round(3).to_string())
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
