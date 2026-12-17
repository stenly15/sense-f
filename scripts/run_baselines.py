#!/usr/bin/env python3
"""Run the baselines on the same outer folds as SENSE-F.

  python scripts/run_baselines.py --datasets all --methods chi,ripper,cart4,rf,majority --seeds 0,1,2

Results: results/<method>/<dataset>/fold<k>_seed<s>.json and results/<method>/runs.csv.
FURIA runs in WEKA: see scripts/run_furia.py.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sensef.baselines import METHODS, run_baseline    # noqa: E402
from sensef.data import load_folds                     # noqa: E402
from sensef.results import collect                     # noqa: E402

DEFAULT_DATASETS = ["iris", "wine", "pima", "wisconsin", "heart", "bupa", "haberman", "newthyroid", "glass", "ecoli"]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", default="all")
    p.add_argument("--data-dir", default="data/keel")
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--methods", default="chi,ripper,cart4,rf,majority")
    p.add_argument("--seeds", default="0")
    p.add_argument("--out", default="results")
    a = p.parse_args(argv)
    datasets = DEFAULT_DATASETS if a.datasets == "all" else [d.strip() for d in a.datasets.split(",")]
    methods = [m.strip() for m in a.methods.split(",")]
    for m in methods:
        if m not in METHODS:
            raise SystemExit(f"unknown method {m}; choose from {sorted(METHODS)}")
    seeds = [int(s) for s in a.seeds.split(",")]
    for m in methods:
        t0 = time.time()
        vdir = Path(a.out) / m
        for ds in datasets:
            for f in load_folds(ds, a.data_dir, a.n_folds):
                for s in seeds:
                    if m in ("chi", "majority") and s != seeds[0]:
                        continue     # deterministic: one seed is enough
                    out = vdir / ds.replace(":", "_") / f"fold{f.fold}_seed{s}.json"
                    if out.exists():
                        continue
                    res = run_baseline(m, f, seed=s)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
        df = collect(vdir)
        df.to_csv(vdir / "runs.csv", index=False)
        print(f"{m}: {len(df)} runs, {time.time() - t0:.0f}s")
        print(df.groupby("dataset")[["test_ba", "test_acc", "n_rules"]].mean().round(3).to_string(), "\n")


if __name__ == "__main__":
    main()
