#!/usr/bin/env python3
"""FURIA baseline through WEKA on the same folds (needs Java + WEKA + the FURIA package).

NOT TESTED in the development sandbox (WEKA could not be downloaded there).
Check the first fold by hand before trusting the numbers.

Setup on your machine:
  1. Install WEKA 3.8 (weka.jar).
  2. In WEKA's package manager install "fuzzyUnorderedRuleInduction" (FURIA).
     The jar ends up in ~/wekafiles/packages/fuzzyUnorderedRuleInduction/.
  3. python scripts/run_furia.py --weka-jar /path/weka.jar \
        --furia-jar ~/wekafiles/packages/fuzzyUnorderedRuleInduction/fuzzyUnorderedRuleInduction.jar \
        --datasets all

Writes ARFF files to results/furia/arff/ and results to results/furia/<dataset>/fold<k>_seed0.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sensef.data import load_folds                 # noqa: E402
from sensef.metrics import classification_metrics  # noqa: E402
from sensef.results import collect                 # noqa: E402

DEFAULT_DATASETS = ["iris", "wine", "pima", "wisconsin", "heart", "bupa", "haberman", "newthyroid", "glass", "ecoli"]


def write_arff(path, name, feature_names, class_names, X, y):
    def q(s):
        return "'" + str(s).replace("'", "_") + "'"
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"@relation {q(name)}\n\n")
        for i, _ in enumerate(feature_names):
            fh.write(f"@attribute f{i} numeric\n")
        fh.write("@attribute class {" + ",".join(q(c) for c in class_names) + "}\n\n@data\n")
        for row, label in zip(X, y):
            fh.write(",".join(f"{v:.10g}" for v in row) + "," + q(class_names[label]) + "\n")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--weka-jar", required=True)
    p.add_argument("--furia-jar", required=True)
    p.add_argument("--java", default="java")
    p.add_argument("--datasets", default="all")
    p.add_argument("--data-dir", default="data/keel")
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--out", default="results")
    a = p.parse_args(argv)
    datasets = DEFAULT_DATASETS if a.datasets == "all" else [d.strip() for d in a.datasets.split(",")]
    vdir = Path(a.out) / "furia"
    arff_dir = vdir / "arff"
    arff_dir.mkdir(parents=True, exist_ok=True)
    cp = os.pathsep.join([a.weka_jar, a.furia_jar])
    for ds in datasets:
        for f in load_folds(ds, a.data_dir, a.n_folds):
            out = vdir / ds.replace(":", "_") / f"fold{f.fold}_seed0.json"
            if out.exists():
                continue
            stem = f"{ds.replace(':', '_')}-{f.fold}"
            tr, te, pr = arff_dir / f"{stem}tra.arff", arff_dir / f"{stem}tst.arff", arff_dir / f"{stem}pred.csv"
            write_arff(tr, ds, f.feature_names, f.class_names, f.X_train, f.y_train)
            write_arff(te, ds, f.feature_names, f.class_names, f.X_test, f.y_test)
            cmd = [a.java, "-cp", cp, "weka.classifiers.rules.FURIA", "-t", str(tr), "-T", str(te),
                   "-classifications", f"weka.classifiers.evaluation.output.prediction.CSV -file {pr}"]
            run = subprocess.run(cmd, capture_output=True, text=True)
            if run.returncode != 0:
                raise SystemExit(f"WEKA failed on {stem}:\n{run.stderr[-2000:]}")
            # predictions: inst#,actual,predicted,error,prediction  with labels like "2:'name'"
            names = [c.replace("'", "_") for c in f.class_names]
            pred = []
            with open(pr, encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    lab = row["predicted"].split(":", 1)[1].strip("'")
                    pred.append(names.index(lab))
            pred = np.array(pred)
            model = run.stdout
            m = re.search(r"Number of Rules\s*:\s*(\d+)", model)
            rule_lines = [ln for ln in model.splitlines() if "=>" in ln]
            n_rules = int(m.group(1)) if m else len(rule_lines)
            n_conds = sum(ln.count(" in [") for ln in rule_lines) or None
            res = {"dataset": ds, "fold": f.fold, "seed": 0, "method": "furia",
                   "test": classification_metrics(f.y_test, pred), "n_rules": n_rules,
                   "n_conditions": n_conds, "avg_conditions": (n_conds / n_rules) if n_conds and n_rules else None,
                   "model_text": model[-20000:]}
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
            print(f"{stem}: BA {res['test']['balanced_accuracy']:.3f}, rules {n_rules}")
    df = collect(vdir)
    df.to_csv(vdir / "runs.csv", index=False)
    print(df.groupby("dataset")[["test_ba", "n_rules"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
