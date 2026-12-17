"""Collect per-run JSON files into one table (runs.csv per variant folder)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def _row(d: dict) -> dict:
    cfg = d.get("config", {})
    sem = d.get("semantic", {}) or {}
    use = d.get("llm_usage") or {}
    rounds = d.get("rounds", [])
    return {
        "variant": d.get("variant") or d.get("method"),
        "dataset": d["dataset"], "fold": d["fold"], "seed": d["seed"],
        "mode": cfg.get("mode"), "proposer": d.get("proposer"),
        "anonymize": cfg.get("anonymize"), "tune": cfg.get("tune"), "lam": cfg.get("lam"),
        "test_acc": d["test"]["accuracy"], "test_ba": d["test"]["balanced_accuracy"],
        "test_f1": d["test"]["macro_f1"],
        "train_ba": (d.get("train") or {}).get("balanced_accuracy"),
        "n_rules": d.get("n_rules"), "n_conditions": d.get("n_conditions"),
        "avg_conditions": d.get("avg_conditions"),
        "else_rate": d.get("else_rate_test"),
        "dir_agreement": sem.get("direction_agreement"),
        "partition_shift": sem.get("partition_shift_mean"),
        "squeezed_terms": sem.get("squeezed_terms"),
        "llm_calls": use.get("calls"), "llm_cached": use.get("cached"),
        "prompt_tokens": use.get("prompt_tokens"), "completion_tokens": use.get("completion_tokens"),
        "n_proposed": sum(r.get("n_proposed", 0) for r in rounds) if rounds else None,
        "n_invalid": sum(len(r.get("invalid", [])) for r in rounds) if rounds else None,
        "n_accepted": sum(r.get("accepted", 0) for r in rounds) if rounds else None,
        "n_repairs": sum(r.get("repairs", 0) for r in rounds) if rounds else None,
        "llm_truncated": use.get("truncated"),
        "rounds_run": len(rounds) if rounds else None,
        "runtime_s": d.get("runtime_s"),
    }


def collect(folder) -> pd.DataFrame:
    folder = Path(folder)
    rows = []
    for p in sorted(folder.rglob("fold*_seed*.json")):
        try:
            rows.append(_row(json.loads(p.read_text(encoding="utf-8"))))
        except (json.JSONDecodeError, KeyError) as e:
            print(f"skipping {p}: {e}")
    df = pd.DataFrame(rows)
    if len(df):
        df.sort_values(["variant", "dataset", "fold", "seed"], inplace=True)
    return df
