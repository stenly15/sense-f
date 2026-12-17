"""Data loading: KEEL .dat partitions, CSV files, bundled demo data.

Dataset specs accepted by ``load_folds``:
    pima                  KEEL partitions in <data_dir>/pima/ (pima-5-1tra.dat ...)
                          or a single KEEL file <data_dir>/pima.dat / <data_dir>/pima/pima.dat
    csv:path.csv:target   any CSV; stratified 5-fold CV is generated (fixed seed 0)
    sk:iris, sk:wine      scikit-learn bundled data (offline, for testing)
    synthetic:fault       synthetic data with known fuzzy rules (see synthetic.py)
"""
from __future__ import annotations

import json
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BRIEF_DIR = ROOT / "briefs"


@dataclass
class Dataset:
    name: str
    feature_names: list
    class_names: list
    X: np.ndarray
    y: np.ndarray


@dataclass
class Fold:
    dataset: str
    fold: int
    feature_names: list
    class_names: list
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    source: str = ""
    notes: list = field(default_factory=list)


# --------------------------------------------------------------------------- KEEL
def _split_names(s: str) -> list:
    return [t.strip().strip("'\"") for t in s.split(",") if t.strip()]


def read_keel_dat(path) -> tuple:
    """Parse a KEEL .dat file.

    Returns (input_names, output_name, class_values, X (float, NaN for '?'), y_str).
    Nominal input attributes are ordinal-encoded in declaration order (with a warning).
    """
    path = Path(path)
    attrs = []          # (name, type, nominal_values or None)
    inputs = outputs = None
    rows = []
    in_data = False
    with open(path, encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("%"):
                continue
            if in_data:
                rows.append([t.strip() for t in line.split(",")])
                continue
            low = line.lower()
            if low.startswith("@relation"):
                continue
            if low.startswith("@attribute"):
                body = line[len("@attribute"):].strip()
                # name = up to first whitespace, '{' or '['
                m = re.match(r"('([^']+)'|\"([^\"]+)\"|([^\s{\[]+))\s*(.*)$", body)
                if not m:
                    raise ValueError(f"cannot parse attribute line: {line}")
                name = m.group(2) or m.group(3) or m.group(4)
                rest = m.group(5).strip()
                if rest.startswith("{"):
                    vals = _split_names(rest[1:rest.rindex("}")])
                    attrs.append((name, "nominal", vals))
                else:
                    attrs.append((name, "numeric", None))
                continue
            if low.startswith("@inputs"):
                inputs = _split_names(line[len("@inputs"):])
                continue
            if low.startswith("@outputs") or low.startswith("@output"):
                key = "@outputs" if low.startswith("@outputs") else "@output"
                outputs = _split_names(line[len(key):])
                continue
            if low.startswith("@data"):
                in_data = True
    names = [a[0] for a in attrs]
    if outputs is None:
        outputs = [names[-1]]
    if inputs is None:
        inputs = [n for n in names if n not in outputs]
    out_name = outputs[0]
    amap = {a[0]: a for a in attrs}
    if amap[out_name][1] != "nominal":
        raise ValueError(f"{path}: output attribute {out_name} is not nominal (classification expected)")
    class_values = amap[out_name][2]
    idx = {n: i for i, n in enumerate(names)}
    X = np.full((len(rows), len(inputs)), np.nan)
    y = []
    nominal_warned = set()
    for r_i, row in enumerate(rows):
        if len(row) != len(names):
            raise ValueError(f"{path}: row {r_i} has {len(row)} fields, expected {len(names)}")
        for c_i, n in enumerate(inputs):
            v = row[idx[n]]
            if v in ("?", "<null>", ""):
                continue
            if amap[n][1] == "nominal":
                if n not in nominal_warned:
                    warnings.warn(f"{path.name}: nominal input '{n}' is ordinal-encoded")
                    nominal_warned.add(n)
                X[r_i, c_i] = amap[n][2].index(v) if v in amap[n][2] else np.nan
            else:
                X[r_i, c_i] = float(v)
        y.append(row[idx[out_name]].strip())
    return inputs, out_name, class_values, X, np.array(y, dtype=object)


def _encode(y_str, class_values):
    class_values = list(class_values)
    extra = sorted(set(y_str) - set(class_values))
    if extra:
        class_values = class_values + extra
    # drop declared classes that never occur in the data (keeps label space tight)
    present = [c for c in class_values if c in set(y_str)]
    lut = {c: i for i, c in enumerate(present)}
    return np.array([lut[v] for v in y_str], dtype=int), present


def _impute(X_train, X_test, notes):
    if np.isnan(X_train).any() or np.isnan(X_test).any():
        med = np.nanmedian(X_train, axis=0)
        med = np.where(np.isnan(med), 0.0, med)
        n_miss = int(np.isnan(X_train).sum() + np.isnan(X_test).sum())
        X_train = np.where(np.isnan(X_train), med, X_train)
        X_test = np.where(np.isnan(X_test), med, X_test)
        notes.append(f"imputed {n_miss} missing values with training medians")
    return X_train, X_test


def _keel_partition_files(folder: Path, name: str):
    pat = re.compile(rf"^{re.escape(name)}-(\d+)-(\d+)(tra|tst)\.dat$", re.IGNORECASE)
    found = {}
    if not folder.is_dir():
        return {}
    for p in folder.iterdir():
        m = pat.match(p.name)
        if m:
            k, f, kind = int(m.group(1)), int(m.group(2)), m.group(3).lower()
            found.setdefault(k, {}).setdefault(f, {})[kind] = p
    return found


def _cv_folds(ds: Dataset, n_folds: int, source: str) -> list:
    from sklearn.model_selection import StratifiedKFold
    counts = np.bincount(ds.y)
    if counts.min() >= n_folds:
        splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=0)
        splits = splitter.split(ds.X, ds.y)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=0)
            splits = list(splitter.split(ds.X, ds.y))
    folds = []
    for f, (tr, te) in enumerate(splits, start=1):
        notes = [f"generated stratified {n_folds}-fold CV (seed 0)"]
        Xtr, Xte = _impute(ds.X[tr].astype(float), ds.X[te].astype(float), notes)
        folds.append(Fold(ds.name, f, list(ds.feature_names), list(ds.class_names), Xtr, ds.y[tr], Xte, ds.y[te],
                          source=source, notes=notes))
    return folds


def load_dataset(spec: str, data_dir="data/keel") -> Dataset:
    """Load a whole dataset (used for CSV / sklearn / synthetic / single KEEL file)."""
    if spec.startswith("sk:"):
        from sklearn import datasets as skd
        name = spec[3:]
        loader = {"iris": skd.load_iris, "wine": skd.load_wine, "breast_cancer": skd.load_breast_cancer}[name]
        b = loader()
        return Dataset(spec, list(b.feature_names), [str(c) for c in b.target_names], b.data.astype(float),
                       b.target.astype(int))
    if spec.startswith("synthetic:"):
        from .synthetic import make_dataset
        return make_dataset(spec.split(":", 1)[1])
    if spec.startswith("csv:"):
        _, path, target = spec.split(":", 2)
        import pandas as pd
        df = pd.read_csv(path)
        y_str = df[target].astype(str).to_numpy(dtype=object)
        Xdf = df.drop(columns=[target])
        for c in Xdf.columns:
            if Xdf[c].dtype == object:
                warnings.warn(f"{path}: column {c} is non-numeric and is ordinal-encoded")
                Xdf[c] = Xdf[c].astype("category").cat.codes.replace(-1, np.nan)
        y, classes = _encode(y_str, sorted(set(y_str)))
        return Dataset(Path(path).stem, list(map(str, Xdf.columns)), classes, Xdf.to_numpy(dtype=float), y)
    # single KEEL file
    data_dir = Path(data_dir)
    for cand in (data_dir / f"{spec}.dat", data_dir / spec / f"{spec}.dat"):
        if cand.exists():
            inputs, _, cv, X, y_str = read_keel_dat(cand)
            y, classes = _encode(y_str, cv)
            return Dataset(spec, inputs, classes, X, y)
    raise FileNotFoundError(f"dataset '{spec}' not found under {data_dir}")


def load_folds(spec: str, data_dir="data/keel", n_folds: int = 5) -> list:
    """Return the outer CV folds for a dataset spec (KEEL partitions preferred)."""
    data_dir = Path(data_dir)
    if not any(spec.startswith(p) for p in ("sk:", "csv:", "synthetic:")):
        for folder in (data_dir / spec, data_dir / f"{spec}-{n_folds}-fold", data_dir):
            parts = _keel_partition_files(folder, spec)
            if n_folds in parts:
                folds = []
                for f in sorted(parts[n_folds]):
                    pair = parts[n_folds][f]
                    if "tra" not in pair or "tst" not in pair:
                        raise FileNotFoundError(f"{spec} fold {f}: missing tra or tst file in {folder}")
                    inputs, _, cv, Xtr, ytr_s = read_keel_dat(pair["tra"])
                    inputs2, _, cv2, Xte, yte_s = read_keel_dat(pair["tst"])
                    assert inputs == inputs2, "train/test attribute mismatch"
                    # one label space across train and test
                    all_cv = list(cv) + [c for c in cv2 if c not in cv]
                    yall, classes = _encode(np.concatenate([ytr_s, yte_s]), all_cv)
                    ytr, yte = yall[:len(ytr_s)], yall[len(ytr_s):]
                    notes = [f"KEEL {n_folds}-fold partition"]
                    Xtr, Xte = _impute(Xtr, Xte, notes)
                    folds.append(Fold(spec, f, inputs, classes, Xtr, ytr, Xte, yte,
                                      source=str(folder), notes=notes))
                return folds
    ds = load_dataset(spec, data_dir)
    return _cv_folds(ds, n_folds, source=spec)


# --------------------------------------------------------------------------- briefs
def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def load_brief(spec: str, feature_names: list, class_names: list) -> dict:
    """Load briefs/<name>.json and match it to the actual attribute names.

    Returns {"task": str, "features": {name: desc}, "classes": {name: desc},
             "true_rules": [...], "unmatched": [...]}.
    """
    name = spec.split(":", 1)[-1] if ":" in spec and not spec.startswith("csv:") else spec
    if spec.startswith("csv:"):
        name = Path(spec.split(":")[1]).stem
    path = BRIEF_DIR / f"{name}.json"
    out = {"task": "", "features": {}, "classes": {}, "true_rules": [], "unmatched": [], "path": None}
    if not path.exists():
        out["unmatched"] = list(feature_names)
        return out
    b = json.loads(path.read_text(encoding="utf-8"))
    out["path"] = str(path)
    out["task"] = b.get("task", "")
    out["true_rules"] = b.get("true_rules", [])
    lut = {}
    for key, val in b.get("features", {}).items():
        desc = val["desc"] if isinstance(val, dict) else val
        lut[_norm(key)] = desc
        if isinstance(val, dict):
            for a in val.get("aliases", []):
                lut[_norm(a)] = desc
    for f in feature_names:
        d = lut.get(_norm(f))
        if d is None:
            out["unmatched"].append(f)
        else:
            out["features"][f] = d
    clut = {_norm(k): v for k, v in b.get("classes", {}).items()}
    for c in class_names:
        if _norm(c) in clut:
            out["classes"][c] = clut[_norm(c)]
    return out
