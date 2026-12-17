"""Tests: parsing, fuzzy partitions, inference, fitting, the loop, and the LLM code path.

Run: python -m pytest -q tests
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from sensef import fuzzy                                             # noqa: E402
from sensef.data import load_brief, load_folds, read_keel_dat        # noqa: E402
from sensef.features import FeatureSpace                             # noqa: E402
from sensef.fit import fit_rulebase                                   # noqa: E402
from sensef.loop import Config, run_sense                             # noqa: E402
from sensef.model import Cond, Rule, RuleBase, certainty_factors, evaluate   # noqa: E402
from sensef.proposers import ParseError, RandomProposer, parse_rules  # noqa: E402

import sensef.envfile as _envfile                                   # noqa: E402

_REAL_LOAD_ENV = _envfile.load_env


@pytest.fixture(autouse=True)
def _ignore_real_env_file(monkeypatch):
    """Tests must not read your real .env (it holds your key); they set what they need themselves."""
    monkeypatch.setattr(_envfile, "load_env", lambda paths=None: {})


KEEL_SAMPLE = """@relation toy
@attribute Plas real [44.0, 199.0]
@attribute Mass real [18.2, 67.1]
@attribute Class {tested_negative, tested_positive}
@inputs Plas, Mass
@outputs Class
@data
150.0, 33.6, tested_positive
85.0, 26.6, tested_negative
183.0, ?, tested_positive
89.0, 28.1, tested_negative
"""


def test_keel_parser_and_partitions(tmp_path):
    d = tmp_path / "toy"
    d.mkdir()
    for k in (1, 2):
        (d / f"toy-2-{k}tra.dat").write_text(KEEL_SAMPLE)
        (d / f"toy-2-{k}tst.dat").write_text(KEEL_SAMPLE)
    inputs, out, classes, X, y = read_keel_dat(d / "toy-2-1tra.dat")
    assert inputs == ["Plas", "Mass"] and out == "Class"
    assert classes == ["tested_negative", "tested_positive"]
    assert np.isnan(X[2, 1]) and list(y[:2]) == ["tested_positive", "tested_negative"]
    folds = load_folds("toy", tmp_path, n_folds=2)
    assert [f.fold for f in folds] == [1, 2]
    assert not np.isnan(folds[0].X_train).any()          # imputed
    assert "imputed" in " ".join(folds[0].notes)


def test_partition_is_ruspini_and_ordered():
    rng = np.random.default_rng(0)
    for _ in range(200):
        p = fuzzy.decode(rng.random(3))
        l, m, h = p
        assert 0 <= l < m < h <= 1 and m - l >= fuzzy.MIN_GAP - 1e-12 and h - m >= fuzzy.MIN_GAP - 1e-12
        M = fuzzy.memberships(np.linspace(0, 1, 101), p)
        assert np.allclose(M.sum(axis=0), 1.0)
        assert (M >= 0).all() and (M <= 1).all()


def _space():
    f = load_folds("synthetic:fault")[0]
    fs = FeatureSpace(f.feature_names, f.X_train)
    fs.add_split("train", f.X_train)
    fs.add_split("test", f.X_test)
    return f, fs


def test_parse_rules_valid_invalid_and_composites():
    f, fs = _space()
    text = ('```json\n{"rules": [{"if": [{"feature": "Temperature", "term": "high"}, '
            '{"feature": "pressure/load", "term": "LOW"}], "then": "fault", "why": "x"},'
            '{"if": [{"feature": "speed", "term": "HIGH"}], "then": "fault"},'
            '{"if": [{"feature": "load", "term": "VERY_HIGH"}], "then": "fault"},'
            '{"if": [{"feature": "load", "term": "LOW"}], "then": "broken"}]}\n```')
    rules, invalid = parse_rules(text, fs, ["normal", "fault"], "fuzzy", 2)
    assert len(rules) == 1 and len(invalid) == 3
    assert rules[0].conds[0].feature == "temperature" and rules[0].conds[0].term == "HIGH"
    assert rules[0].conds[1].feature == "pressure/load"
    with pytest.raises(ParseError):
        parse_rules("no json here", fs, ["normal", "fault"], "fuzzy", 2)
    crisp, inv = parse_rules('{"rules":[{"if":[{"feature":"temperature","op":">=","value":85}],"then":"fault"}]}',
                             fs, ["normal", "fault"], "crisp", 2)
    assert not inv and crisp[0].conds[0].op == ">"
    assert abs(fs.to_original("temperature", crisp[0].conds[0].thr) - 85) < 1e-6


def test_anonymized_names_map_back():
    f = load_folds("synthetic:fault")[0]
    fs = FeatureSpace(f.feature_names, f.X_train, anonymize=True)
    assert fs.show("temperature") == "x1"
    assert fs.resolve("x1") == "temperature"
    assert fs.resolve("x3/x4") == "pressure/load"
    with pytest.raises(ValueError):
        fs.resolve("temperature")          # real names are not visible to the LLM


def test_certainty_factor_and_else_rule():
    y = np.array([0, 0, 1, 1])
    F = np.array([[0.0, 0.0, 1.0, 0.5]])
    cf, sup = certainty_factors(F, np.array([1]), y, 2, balanced=False)
    assert cf[0] == pytest.approx(1.0) and sup[0] == pytest.approx(1.5)
    F2 = np.array([[1.0, 1.0, 1.0, 0.0]])
    cf2, _ = certainty_factors(F2, np.array([1]), y, 2, balanced=False)
    assert cf2[0] == pytest.approx(-1 / 3)


def test_certainty_factor_mean_vs_sum():
    # two classes: both definitions agree
    y2 = np.array([0, 0, 0, 1, 1])
    F2 = np.array([[1.0, 0.3, 0.0, 1.0, 0.6]])
    for bal in (False, True):
        a, _ = certainty_factors(F2, np.array([1]), y2, 2, balanced=bal, rest="mean")
        b, _ = certainty_factors(F2, np.array([1]), y2, 2, balanced=bal, rest="sum")
        assert a[0] == pytest.approx(b[0])
    # three classes: the rule fires on 6 points of its class and 2 of each other class
    y3 = np.array([0] * 6 + [1] * 2 + [2] * 2)
    F3 = np.ones((1, 10))
    s, _ = certainty_factors(F3, np.array([0]), y3, 3, balanced=False, rest="sum")
    m, _ = certainty_factors(F3, np.array([0]), y3, 3, balanced=False, rest="mean")
    assert s[0] == pytest.approx((6 - 4) / 10)
    assert m[0] == pytest.approx((6 - 4 / 2) / 10)
    # a rule that touches one point of a tiny class: with class weights, "sum" rejects it, "mean" keeps it
    y8 = np.array([0] * 40 + [1] * 30 + [2] * 20 + [3] * 2)
    F8 = np.zeros((1, len(y8)))
    F8[0, 40:55] = 1.0            # half of class 1
    F8[0, 0:4] = 1.0              # a few points of the large class 0
    F8[0, 90] = 1.0               # one point of the tiny class 3
    s8, _ = certainty_factors(F8, np.array([1]), y8, 4, balanced=True, rest="sum")
    m8, _ = certainty_factors(F8, np.array([1]), y8, 4, balanced=True, rest="mean")
    assert s8[0] <= 0 < m8[0]


def test_true_rules_are_recovered_by_fitting():
    f, fs = _space()
    rb = RuleBase("fuzzy", 2, 0)
    rb.rules = [Rule([Cond("temperature", term="HIGH"), Cond("vibration", term="HIGH")], 1),
                Rule([Cond("pressure", term="LOW"), Cond("load", term="HIGH")], 1)]
    rbf, info = fit_rulebase(rb, fs, "train", f.y_train, seed=1)
    te = evaluate(rbf, fs, "test", f.y_test)
    assert te["ba"] > 0.85
    l, m, h = rbf.partition("temperature")
    lo_start = fs.to_original("temperature", m)          # HIGH starts here (true: 80)
    assert 65 < lo_start < 95
    crisp = RuleBase("crisp", 2, 0)
    crisp.rules = [Rule([Cond("temperature", op=">", thr=0.5), Cond("vibration", op=">", thr=0.5)], 1)]
    cf_, _ = fit_rulebase(crisp, fs, "train", f.y_train, seed=1)
    assert 70 < fs.to_original("temperature", cf_.rules[0].conds[0].thr) < 100


@pytest.mark.parametrize("mode", ["fuzzy", "crisp"])
def test_loop_random_proposer(mode):
    f = load_folds("synthetic:fault")[0]
    brief = load_brief("synthetic:fault", f.feature_names, f.class_names)
    cfg = Config(mode=mode, proposer="random", rounds=3, k=2, max_evals=300)
    res = run_sense(f, brief, cfg, seed=0, proposer=RandomProposer(mode, 2, seed=0), log=lambda *a: None)
    assert set(res["test"]) == {"accuracy", "balanced_accuracy", "macro_f1"}
    assert len(res["trajectory"]) >= 2 and res["rules_text"][-1].startswith("ELSE")
    json.dumps(res, default=float)


@pytest.mark.parametrize("backend", ["openai", "anthropic"])
def test_llm_path_with_fake_server(tmp_path, backend):
    import fake_llm_server as fake
    from sensef.llm import LLMClient
    from sensef.proposers import LLMProposer
    srv, url = fake.start()
    try:
        fake._State.hits = 0
        base = url + ("/v1" if backend == "openai" else "")
        client = LLMClient(backend=backend, model="fake-model", base_url=base, api_key="test",
                           cache_dir=str(tmp_path / "cache"), log_path=str(tmp_path / "log.jsonl"), retries=2)
        f = load_folds("synthetic:fault")[0]
        brief = load_brief("synthetic:fault", f.feature_names, f.class_names)
        cfg = Config(mode="fuzzy", rounds=3, k=2, max_evals=300)
        res = run_sense(f, brief, cfg, seed=0, proposer=LLMProposer(client, "fuzzy", 2), log=lambda *a: None)
        assert client.usage["calls"] >= 3                   # includes one repair call
        accepted = [c for r in res["rounds"] for c in r["candidates"] if "accepted" in c.get("outcome", "")]
        assert accepted, "the true rule should be accepted"
        assert any("VERY_HIGH" in s for r in res["rounds"] for s in r["invalid"])
        assert any(r.get("repairs") for r in res["rounds"])          # the non-JSON answer needed a repair call
        assert client.settings()["temperature_used"] in (0.7, "provider default (parameter rejected)")
        logged = [json.loads(x) for x in open(tmp_path / "log.jsonl")]
        assert logged and "Rule language" in logged[0]["system"]
        # rerun: every answer comes from the cache, the server is not called again
        hits = fake._State.hits
        client2 = LLMClient(backend=backend, model="fake-model", base_url=base, api_key="test",
                            cache_dir=str(tmp_path / "cache"), retries=2)
        res2 = run_sense(f, brief, cfg, seed=0, proposer=LLMProposer(client2, "fuzzy", 2), log=lambda *a: None)
        assert fake._State.hits == hits and client2.usage["calls"] == 0
        assert res2["rules_text"] == res["rules_text"]
    finally:
        srv.shutdown()


@pytest.mark.parametrize("backend", ["openai", "anthropic"])
def test_bad_key_fails_fast_with_help(tmp_path, backend):
    import time
    import fake_llm_server as fake
    from sensef.llm import LLMClient
    srv, url = fake.start()
    try:
        base = url + ("/v1" if backend == "openai" else "")
        c = LLMClient(backend=backend, model="m", base_url=base, api_key=' "bad-key" ', cache_dir=None)
        assert c.api_key == "bad-key"                      # quotes and spaces removed
        t0 = time.time()
        with pytest.raises(RuntimeError) as err:
            c.complete("s", [{"role": "user", "content": "hi"}])
        assert time.time() - t0 < 5                        # no retries with back-off
        assert "rejected the API key" in str(err.value) and "check_llm.py" in str(err.value)
    finally:
        srv.shutdown()


def test_missing_key_is_reported(monkeypatch):
    from sensef.llm import LLMClient
    for v in ("SENSEF_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "SENSEF_BASE_URL", "OPENAI_BASE_URL"):
        monkeypatch.delenv(v, raising=False)
    with pytest.raises(ValueError, match="No API key"):
        LLMClient(backend="anthropic", model="m")


def test_env_file_is_read(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text('\ufeff# comment\nSENSEF_MODEL="m-from-file"\nexport SENSEF_BACKEND=anthropic\n'
                 '$env:SENSEF_API_KEY="sk-ant-api03-xyz"\n', encoding="utf-8")
    for v in ("SENSEF_MODEL", "SENSEF_BACKEND", "SENSEF_API_KEY"):
        monkeypatch.setenv(v, "from-terminal")
    _REAL_LOAD_ENV([f])
    import os
    assert os.environ["SENSEF_MODEL"] == "m-from-file"
    assert os.environ["SENSEF_BACKEND"] == "anthropic"
    assert os.environ["SENSEF_API_KEY"] == "sk-ant-api03-xyz"


def test_loop_stops_when_validation_is_perfect():
    from sensef.data import Fold
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 10, size=(200, 2))
    y = (X[:, 0] > 7).astype(int)                 # "large" is the minority, so not the ELSE class
    fold = Fold("toy", 1, ["size", "noise"], ["small", "large"], X[:150], y[:150], X[150:], y[150:])

    class OneGoodRule:
        name = "stub"
        calls = 0

        def propose(self, *, fs, **_):
            OneGoodRule.calls += 1
            return [Rule([Cond("size", op=">", thr=fs.to_scaled("size", 7.0))], 1)], [], []

    res = run_sense(fold, {"features": {}, "classes": {}}, Config(mode="crisp", rounds=10, max_evals=200), 0,
                    OneGoodRule(), log=lambda *a: None)
    assert res["val_ba_final_loop"] == 1.0
    assert "1.0" in res["stop_reason"] and OneGoodRule.calls == 1



@pytest.mark.parametrize("backend", ["openai", "anthropic"])
def test_cut_off_answers_are_counted(tmp_path, backend):
    import fake_llm_server as fake
    from sensef.llm import LLMClient
    srv, url = fake.start()
    try:
        base = url + ("/v1" if backend == "openai" else "")
        c = LLMClient(backend=backend, model="m", base_url=base, api_key="k", max_tokens=10,
                      cache_dir=str(tmp_path / "c"))
        c.complete("s", [{"role": "user", "content": "hi"}])
        assert c.usage["truncated"] == 1
        c2 = LLMClient(backend=backend, model="m", base_url=base, api_key="k", max_tokens=10,
                       cache_dir=str(tmp_path / "c"))
        c2.complete("s", [{"role": "user", "content": "hi"}])          # from the cache: still counted
        assert c2.usage["truncated"] == 1 and c2.usage["calls"] == 0
    finally:
        srv.shutdown()
