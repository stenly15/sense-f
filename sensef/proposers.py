"""Rule proposers.

LLMProposer      the real thing: prompt -> LLM -> JSON -> validated rules.
RandomProposer   the no-LLM ablation: random rules from the same grammar and the
                 same candidate pool (listed features + composites the gradient
                 found). It is not a simulated LLM; it answers "is the LLM needed?".
"""
from __future__ import annotations

import json
import re

import numpy as np

from . import TERMS
from .model import Cond, Rule
from .prompts import REPAIR

TERM_ALIASES = {"LOW": "LOW", "MEDIUM": "MEDIUM", "MED": "MEDIUM", "HIGH": "HIGH"}


class ParseError(ValueError):
    pass


def _norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def extract_json(text: str):
    t = text.strip()
    t = re.sub(r"^```[a-zA-Z]*\s*", "", t)
    t = re.sub(r"\s*```\s*$", "", t)
    starts = [i for i in (t.find("{"), t.find("[")) if i >= 0]
    if not starts:
        raise ParseError("no JSON object found")
    s = min(starts)
    end = max(t.rfind("}"), t.rfind("]"))
    if end <= s:
        raise ParseError("no complete JSON object found")
    try:
        return json.loads(t[s:end + 1])
    except json.JSONDecodeError as e:
        raise ParseError(f"invalid JSON ({e.msg} at position {e.pos})") from None


def parse_rules(text, fs, class_show, mode, max_conds):
    """Parse and validate the LLM answer. Returns (rules, invalid_reasons)."""
    obj = extract_json(text)
    items = obj.get("rules") if isinstance(obj, dict) else obj
    if not isinstance(items, list):
        raise ParseError('expected {"rules": [...]}')
    cls_lut = {_norm(c): i for i, c in enumerate(class_show)}
    rules, invalid = [], []
    for k, it in enumerate(items, 1):
        try:
            if not isinstance(it, dict):
                raise ValueError("rule is not an object")
            conds_in = it.get("if") or it.get("conditions") or []
            target = it.get("then", it.get("class"))
            if not isinstance(conds_in, list) or not conds_in:
                raise ValueError("rule has no conditions")
            if len(conds_in) > max_conds:
                raise ValueError(f"rule has {len(conds_in)} conditions (max {max_conds})")
            if _norm(target) not in cls_lut:
                raise ValueError(f"unknown class '{target}'")
            conds, used = [], set()
            for c in conds_in:
                feat = fs.resolve(c.get("feature", ""))
                if feat in used:
                    raise ValueError(f"feature '{c.get('feature')}' used twice in one rule")
                used.add(feat)
                if mode == "fuzzy":
                    term = TERM_ALIASES.get(str(c.get("term", "")).strip().upper())
                    if term is None and c.get("term") is None and "op" in c:
                        raise ValueError("this rule uses a threshold; write a word (LOW, MEDIUM or HIGH) instead")
                    if term is None:
                        raise ValueError(f"term '{c.get('term')}' is not one of {', '.join(TERMS)}")
                    conds.append(Cond(feat, term=term))
                else:
                    if c.get("op") is None and "term" in c:
                        raise ValueError("this rule uses a word; write a threshold with op and value instead")
                    op = str(c.get("op", "")).strip()
                    op = {">=": ">", "<=": "<", ">": ">", "<": "<"}.get(op)
                    if op is None:
                        raise ValueError(f"op '{c.get('op')}' is not > or <")
                    try:
                        val = float(c.get("value"))
                    except (TypeError, ValueError):
                        raise ValueError(f"value '{c.get('value')}' is not a number") from None
                    conds.append(Cond(feat, op=op, thr=fs.to_scaled(feat, val)))
            rules.append(Rule(conds, cls_lut[_norm(target)], meta={"why": str(it.get("why", ""))[:300]}))
        except (ValueError, KeyError) as e:
            invalid.append(f"rule {k}: {e}")
    return rules, invalid


class LLMProposer:
    name = "llm"

    def __init__(self, client, mode, max_conds):
        self.client, self.mode, self.max_conds = client, mode, max_conds

    def propose(self, *, system, user, fs, class_show, tag, **_):
        msgs = [{"role": "user", "content": user}]
        text = self.client.complete(system, msgs, tag=tag)
        raw = [text]
        try:
            rules, invalid = parse_rules(text, fs, class_show, self.mode, self.max_conds)
            error = None if rules else ("; ".join(invalid) or "no rules")
        except ParseError as e:
            rules, invalid, error = [], [], str(e)
        self.last_error = error
        if error:  # one repair round
            msgs = msgs + [{"role": "assistant", "content": text},
                           {"role": "user", "content": REPAIR.format(error=error)}]
            text2 = self.client.complete(system, msgs, tag=tag + "|repair")
            raw.append(text2)
            try:
                rules2, invalid2 = parse_rules(text2, fs, class_show, self.mode, self.max_conds)
                rules, invalid = rules2, invalid + invalid2
            except ParseError as e:
                invalid = invalid + [f"unparseable after repair: {e}"]
        for r in rules:
            r.meta["proposer"] = "llm"
        return rules, invalid, raw


class RandomProposer:
    name = "random"

    def __init__(self, mode, max_conds, seed):
        self.mode, self.max_conds = mode, max_conds
        self.rng = np.random.default_rng(seed)

    def propose(self, *, fs, gradient, n_classes, k, split="fit", **_):
        pool = list(fs.base) + list(gradient.get("composites", []))
        err_classes = sorted({c["true"] for c in gradient.get("confusions", [])}) or list(range(n_classes))
        rules = []
        for _ in range(k):
            n_c = int(self.rng.integers(1, min(self.max_conds, len(pool)) + 1))
            feats = self.rng.choice(len(pool), size=n_c, replace=False)
            conds = []
            for fi in feats:
                f = pool[fi]
                if self.mode == "fuzzy":
                    conds.append(Cond(f, term=TERMS[int(self.rng.integers(0, 3))]))
                else:
                    u = fs.scaled(f, split)
                    conds.append(Cond(f, op=(">", "<")[int(self.rng.integers(0, 2))],
                                      thr=float(self.rng.choice(u))))
            rules.append(Rule(conds, int(self.rng.choice(err_classes)), meta={"proposer": "random"}))
        return rules, [], []
