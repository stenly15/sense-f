"""Prompts for the LLM proposer (fuzzy and crisp share everything but the rule language)."""
from __future__ import annotations

import numpy as np

from . import fuzzy
from .features import fmt_num

SYSTEM_FUZZY = """You help build an interpretable fuzzy rule-based classifier.
You propose rules in words. Code then fits what the words mean on the data and keeps a rule only if it improves balanced accuracy on held-out data.

Rule language:
  IF <feature> is <TERM> [AND <feature> is <TERM>] THEN <class>
- TERM is one of LOW, MEDIUM, HIGH. The data decides exactly where LOW, MEDIUM and HIGH lie for each feature; their current meanings are listed with the features.
- At most {max_conds} conditions per rule, each on a different feature.
- <feature> is a listed feature, or a composite of two listed features written A-B or A/B.
- <class> is one of the listed classes.

Answer with JSON only, no other text:
{{"rules": [{{"if": [{{"feature": "<feature>", "term": "<TERM>"}}], "then": "<class>", "why": "<one short sentence>"}}]}}"""

SYSTEM_CRISP = """You help build an interpretable rule-based classifier.
You propose rules with thresholds. Your numbers are starting guesses: code tunes them on the data and keeps a rule only if it improves balanced accuracy on held-out data.

Rule language:
  IF <feature> <op> <number> [AND <feature> <op> <number>] THEN <class>
- <op> is > or <. <number> is in the feature's original units.
- At most {max_conds} conditions per rule, each on a different feature.
- <feature> is a listed feature, or a composite of two listed features written A-B or A/B.
- <class> is one of the listed classes.

Answer with JSON only, no other text:
{{"rules": [{{"if": [{{"feature": "<feature>", "op": ">", "value": <number>}}], "then": "<class>", "why": "<one short sentence>"}}]}}"""


def system_prompt(mode, max_conds):
    return (SYSTEM_FUZZY if mode == "fuzzy" else SYSTEM_CRISP).format(max_conds=max_conds)


def features_block(fs, rb, brief, anonymize, split="fit"):
    L = []
    for f in fs.base:
        raw = fs.raw(f, split)
        lo, hi = fs.range(f)
        desc = "" if anonymize else brief.get("features", {}).get(f, "")
        head = f"- {fs.show(f)}" + (f": {desc}" if desc else "")
        stats = f"range {fmt_num(lo)} to {fmt_num(hi)}, median {fmt_num(np.median(raw))}"
        if rb.mode == "fuzzy":
            d = fuzzy.describe(rb.partition(f), lambda u, f=f: fs.to_original(f, u), fmt_num)
            stats += f"; LOW {d['LOW']}; MEDIUM {d['MEDIUM']}; HIGH {d['HIGH']}"
        L.append(f"{head} ({stats})")
    return "\n".join(L)


def classes_block(class_names, class_show, brief, anonymize, counts):
    L = []
    for i, c in enumerate(class_names):
        desc = "" if anonymize else brief.get("classes", {}).get(c, "")
        L.append(f"- {class_show[i]}" + (f": {desc}" if desc else "") + f" (n={counts[i]})")
    return "\n".join(L)


def history_block(history, limit=10):
    if not history:
        return "(none yet)"
    return "\n".join(f"- {h['text']} -> {h['outcome']}" for h in history[-limit:])


def user_prompt(*, task, features_txt, classes_txt, gradient_txt, history_txt, k, mode):
    lang = "words (LOW / MEDIUM / HIGH)" if mode == "fuzzy" else "thresholds"
    return f"""## Task
{task}

## Classes
{classes_txt}

## Features
{features_txt}

{gradient_txt}

## Recent attempts (rule -> what happened)
{history_txt}

## Your job
Propose {k} new rules, written with {lang}, that would fix the largest errors above.
- Do not repeat a current rule or a recent attempt.
- Prefer simple rules; use a second condition only when one condition is not enough.
- Use your knowledge of what the features mean, and the evidence above.
Answer with JSON only."""


REPAIR = ("Your answer could not be used: {error}. Reply again with JSON only, in exactly the format given, "
          "using only the listed features, classes and allowed values.")
