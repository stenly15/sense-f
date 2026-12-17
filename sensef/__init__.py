"""SENSE-F: SENSE with linguistic fuzzy rules.

The LLM proposes rules in words (LOW / MEDIUM / HIGH); code fits what the
words mean on data (shared fuzzy partitions tuned by CMA-ES), and a
champion-vs-challenger gate on held-out data decides which rules are kept.
Crisp SENSE (thresholds instead of words) runs through the same code with
mode="crisp" and is the control.
"""

__version__ = "0.1.0"

TERMS = ("LOW", "MEDIUM", "HIGH")
