#!/usr/bin/env bash
# The whole experiment, in order. Every step skips finished runs, so you can stop and restart.
# Set the LLM first, e.g.:
#   export SENSEF_BACKEND=anthropic SENSEF_MODEL=claude-haiku-5-5 SENSEF_API_KEY=...
# Limit the datasets with DATASETS, e.g.:  DATASETS=iris bash run_all.sh
set -euo pipefail
cd "$(dirname "$0")"
DATASETS=${DATASETS:-all}
WORKERS=${WORKERS:-3}
SEEDS=${SEEDS:-0,1,2}

echo "== 1. Data, briefs and budget (no LLM calls)"
python scripts/run_sensef.py --datasets "$DATASETS" --dry-run --seeds "$SEEDS"

echo "== 2. Main runs"
python scripts/run_sensef.py --datasets "$DATASETS" --mode fuzzy --seeds "$SEEDS" --workers "$WORKERS" --quiet
python scripts/run_sensef.py --datasets "$DATASETS" --mode crisp --seeds "$SEEDS" --workers "$WORKERS" --quiet

echo "== 3. Baselines"
python scripts/run_baselines.py --datasets "$DATASETS" --seeds "$SEEDS"
# FURIA (needs WEKA, see scripts/run_furia.py):
# python scripts/run_furia.py --weka-jar /path/weka.jar --furia-jar /path/fuzzyUnorderedRuleInduction.jar --datasets "$DATASETS"

echo "== 4. Ablations (one seed)"
python scripts/run_sensef.py --datasets "$DATASETS" --mode fuzzy --anonymize --seeds 0 --workers "$WORKERS" --quiet
python scripts/run_sensef.py --datasets "$DATASETS" --mode fuzzy --proposer random --seeds 0 --workers "$WORKERS" --quiet
python scripts/run_sensef.py --datasets "$DATASETS" --mode fuzzy --no-tune --seeds 0 --workers "$WORKERS" --quiet

echo "== 5. Tables, statistics, figures"
python scripts/analyze.py --results results
