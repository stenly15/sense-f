# SENSE-F: SENSE with linguistic fuzzy rules

SENSE-F extends Prof. Loke's **SENSE** loop from crisp thresholds to fuzzy rules
written in words:

* the **LLM** proposes rules such as `IF Plas is HIGH AND Mass is HIGH THEN tested_positive`;
* **CMA-ES** fits what LOW / MEDIUM / HIGH mean for each feature on the data;
* a **champion-vs-challenger gate** on held-out data decides which rules are kept.

Crisp SENSE runs through the same code (`--mode crisp`). It uses the same LLM,
semantic gradient, fitting, gate and budget, so the comparison isolates the rule
language.

The SENSE loop itself (semantic gradient → LLM proposal → fitted numbers → gate)
is Prof. Loke's. What SENSE-F adds is the linguistic rule language with shared
fuzzy partitions, the semantic-consistency check, and the controlled fuzzy-vs-crisp
comparison.

## Install

```bash
pip install -r requirements.txt
python -m pytest -q tests          # 17 tests, about 10 s, no API key needed
```

## Data

Put the KEEL 5-fold partitions in `data/keel/<name>/` (see `data/keel/README.md`).
Then check the data, the dataset briefs and the LLM budget. The dry run makes no API calls:

```bash
python scripts/run_sensef.py --datasets all --dry-run --seeds 0,1,2
```

For every dataset the dry run prints:
- the folds, rows and classes;
- which features of the brief did not match the KEEL attribute names (**fix these in `briefs/<name>.json`**);
- the size of the first prompt and an upper bound on the number of LLM calls.

It also writes each dataset's first prompt to `results/dry_run/`. Read one before spending money.

Things to check by hand before the first real run:
- **Attribute names.** The briefs were written from the KEEL documentation. Real files sometimes name attributes differently; aliases are supported.
- **haberman.** `positive` should be the minority class (died within 5 years). If not, swap the two class descriptions.
- **bupa.** Its class is the original *selector* field, not a confirmed diagnosis. The brief says so. Keep it as a dataset where the LLM's background knowledge cannot help, or drop it.

No download yet? These run offline: `--datasets sk:iris,sk:wine,synthetic:fault`.

## LLM setup

Easiest, and it works in every terminal (including IDE terminals such as Kiro or VS Code, and commands an
IDE agent runs): copy `.env.example` to `.env` in the project folder and fill in your key.
Values in `.env` win over variables set in the terminal. Never share or commit `.env` (it is in `.gitignore`).

Or set environment variables in the terminal you run from:

```bash
# DeepSeek or any OpenAI-compatible endpoint (OpenRouter, vLLM, Ollama: http://localhost:11434/v1)
export SENSEF_BACKEND=openai
export SENSEF_MODEL=<model id from your provider, e.g. the deepseek-v4.1-flash id>
export SENSEF_BASE_URL=https://api.deepseek.com
export SENSEF_API_KEY=...

# or Anthropic
export SENSEF_BACKEND=anthropic SENSEF_MODEL=claude-haiku-5-5 SENSEF_API_KEY=...
```

Then test the settings with one tiny request: `python scripts/check_llm.py`. It shows what the program sees (backend, model, base URL, a masked key), warns about common mistakes and prints SUCCESS or the reason it failed.

- **Caching.** Every answer is cached in `.cache/llm/`, keyed by prompt, model, temperature and seed. A rerun costs nothing, and different seeds still sample new answers.
- **Logging.** Every prompt and answer is logged next to its result (`*.llm.jsonl`). That log is what you show Prof. Loke for "how is the LLM generating the rules".

## Running it, step by step

Every command skips finished runs, so you can stop and restart at any time.
Start with one dataset (iris) to check that everything works, then add the others with
`--datasets iris,wine,pima,...` or `--datasets all`.

1. Check the data, the brief and the budget (no LLM calls):
   `python scripts/run_sensef.py --datasets iris --dry-run`
2. One fold of each mode, then read the rules (`rules_text` in the JSON) and the LLM's answers (`.llm.jsonl`):
   `python scripts/run_sensef.py --datasets iris --folds 1 --mode fuzzy`
   `python scripts/run_sensef.py --datasets iris --folds 1 --mode crisp`
3. All folds and seeds:
   `python scripts/run_sensef.py --datasets iris --mode fuzzy --seeds 0,1,2 --workers 3`
   `python scripts/run_sensef.py --datasets iris --mode crisp --seeds 0,1,2 --workers 3`
4. Baselines (Chi, RIPPER, CART depth 4, random forest, majority):
   `python scripts/run_baselines.py --datasets iris --seeds 0,1,2`
   FURIA needs WEKA: `python scripts/run_furia.py --weka-jar ... --furia-jar ... --datasets iris`
5. Ablations, one seed each:
   `--anonymize` (did it cheat?), `--proposer random` (is the LLM needed?), `--no-tune` (is tuning needed?)
6. Tables, statistics and figures:
   `python scripts/analyze.py --results results`
   (the Friedman test needs at least 5 datasets; with fewer, the tables and figures are still written)

`run_all.sh` runs steps 1 and 3 to 6; set `DATASETS=iris` (or a list) to limit it.

**Budget.** The main runs (10 datasets × 5 folds × 3 seeds × 2 modes × up to 15 rounds) plus the two LLM ablations come to at most about 6,600 LLM calls. Early stopping usually halves that. Prompts are roughly 1,200–2,500 tokens; answer length depends on the model, so check `llm_usage.csv` (or `llm_usage` in a result file) after the first dataset and scale up from there. Answers that need a repair call (unreadable JSON) cost a second, longer call; `repairs` per round and `truncated` in `llm_usage` show how often that happens. If answers are cut off, raise `--max-tokens` (default 4000; you pay only for tokens actually generated).

**Time.** Fitting takes about 5–20 s of CPU per run. The LLM's response time dominates, so use `--workers`.

## Outputs

`results/<variant>/<dataset>/fold<k>_seed<s>.json` holds one run:
- test and train accuracy, balanced accuracy and macro-F1;
- number of rules and conditions;
- the final rules in original units, with what each word means after tuning;
- the tuned partitions;
- semantic consistency;
- every round (proposals, invalid answers and why, which variant was accepted or rejected, removals);
- the learning curve (`trajectory`);
- LLM usage.

`results/analysis/` (written by `analyze.py`):
- `main_table.{md,csv,tex}`: balanced accuracy (and number of rules) per dataset × method, the mean, and the average rank;
- `stats.md`:
  - Wilcoxon test of fuzzy vs crisp (accuracy and rule count; dataset level, plus fold level as a secondary check);
  - Friedman test, then SENSE-F against each method with Holm correction;
- `semantic.csv`, `llm_usage.csv` (invalid-answer rate, acceptance rate, repair calls, cut-off answers, tokens);
- `rules.md`: final rule bases next to the true rules (synthetic data) and the LLM's stated reasons;
- `fig_accuracy_vs_rules`, `fig_learning_curves`, `fig_partitions_<dataset>` (PNG and PDF).

## How it works (the design decisions to describe in the paper)

**Rule language.**
- Fuzzy: `IF x is TERM [AND y is TERM] THEN class`, with TERM ∈ {LOW, MEDIUM, HIGH}.
- Crisp: `x > v`, `x < v`.
- At most 2 conditions per rule.
- A feature can be a composite `A-B` or `A/B` of two features.
- The parser rejects anything else, and the reason is sent back to the LLM in the next prompt.

**Fuzzy partition.**
- Each feature has three triangular terms on [0, 1], defined by three points l < m < h:
  - LOW is 1 up to l and 0 from m;
  - MEDIUM peaks at m;
  - HIGH is 0 up to m and 1 from h.
- The memberships always sum to 1, and **LOW < MEDIUM < HIGH holds by construction**. Tuning can move what a word means but can never swap the words.
- The partition is **shared**: "HIGH glucose" means the same thing in every rule.

**Fitting.**
- CMA-ES fits the partitions of all features the rule base uses (fuzzy) or one threshold per condition (crisp).
- The objective is soft balanced accuracy on the fit data.
- Fuzzy fitting adds a small pull toward the default partition (`--lam`, the semantic anchor), so a word keeps roughly its everyday meaning unless the data insists.
- Certainty factors are computed from the data: penalized and class-balanced. Since 4 Dec 2026 the penalty is the
  *mean* of the other classes' confidences (Ishibuchi & Yamamoto's CF_IV), so a rule needs a class confidence above
  1/C, not above 0.5. The first runs used the *sum* (CF_II), which accepted almost no rules on datasets with many or
  very small classes (ecoli, glass). For two classes both are identical. `--cf-rest sum` reproduces the old
  behaviour (results go to `<variant>_cfsum`). The Chi baseline keeps the sum version.
- The LLM never sets the fuzzy numbers. Its crisp numbers are only starting guesses.

**Inference.**
- A single winning rule decides, plus an ELSE rule for the majority class with strength "1 − the strongest firing".
- In crisp mode this is exactly "no rule fires → majority".
- In fuzzy mode a rule wins only where it applies clearly, so a sparse rule base does not take over every point its words barely touch.

**Loop** (`sensef/loop.py`):
1. Split the training fold 75/25 into fit and validation data.
2. Compute the semantic gradient on the fit data:
   - the largest confusions;
   - for each, the features that best separate the missed points (medians and LOW/MED/HIGH shares);
   - composite candidates that separate better than their parts;
   - example rows;
   - false alarms of existing rules.
3. The LLM proposes k rules.
4. Each rule, and each version with one condition dropped (pruning a useless condition), is fitted together with the rule base. Rules with CF ≤ 0 or tiny support are discarded.
5. Champion vs challenger on validation balanced accuracy: accept the best rule, then try the rest on top of the new champion.
6. Try removing each rule.
7. Stop after `--patience` rounds with no accepted rule, or when validation balanced accuracy reaches 1.0 (no rule can pass the gate then).
8. Refit the numbers once on the whole training fold, then score the test fold once.

**Same information in both modes.** The semantic gradient gives medians and LOW/MED/HIGH shares in both fuzzy and crisp mode; only the rule language differs.

**Semantic consistency** (`sensef/metrics.py`):
- *Word agreement* (column `dir_agreement`): share of conditions whose word, in its everyday meaning (the default partition), fits the rule's class better than the other classes. Each condition is judged where the rule's other conditions hold, so the upper bound in "PetalWidth > 0.7 AND PetalLength < 5.1 → versicolor" is judged among wide-petalled flowers. Crisp conditions count as words too (`>` = HIGH, `<` = LOW).
- *Partition shift*: how far tuning moved each used partition from the default.
- *Squeezed terms*: used words narrowed below 15% of the range.

The order of the words is not a metric, because it holds by construction.

## Ablations

| Flag | Question |
|---|---|
| `--mode crisp` | RQ1: fuzzy vs crisp under the same loop |
| `--anonymize` | RQ4: does the LLM use background knowledge? Names and descriptions become x1…xn and class_1… |
| `--proposer random` | Is the LLM needed? Random rules from the same grammar and candidate pool, through the same gate. This is an ablation, not a simulated LLM. |
| `--no-tune` | Is CMA-ES needed? Fuzzy: default partitions. Crisp: the LLM's own numbers. |
| `--lam 0 / 0.3` | How strong should the semantic anchor be? (affects partition shift) |

## Known gaps and honest notes

- **Not yet run with a real LLM.** The sandbox could not reach any API. The LLM code path was tested against a local fake server for both the OpenAI and the Anthropic formats, including code fences, the repair round, invalid terms and cache replay. **Numbers produced with the fake server mean nothing.**
- **`run_furia.py` is untested.** WEKA could not be downloaded in the sandbox. Check fold 1 by hand.
- **RIPPER is one-vs-rest** (wittgenstein is binary). Classes are learned from rarest to most frequent, as in JRip.
- **No Fisher-information rounding of thresholds.** SENSE's spec has it, but it is not needed for the fuzzy-vs-crisp comparison. Crisp thresholds are printed with 3 significant digits.
- **Two settings worth a sensitivity check:**
  - With few validation points (haberman, newthyroid), one point can decide the gate. The `--val-frac` setting matters there.
  - `--lam` controls how far the words can drift. On the synthetic data the tuned partitions land near the true meanings; for example, temperature HIGH starts around 76–82 °C against a true value of 80.

## Files

```
sensef/
  data.py        KEEL .dat parser, folds, CSV / sklearn / synthetic loaders, brief matching
  features.py    feature expressions (incl. composites), scaling, names hidden from the LLM
  fuzzy.py       3-term strong triangular partition
  model.py       rules, firing, certainty factors, single-winner + ELSE inference, rendering
  fit.py         CMA-ES fitting (fuzzy partitions / crisp thresholds)
  gradient.py    semantic gradient
  prompts.py     system and user prompts
  llm.py         OpenAI-compatible / Anthropic client, disk cache, JSONL log
  proposers.py   LLM proposer (parse + validate + one repair round), random proposer
  loop.py        the SENSE-F loop for one fold
  metrics.py     accuracy, complexity, semantic consistency
  baselines.py   Chi, RIPPER (OvR), CART depth 4, random forest, majority
  synthetic.py   synthetic data with known fuzzy rules
  results.py     collect JSON results into tables
scripts/  run_sensef.py, run_baselines.py, run_furia.py, analyze.py, check_llm.py
briefs/   one JSON per dataset: task, feature meanings, class meanings (true rules for synthetic)
tests/    test_sensef.py, fake_llm_server.py
```
