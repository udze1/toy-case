# Survey Data Imputation with Multiple LLMs

Evaluate and impute missing survey responses using Gemini 3 Flash, GPT-4o-mini, and Claude Opus, with distribution-matching via ranked structured output.

## Prerequisites

- Python >= 3.13
- [uv](https://docs.astral.sh/uv/) package manager
- [Modal](https://modal.com/) account with secrets configured: `gemini-secret`, `openai-secret`, `anthropic-secret`
- A Google API key (for `llm_eval.py` which calls Gemini directly)

Install dependencies:

```bash
uv sync
```

## Project Structure

```
toy_case/
├── data/                        # Input data (read-only)
│   ├── data.csv                 # Survey dataset (100 respondents, ~30 columns)
│   ├── questions_full.json      # 4 questions with 100% blanking
│   ├── questions_half.json      # 4 questions with ~50% blanking
│   └── README.md                # Challenge description
├── results/                     # All generated outputs
│   ├── demographics.png
│   ├── distributions_extreme.png
│   ├── half_blanked_distributions.png
│   ├── holdout_eval.csv
│   ├── holdout_eval_models.csv
│   ├── half_questions_imputed.csv
│   ├── full_questions_imputed.csv
│   ├── validation_results.json
│   ├── email_metadata_cleaned.json
│   └── cleaned_email_logs
├── preprocessing.py
├── general_stats.py
├── llm_eval.py
├── email_cleaner.py
├── modal_eval.py
├── modal_half_questions.py
├── modal_full_questions.py
└── pyproject.toml
```

## Scripts

### `preprocessing.py`

Minimal data-loading sanity check. Reads `data/data.csv` and prints the first 5 rows.

```bash
uv run python preprocessing.py
```

No arguments. No output files.

---

### `general_stats.py`

Generates statistics and visualizations of the survey dataset: demographic distributions, entropy analysis of opinion columns (most skewed vs most uniform), and distributions of half-blanked questions.

```bash
uv run python general_stats.py
```

No arguments. Prints entropy rankings and summary stats to stdout.

**Output files (in `results/`):**

| File | Description |
|------|-------------|
| `demographics.png` | 3x4 grid of horizontal bar charts for 12 demographic variables |
| `distributions_extreme.png` | 5 most skewed + 5 most uniform opinion distributions |
| `half_blanked_distributions.png` | Known-answer distributions for the 4 half-blanked questions |

---

### `llm_eval.py`

Single-model holdout evaluation. Masks the question "How satisfied are you with the way democracy is working in the U.S.?", asks Gemini 2.5 Flash to predict each respondent's answer, and compares predicted vs true distributions.

```bash
uv run python llm_eval.py
```

No arguments. Requires a `GEMINI_API_KEY` environment variable (or configured via `pydantic-ai`).

**Output files (in `results/`):**

| File | Description |
|------|-------------|
| `holdout_eval.csv` | Columns: `Unique ID`, true answer, predicted answer |

---

### `email_cleaner.py`

Cleans email addresses from a JSON file containing an `EMAIL` dictionary. Detects noreply/bot addresses, entries with 6+ digits, overly long local parts, and non-whitelisted characters. Replaces the value with the key when heuristics match and the current value is `"xx"`.

```bash
uv run python email_cleaner.py
uv run python email_cleaner.py -i input.json -o results/output.json -l results/log.json
```

**Arguments:**

| Flag | Default | Description |
|------|---------|-------------|
| `-i`, `--input` | `email_metadata.json` | Input JSON file path |
| `-o`, `--output` | `results/email_metadata_cleaned.json` | Cleaned output JSON path |
| `-l`, `--log-output` | `results/cleaned_email_logs` | Detailed log of all cleaning decisions |

**Output files (in `results/`):**

| File | Description |
|------|-------------|
| `email_metadata_cleaned.json` | Cleaned JSON with replaced values |
| `cleaned_email_logs` | JSON log with per-entry details and summary counts |

---

### `modal_eval.py`

Multi-model holdout evaluation on Modal. Same holdout question as `llm_eval.py`, but runs Gemini 3 Flash, GPT-4o-mini, and Claude Opus in parallel with Pydantic structured output (answer constrained to valid values).

```bash
uv run modal run modal_eval.py
uv run modal run modal_eval.py --full
```

**Arguments:**

| Flag | Default | Description |
|------|---------|-------------|
| `--full` | `False` | Use all opinion columns as context instead of 4 hardcoded ones |

**Output files (in `results/`):**

| File | Description |
|------|-------------|
| `holdout_eval_models.csv` | Columns: `Unique ID`, `true`, `gemini_flash`, `gpt4o_mini`, `claude_opus` |

---

### `modal_half_questions.py`

Imputes 4 half-blanked survey questions (50% known, 50% missing) using 3 LLMs on Modal. For each question: asks each LLM to **rank** all possible answers per respondent, then greedily allocates answers to match the known distribution. Has a validation mode that tests the pipeline on the known answers.

```bash
uv run modal run modal_half_questions.py
uv run modal run modal_half_questions.py --full
uv run modal run modal_half_questions.py --validate
uv run modal run modal_half_questions.py --validate --full
```

**Arguments:**

| Flag | Default | Description |
|------|---------|-------------|
| `--full` | `False` | Use all opinion columns as context instead of 4 hardcoded ones |
| `--validate` | `False` | Test ranking+allocation on **known** answers (measures accuracy) |

**Output files (in `results/`):**

| File | Mode | Description |
|------|------|-------------|
| `half_questions_imputed.csv` | default | Original data + imputed columns (`"{question}... [Model]"` per model) |
| `validation_results.json` | `--validate` | Per-question/per-respondent accuracy, rankings, and inter-model agreement |

**Printed metrics:** Top-1 accuracy, allocated accuracy, JS divergence, chi-squared goodness-of-fit, inter-model agreement.

---

### `modal_full_questions.py`

Imputes 4 fully-blanked survey questions (100% missing, 0 known answers) using 3 LLMs on Modal. Since no ground truth exists, it **estimates** a target distribution by computing cosine-similarity-weighted averages of semantically similar reference questions (using `sentence-transformers` with `all-MiniLM-L6-v2`). Then uses the same rank-and-allocate strategy as the half-blanked pipeline.

```bash
uv run modal run modal_full_questions.py
uv run modal run modal_full_questions.py --full
uv run modal run modal_full_questions.py --validate
uv run modal run modal_full_questions.py --validate --full
```

**Arguments:**

| Flag | Default | Description |
|------|---------|-------------|
| `--full` | `False` | Use all opinion columns as context instead of 4 hardcoded ones |
| `--validate` | `False` | Test the estimation pipeline on **half-blanked** questions (where ground truth exists) to validate that cosine-weighted estimation improves over equal-weight |

**Output files (in `results/`):**

| File | Mode | Description |
|------|------|-------------|
| `full_questions_imputed.csv` | default | Original data + imputed columns per model |

**Printed metrics:** Reference weights (cosine similarity), estimated vs actual distributions, JS divergence, top-1/allocated accuracy (validate mode), inter-model agreement.

**How distribution estimation works:**

Each fully-blanked question has a hardcoded set of semantically similar reference questions (in `SIMILAR_QUESTIONS`). The target question and each reference are embedded with `all-MiniLM-L6-v2`. Cosine similarity between the target and each reference determines the weight. The reference distributions are then combined via weighted average, producing the estimated target distribution used to set allocation quotas.

---

## Results Directory

All output files are written to `results/`. The directory is created automatically by each script if it doesn't exist.

| File | Produced by | Description |
|------|-------------|-------------|
| `demographics.png` | `general_stats.py` | Demographic bar charts |
| `distributions_extreme.png` | `general_stats.py` | Extreme opinion distributions |
| `half_blanked_distributions.png` | `general_stats.py` | Known distributions for half-blanked questions |
| `holdout_eval.csv` | `llm_eval.py` | Single-model holdout predictions |
| `holdout_eval_models.csv` | `modal_eval.py` | 3-model holdout predictions |
| `half_questions_imputed.csv` | `modal_half_questions.py` | Imputed half-blanked questions |
| `full_questions_imputed.csv` | `modal_full_questions.py` | Imputed fully-blanked questions |
| `validation_results.json` | `modal_half_questions.py --validate` | Validation metrics |
| `email_metadata_cleaned.json` | `email_cleaner.py` | Cleaned email data |
| `cleaned_email_logs` | `email_cleaner.py` | Email cleaning log |
