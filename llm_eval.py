"""Evaluate LLM imputation by masking a known column and comparing distributions."""

import json
import os
from pathlib import Path

import pandas as pd
import numpy as np
from scipy.spatial.distance import jensenshannon

DATA_DIR = Path(__file__).parent / "data"
RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)
df = pd.read_csv(DATA_DIR / "data.csv")

# ── Pick a holdout column to mask ──
# Choose one with a similar shape to the blanked questions (categorical, 4-5 options, interesting distribution)
# "How satisfied are you with the way democracy is working in the U.S.?" has 5 options, moderate skew
HOLDOUT_COL = "How satisfied are you with the way democracy is working in the U.S.?"

true_answers = df[HOLDOUT_COL].tolist()
true_dist = df[HOLDOUT_COL].value_counts(normalize=True).sort_index()
possible_answers = df[HOLDOUT_COL].dropna().unique().tolist()

print(f"Holdout: {HOLDOUT_COL[:60]}...")
print(f"Possible answers: {possible_answers}")
print(f"\nTrue distribution:")
for ans, pct in df[HOLDOUT_COL].value_counts(normalize=True).items():
    print(f"  {pct:5.1%}  {ans}")

# ── Demographic columns to include in the profile ──
DEMO_COLS = [
    "Age category",
    "Gender",
    "Race-Ethnicity",
    "Education level category 2",
    "Family income",
    "Ideology",
    "Combining ideology and party identification",
    "Religion",
    "Marital status",
]

# ── Correlated opinion columns (pick a few relevant ones) ──
CONTEXT_COLS = [
    "What is your overall opinion of Joe Biden ?",
    "What is your overall opinion of Donald Trump ?",
    "Do you favor or oppose allowing gay and lesbian people to marry legally?",
    "Is the U.S more or less stable than other wealthy nations?",
]


def build_prompt(row: pd.Series) -> str:
    """Build a prompt for a single respondent."""
    profile = "\n".join(f"- {col}: {row[col]}" for col in DEMO_COLS if col in row.index)
    opinions = "\n".join(f"- {col[:80]}: {row[col]}" for col in CONTEXT_COLS if col in row.index and pd.notna(row[col]))

    return f"""You are simulating a US survey respondent. Based on their profile and other answers, predict their most likely answer to the question below.

RESPONDENT PROFILE:
{profile}

THEIR OTHER ANSWERS:
{opinions}

QUESTION: {HOLDOUT_COL}

POSSIBLE ANSWERS (pick exactly one):
{json.dumps(possible_answers)}

Reply with ONLY the answer text, nothing else."""


def call_llm(prompt: str) -> str:
    """Call Gemini via pydantic-ai."""
    from pydantic_ai import Agent

    agent = Agent(
        "google-gla:gemini-2.5-flash",
        system_prompt="You are a survey simulation assistant. Reply with only the exact answer text.",
    )
    result = agent.run_sync(prompt)
    return result.output.strip().strip('"')


def evaluate(predictions: list[str], true: list[str], possible: list[str]):
    """Compare predicted vs true distributions."""
    # Distribution comparison
    true_counts = pd.Series(true).value_counts(normalize=True)
    pred_counts = pd.Series(predictions).value_counts(normalize=True)

    # Align on same categories
    all_cats = sorted(set(possible))
    true_vec = np.array([true_counts.get(c, 0) for c in all_cats])
    pred_vec = np.array([pred_counts.get(c, 0) for c in all_cats])

    js_div = jensenshannon(true_vec, pred_vec)

    # Row-level accuracy
    accuracy = sum(p == t for p, t in zip(predictions, true)) / len(true)

    print(f"\n{'='*60}")
    print(f"EVALUATION RESULTS")
    print(f"{'='*60}")
    print(f"  Row-level accuracy:     {accuracy:.1%}")
    print(f"  Jensen-Shannon div:     {js_div:.4f} (0=identical, lower=better)")
    print(f"\n  {'Answer':<35} {'True':>6} {'Pred':>6} {'Diff':>6}")
    print(f"  {'-'*53}")
    for cat in all_cats:
        t = true_counts.get(cat, 0)
        p = pred_counts.get(cat, 0)
        diff = p - t
        print(f"  {cat:<35} {t:5.1%} {p:5.1%} {diff:+5.1%}")


def main():
    print(f"\nRunning LLM imputation on {len(df)} respondents...")
    predictions = []
    for i, (_, row) in enumerate(df.iterrows()):
        prompt = build_prompt(row)
        pred = call_llm(prompt)

        # Validate answer
        if pred not in possible_answers:
            # Fuzzy match: find closest
            matches = [a for a in possible_answers if a.lower() in pred.lower() or pred.lower() in a.lower()]
            if matches:
                pred = matches[0]
            else:
                print(f"  [WARN] Row {i}: invalid answer '{pred[:50]}', defaulting to most common")
                pred = df[HOLDOUT_COL].value_counts().index[0]

        predictions.append(pred)
        if (i + 1) % 20 == 0:
            print(f"  [{i+1}/100] done")

    evaluate(predictions, true_answers, possible_answers)

    # Save predictions for inspection
    df["predicted_holdout"] = predictions
    df[["Unique ID", HOLDOUT_COL, "predicted_holdout"]].to_csv(RESULTS_DIR / "holdout_eval.csv", index=False)
    print("\n[SAVED] results/holdout_eval.csv")


if __name__ == "__main__":
    main()
