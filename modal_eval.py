"""Evaluate survey imputation across multiple LLMs on Modal.

Masks a known column, runs Gemini 3 Flash, GPT-4o-mini, and Claude Opus
in parallel with Pydantic structured output, then compares distribution
accuracy.

Usage:
    uv run modal run modal_eval.py
"""

import json
from pathlib import Path

import modal

app = modal.App("survey-imputation-eval")

MINUTES = 60
DATA_DIR = Path(__file__).parent / "data"
RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# ── Holdout column to mask and evaluate against ──
HOLDOUT_COL = "How satisfied are you with the way democracy is working in the U.S.?"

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

CONTEXT_COLS = [
    "What is your overall opinion of Joe Biden ?",
    "What is your overall opinion of Donald Trump ?",
    "Do you favor or oppose allowing gay and lesbian people to marry legally?",
    "Is the U.S more or less stable than other wealthy nations?",
]

SYSTEM_PROMPT = "You are a survey simulation assistant. Reply with ONLY the exact answer text, nothing else."


# ── Prompt builder (runs locally) ──


def _get_blanked_questions() -> set[str]:
    """Load questions that are fully or half blanked (not usable as context)."""
    blanked = set()
    for fname in ("questions_full.json", "questions_half.json"):
        path = DATA_DIR / fname
        if path.exists():
            with open(path) as f:
                blanked |= {q["question"] for q in json.load(f)}
    return blanked


def build_prompts(df, holdout_col: str, full: bool = False) -> tuple[list[str], list[str]]:
    """Build one prompt per respondent. Returns (prompts, possible_answers)."""
    import pandas as pd

    possible_answers = df[holdout_col].dropna().unique().tolist()

    if full:
        blanked = _get_blanked_questions()
        context_cols = [
            c for c in df.columns
            if c not in DEMO_COLS and c != holdout_col and c not in blanked and c != "Unique ID"
        ]
    else:
        context_cols = CONTEXT_COLS

    prompts = []
    for _, row in df.iterrows():
        profile = "\n".join(f"- {col}: {row[col]}" for col in DEMO_COLS if col in row.index)
        opinions = "\n".join(
            f"- {col[:80]}: {row[col]}"
            for col in context_cols
            if col in row.index and pd.notna(row[col])
        )
        prompt = f"""You are simulating a US survey respondent. Based on their profile and other answers, predict their most likely answer to the question below.

RESPONDENT PROFILE:
{profile}

THEIR OTHER ANSWERS:
{opinions}

QUESTION: {holdout_col}

POSSIBLE ANSWERS (pick exactly one):
{json.dumps(possible_answers)}

Reply with ONLY the answer text, nothing else."""
        prompts.append(prompt)

    return prompts, possible_answers


def make_answer_model(possible_answers: list[str]):
    """Build a Pydantic model with answer constrained to a Literal of possible values."""
    from enum import Enum

    from pydantic import BaseModel

    AnswerEnum = Enum("AnswerEnum", {a: a for a in possible_answers})

    class SurveyAnswer(BaseModel):
        answer: AnswerEnum

    return SurveyAnswer


# ── Modal image ──

llm_image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install("pydantic-ai[google,openai,anthropic]>=1.0.0")
)


# ── Async batch processing (same pattern as modal_app.py) ──


def _process_batch(agent, prompts: list[str], concurrency: int = 15) -> list[str]:
    """Process all prompts concurrently with semaphore. Agent uses structured output."""
    import asyncio

    async def process_one(i: int, prompt: str) -> tuple[int, str]:
        try:
            result = await agent.run(prompt)
            return i, result.output.answer.value
        except Exception as e:
            print(f"[ERROR] Row {i}: {type(e).__name__}: {e}")
            return i, ""

    async def process_all():
        sem = asyncio.Semaphore(concurrency)
        results = [""] * len(prompts)
        completed = 0

        async def bounded(i: int, prompt: str):
            nonlocal completed
            async with sem:
                idx, answer = await process_one(i, prompt)
                results[idx] = answer
                completed += 1
                if completed % 25 == 0:
                    print(f"  [{completed}/{len(prompts)}] done")

        await asyncio.gather(*[bounded(i, p) for i, p in enumerate(prompts)])
        return results

    return asyncio.run(process_all())


# ── Model classes ──


@app.cls(
    image=llm_image,
    secrets=[modal.Secret.from_name("gemini-secret")],
    timeout=30 * MINUTES,
)
class GeminiFlash:
    @modal.enter()
    def start(self):
        pass

    @modal.method()
    def predict(self, prompts: list[str], possible_answers: list[str]) -> list[str]:
        from pydantic_ai import Agent
        answer_model = make_answer_model(possible_answers)
        agent = Agent("google-gla:gemini-3-flash-preview", system_prompt=SYSTEM_PROMPT, output_type=answer_model)
        return _process_batch(agent, prompts)


@app.cls(
    image=llm_image,
    secrets=[modal.Secret.from_name("openai-secret")],
    timeout=30 * MINUTES,
)
class GPT4oMini:
    @modal.enter()
    def start(self):
        pass

    @modal.method()
    def predict(self, prompts: list[str], possible_answers: list[str]) -> list[str]:
        from pydantic_ai import Agent
        answer_model = make_answer_model(possible_answers)
        agent = Agent("openai:gpt-4o-mini", system_prompt=SYSTEM_PROMPT, output_type=answer_model)
        return _process_batch(agent, prompts)


@app.cls(
    image=llm_image,
    secrets=[modal.Secret.from_name("anthropic-secret")],
    timeout=30 * MINUTES,
)
class ClaudeOpus:
    @modal.enter()
    def start(self):
        pass

    @modal.method()
    def predict(self, prompts: list[str], possible_answers: list[str]) -> list[str]:
        from pydantic_ai import Agent
        answer_model = make_answer_model(possible_answers)
        agent = Agent("anthropic:claude-opus-4-6", system_prompt=SYSTEM_PROMPT, output_type=answer_model)
        return _process_batch(agent, prompts)


# ── Evaluation ──


def evaluate(name: str, predictions: list[str], true: list[str], possible: list[str]):
    """Print distribution comparison for one model."""
    import numpy as np
    import pandas as pd
    from scipy.spatial.distance import jensenshannon

    true_counts = pd.Series(true).value_counts(normalize=True)
    pred_counts = pd.Series(predictions).value_counts(normalize=True)

    all_cats = sorted(set(possible))
    true_vec = np.array([true_counts.get(c, 0) for c in all_cats])
    pred_vec = np.array([pred_counts.get(c, 0) for c in all_cats])

    js_div = jensenshannon(true_vec, pred_vec)
    accuracy = sum(p == t for p, t in zip(predictions, true)) / len(true)

    print(f"\n{'─'*60}")
    print(f"  {name}")
    print(f"{'─'*60}")
    print(f"  Row accuracy:        {accuracy:.1%}")
    print(f"  Jensen-Shannon div:  {js_div:.4f}  (lower = better)")
    print(f"\n  {'Answer':<35} {'True':>6} {'Pred':>6} {'Diff':>6}")
    print(f"  {'─'*53}")
    for cat in all_cats:
        t = true_counts.get(cat, 0)
        p = pred_counts.get(cat, 0)
        print(f"  {cat:<35} {t:5.1%} {p:5.1%} {p-t:+5.1%}")

    return {"model": name, "accuracy": accuracy, "js_divergence": js_div}


# ── Entrypoint ──


@app.local_entrypoint()
def main(full: bool = False):
    import pandas as pd

    df = pd.read_csv(DATA_DIR / "data.csv")
    true_answers = df[HOLDOUT_COL].tolist()
    prompts, possible_answers = build_prompts(df, HOLDOUT_COL, full=full)

    mode = "all opinion columns" if full else f"{len(CONTEXT_COLS)} hardcoded columns"
    print(f"Context mode: {mode}")
    print(f"Holdout: {HOLDOUT_COL[:60]}...")
    print(f"Possible answers: {possible_answers}")
    print(f"Respondents: {len(prompts)}")

    # Launch 3 models in parallel (structured output constrains answers)
    print("\n[LAUNCH] Starting 3 models in parallel on Modal (structured output)...")
    gemini_flash = GeminiFlash()
    gpt = GPT4oMini()
    claude = ClaudeOpus()

    flash_future = gemini_flash.predict.spawn(prompts, possible_answers)
    gpt_future = gpt.predict.spawn(prompts, possible_answers)
    claude_future = claude.predict.spawn(prompts, possible_answers)

    # Collect results (no validation needed — structured output guarantees valid answers)
    print("\n[RESULTS] Gemini 3 Flash:")
    flash_preds = flash_future.get()
    print("[RESULTS] GPT-4o-mini:")
    gpt_preds = gpt_future.get()
    print("[RESULTS] Claude Opus 4.6:")
    claude_preds = claude_future.get()

    # Evaluate all
    print(f"\n{'='*60}")
    print(f"  HOLDOUT EVALUATION: {HOLDOUT_COL[:50]}...")
    print(f"{'='*60}")

    results = []
    results.append(evaluate("Gemini 3 Flash", flash_preds, true_answers, possible_answers))
    results.append(evaluate("GPT-4o-mini", gpt_preds, true_answers, possible_answers))
    results.append(evaluate("Claude Opus 4.6", claude_preds, true_answers, possible_answers))

    # Summary table
    print(f"\n{'='*60}")
    print(f"  SUMMARY")
    print(f"{'='*60}")
    print(f"  {'Model':<20} {'Accuracy':>10} {'JS Div':>10}")
    print(f"  {'─'*40}")
    for r in sorted(results, key=lambda x: x["js_divergence"]):
        print(f"  {r['model']:<20} {r['accuracy']:>9.1%} {r['js_divergence']:>10.4f}")

    # Save detailed results
    out = pd.DataFrame({
        "Unique ID": df["Unique ID"],
        "true": true_answers,
        "gemini_flash": flash_preds,
        "gpt4o_mini": gpt_preds,
        "claude_opus": claude_preds,
    })
    out.to_csv(RESULTS_DIR / "holdout_eval_models.csv", index=False)
    print("\n[SAVED] results/holdout_eval_models.csv")
