"""Impute half-blanked survey questions using multiple LLMs on Modal.

For each half-blanked question (50% known, 50% missing):
1. Ask each LLM to RANK all possible answers per respondent (structured output)
2. Compute target quotas from the known distribution
3. Greedily allocate answers to match the target distribution

Usage:
    uv run modal run modal_half_questions.py
    uv run modal run modal_half_questions.py --full
    uv run modal run modal_half_questions.py --validate
"""

import json
from pathlib import Path

import modal

app = modal.App("survey-half-imputation")

MINUTES = 60
DATA_DIR = Path(__file__).parent / "data"
RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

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

SYSTEM_PROMPT = "You are a survey simulation assistant."


# ── Prompt builder ──


def _get_blanked_questions() -> set[str]:
    """Load questions that are fully or half blanked."""
    blanked = set()
    for fname in ("questions_full.json", "questions_half.json"):
        path = DATA_DIR / fname
        if path.exists():
            with open(path) as f:
                blanked |= {q["question"] for q in json.load(f)}
    return blanked


def build_prompts_for_question(
    df, question: str, possible_answers: list[str], full: bool = False,
    target_missing: bool = True,
) -> tuple[list[int], list[str]]:
    """Build prompts for rows. Returns (row_indices, prompts).

    target_missing=True  → build prompts for NaN rows (imputation mode)
    target_missing=False → build prompts for known rows (validation mode)
    """
    import pandas as pd

    blanked = _get_blanked_questions()
    if full:
        context_cols = [
            c for c in df.columns
            if c not in DEMO_COLS and c != question and c not in blanked and c != "Unique ID"
        ]
    else:
        context_cols = CONTEXT_COLS

    # Known distribution to include as context
    known = df[question].dropna()
    dist_lines = []
    for ans, pct in known.value_counts(normalize=True).items():
        dist_lines.append(f"  {pct:.0%} answered \"{ans}\"")
    dist_text = "\n".join(dist_lines)

    row_indices = []
    prompts = []
    for idx, row in df.iterrows():
        if target_missing and pd.notna(row[question]):
            continue
        if not target_missing and pd.isna(row[question]):
            continue

        row_indices.append(idx)
        profile = "\n".join(f"- {col}: {row[col]}" for col in DEMO_COLS if col in row.index)
        opinions = "\n".join(
            f"- {col[:80]}: {row[col]}"
            for col in context_cols
            if col in row.index and pd.notna(row[col])
        )
        prompt = f"""You are simulating a US survey respondent. Based on their profile and other answers, rank ALL possible answers from most likely to least likely for this respondent.

RESPONDENT PROFILE:
{profile}

THEIR OTHER ANSWERS:
{opinions}

KNOWN DISTRIBUTION (from other respondents in this survey):
{dist_text}

QUESTION: {question}

POSSIBLE ANSWERS:
{json.dumps(possible_answers)}

Rank ALL answers from most likely to least likely for this specific respondent."""
        prompts.append(prompt)

    return row_indices, prompts


def make_ranking_model(possible_answers: list[str]):
    """Build a Pydantic model that returns a ranked list of all answers."""
    from enum import Enum

    from pydantic import BaseModel

    AnswerEnum = Enum("AnswerEnum", {a: a for a in possible_answers})

    class SurveyRanking(BaseModel):
        ranking: list[AnswerEnum]

    return SurveyRanking


def compute_target_counts(known_answers: list[str], n_missing: int) -> dict[str, int]:
    """Compute how many of each answer we need to match the known distribution."""
    import pandas as pd

    known_dist = pd.Series(known_answers).value_counts(normalize=True)
    # Round proportionally, then fix rounding to sum to n_missing
    raw = {ans: pct * n_missing for ans, pct in known_dist.items()}
    counts = {ans: int(round(v)) for ans, v in raw.items()}
    diff = n_missing - sum(counts.values())
    # Adjust the largest category to absorb rounding error
    if diff != 0:
        largest = max(counts, key=counts.get)
        counts[largest] += diff
    return counts


def allocate_answers(rankings: list[list[str]], target_counts: dict[str, int]) -> list[str]:
    """Greedily assign answers respecting target quotas, using each respondent's ranking."""
    remaining = dict(target_counts)
    assignments = [None] * len(rankings)

    for i, ranking in enumerate(rankings):
        for choice in ranking:
            if remaining.get(choice, 0) > 0:
                assignments[i] = choice
                remaining[choice] -= 1
                break
        # Fallback: if all preferred choices exhausted, take whatever has quota
        if assignments[i] is None:
            for choice, count in remaining.items():
                if count > 0:
                    assignments[i] = choice
                    remaining[choice] -= 1
                    break

    return assignments


# ── Modal image ──

llm_image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install("pydantic-ai[google,openai,anthropic]>=1.0.0")
)


# ── Async batch processing ──


def _process_batch(agent, prompts: list[str], concurrency: int = 15) -> list[list[str]]:
    """Process all prompts concurrently. Returns list of rankings."""
    import asyncio

    async def process_one(i: int, prompt: str) -> tuple[int, list[str]]:
        try:
            result = await agent.run(prompt)
            return i, [a.value for a in result.output.ranking]
        except Exception as e:
            print(f"[ERROR] Row {i}: {type(e).__name__}: {e}")
            return i, []

    async def process_all():
        sem = asyncio.Semaphore(concurrency)
        results: list[list[str]] = [[] for _ in prompts]
        completed = 0

        async def bounded(i: int, prompt: str):
            nonlocal completed
            async with sem:
                idx, ranking = await process_one(i, prompt)
                results[idx] = ranking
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
    def predict(self, prompts: list[str], possible_answers: list[str]) -> list[list[str]]:
        from pydantic_ai import Agent
        ranking_model = make_ranking_model(possible_answers)
        agent = Agent("google-gla:gemini-3-flash-preview", system_prompt=SYSTEM_PROMPT, output_type=ranking_model)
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
    def predict(self, prompts: list[str], possible_answers: list[str]) -> list[list[str]]:
        from pydantic_ai import Agent
        ranking_model = make_ranking_model(possible_answers)
        agent = Agent("openai:gpt-4o-mini", system_prompt=SYSTEM_PROMPT, output_type=ranking_model)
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
    def predict(self, prompts: list[str], possible_answers: list[str]) -> list[list[str]]:
        from pydantic_ai import Agent
        ranking_model = make_ranking_model(possible_answers)
        agent = Agent("anthropic:claude-opus-4-6", system_prompt=SYSTEM_PROMPT, output_type=ranking_model)
        return _process_batch(agent, prompts)


# ── Evaluation ──


def evaluate_imputation(question: str, known_answers: list[str], imputed: dict[str, list[str]], possible: list[str]):
    """Evaluate imputed answers against the known distribution."""
    import numpy as np
    import pandas as pd
    from scipy.spatial.distance import jensenshannon
    from scipy.stats import chi2 as chi2_dist

    all_cats = sorted(set(possible))
    known_counts = pd.Series(known_answers).value_counts(normalize=True)
    known_vec = np.array([known_counts.get(c, 0) for c in all_cats])

    print(f"\n{'='*70}")
    print(f"  {question[:65]}...")
    print(f"{'='*70}")
    print(f"  Known: {len(known_answers)}, Imputed per model: {len(next(iter(imputed.values())))}")

    # Distribution table
    print(f"\n  {'Answer':<35} {'Known':>6}", end="")
    for name in imputed:
        print(f" {name:>12}", end="")
    print()
    print(f"  {'─'*35} {'─'*6}", end="")
    for _ in imputed:
        print(f" {'─'*12}", end="")
    print()

    model_results = {}
    for name, preds in imputed.items():
        pred_counts = pd.Series(preds).value_counts(normalize=True)
        pred_vec = np.array([pred_counts.get(c, 0) for c in all_cats])

        full = known_answers + preds
        full_counts = pd.Series(full).value_counts(normalize=True)
        full_vec = np.array([full_counts.get(c, 0) for c in all_cats])

        js_imputed_vs_known = jensenshannon(known_vec, pred_vec)
        js_full_vs_known = jensenshannon(known_vec, full_vec)

        # Chi-squared goodness-of-fit
        observed = pd.Series(preds).value_counts()
        expected_counts = known_counts * len(preds)
        obs_vec = np.array([observed.get(c, 0) for c in all_cats])
        exp_vec = np.array([expected_counts.get(c, 0) for c in all_cats])
        mask = exp_vec > 0
        if mask.sum() > 1:
            chi2 = np.sum((obs_vec[mask] - exp_vec[mask]) ** 2 / exp_vec[mask])
            dof = mask.sum() - 1
            p_value = 1 - chi2_dist.cdf(chi2, dof)
        else:
            chi2, p_value = float("nan"), float("nan")

        model_results[name] = {
            "pred_vec": pred_vec,
            "js_imputed_vs_known": js_imputed_vs_known,
            "js_full_vs_known": js_full_vs_known,
            "chi2": chi2,
            "p_value": p_value,
        }

    for cat in all_cats:
        k = known_counts.get(cat, 0)
        print(f"  {cat:<35} {k:5.1%}", end="")
        for name, preds in imputed.items():
            p = pd.Series(preds).value_counts(normalize=True).get(cat, 0)
            print(f" {p:11.1%}", end="")
        print()

    for name, m in model_results.items():
        print(f"\n  {name}:")
        print(f"    JS div (imputed vs known):  {m['js_imputed_vs_known']:.4f}")
        print(f"    JS div (full vs known):     {m['js_full_vs_known']:.4f}")
        print(f"    Chi-squared:                {m['chi2']:.2f}  (p={m['p_value']:.3f})")

    # Inter-model agreement
    names = list(model_results.keys())
    if len(names) > 1:
        print(f"\n  Inter-model agreement (JS div):")
        for i, n1 in enumerate(names):
            for n2 in names[i + 1:]:
                js = jensenshannon(model_results[n1]["pred_vec"], model_results[n2]["pred_vec"])
                print(f"    {n1} vs {n2}: {js:.4f}")

    return model_results


# ── Entrypoint ──


def validate_question(
    df, question: str, possible: list[str], full: bool,
    gemini_flash, gpt, claude,
) -> dict:
    """Run ranking + allocation on the KNOWN answers and measure accuracy."""
    import pandas as pd

    known_answers = df.loc[df[question].notna(), question].tolist()
    row_indices, prompts = build_prompts_for_question(
        df, question, possible, full=full, target_missing=False,
    )
    target_counts = compute_target_counts(known_answers, len(known_answers))

    print(f"\n[VALIDATE] {question[:60]}...")
    print(f"  Known answers: {len(known_answers)}, Target quotas: {target_counts}")

    flash_future = gemini_flash.predict.spawn(prompts, possible)
    gpt_future = gpt.predict.spawn(prompts, possible)
    claude_future = claude.predict.spawn(prompts, possible)

    flash_rankings = flash_future.get()
    gpt_rankings = gpt_future.get()
    claude_rankings = claude_future.get()

    all_rankings = {
        "Gemini Flash": flash_rankings,
        "GPT-4o-mini": gpt_rankings,
        "Claude Opus": claude_rankings,
    }

    print(f"\n  {'Model':<20} {'Top-1 Acc':>10} {'Allocated Acc':>14} {'Top-1 = Alloc':>14}")
    print(f"  {'─'*58}")

    question_results = {
        "question": question,
        "n_known": len(known_answers),
        "target_counts": target_counts,
        "models": {},
        "inter_model_agreement": {},
    }

    for name, rankings in all_rankings.items():
        allocated = allocate_answers(rankings, target_counts)

        top1_correct = sum(
            r[0] == true for r, true in zip(rankings, known_answers) if r
        )
        top1_acc = top1_correct / len(known_answers)

        alloc_correct = sum(
            a == true for a, true in zip(allocated, known_answers)
        )
        alloc_acc = alloc_correct / len(known_answers)

        same = sum(
            a == r[0] for a, r in zip(allocated, rankings) if r
        )
        same_pct = same / len(known_answers)

        print(f"  {name:<20} {top1_acc:>9.1%} {alloc_acc:>13.1%} {same_pct:>13.1%}")

        question_results["models"][name] = {
            "top1_accuracy": round(top1_acc, 4),
            "allocated_accuracy": round(alloc_acc, 4),
            "top1_equals_allocated": round(same_pct, 4),
            "per_respondent": [
                {
                    "row_index": idx,
                    "true_answer": true,
                    "top1": r[0] if r else None,
                    "allocated": a,
                    "ranking": r,
                    "top1_correct": (r[0] == true) if r else False,
                    "allocated_correct": a == true,
                }
                for idx, true, r, a in zip(row_indices, known_answers, rankings, allocated)
            ],
        }

    # Inter-model top-1 agreement at individual level
    names = list(all_rankings.keys())
    print(f"\n  Individual-level agreement (% same top-1 pick):")
    for i, n1 in enumerate(names):
        for n2 in names[i + 1:]:
            agree = sum(
                r1[0] == r2[0]
                for r1, r2 in zip(all_rankings[n1], all_rankings[n2])
                if r1 and r2
            )
            pct = agree / len(known_answers)
            print(f"    {n1} vs {n2}: {pct:.1%}")
            question_results["inter_model_agreement"][f"{n1} vs {n2}"] = round(pct, 4)

    return question_results


@app.local_entrypoint()
def main(full: bool = False, validate: bool = False):
    import pandas as pd

    df = pd.read_csv(DATA_DIR / "data.csv")

    with open(DATA_DIR / "questions_half.json") as f:
        half_questions = json.load(f)

    mode = "all opinion columns" if full else f"{len(CONTEXT_COLS)} hardcoded columns"
    print(f"Context mode: {mode}")
    print(f"Half-blanked questions: {len(half_questions)}")

    gemini_flash = GeminiFlash()
    gpt = GPT4oMini()
    claude = ClaudeOpus()

    if validate:
        print("\n*** VALIDATION MODE: testing on known answers ***")
        validation_results = []
        for q_info in half_questions:
            result = validate_question(
                df, q_info["question"], q_info["possible_answers"],
                full, gemini_flash, gpt, claude,
            )
            validation_results.append(result)

        out_path = RESULTS_DIR / "validation_results.json"
        out_path.write_text(json.dumps(validation_results, indent=2, ensure_ascii=False))
        print(f"\n[SAVED] results/validation_results.json")
        return

    all_results = {}

    for q_info in half_questions:
        question = q_info["question"]
        possible = q_info["possible_answers"]

        row_indices, prompts = build_prompts_for_question(df, question, possible, full=full)
        known_answers = df[question].dropna().tolist()
        target_counts = compute_target_counts(known_answers, len(row_indices))

        print(f"\n[LAUNCH] {question[:60]}... ({len(prompts)} to impute)")
        print(f"  Target quotas: {target_counts}")

        flash_future = gemini_flash.predict.spawn(prompts, possible)
        gpt_future = gpt.predict.spawn(prompts, possible)
        claude_future = claude.predict.spawn(prompts, possible)

        flash_rankings = flash_future.get()
        gpt_rankings = gpt_future.get()
        claude_rankings = claude_future.get()

        imputed = {
            "Gemini Flash": allocate_answers(flash_rankings, target_counts),
            "GPT-4o-mini": allocate_answers(gpt_rankings, target_counts),
            "Claude Opus": allocate_answers(claude_rankings, target_counts),
        }

        evaluate_imputation(question, known_answers, imputed, possible)
        all_results[question] = {"imputed": imputed, "row_indices": row_indices}

    # Save imputed values
    output = df.copy()
    for question, data in all_results.items():
        indices = data["row_indices"]
        for model_name, preds in data["imputed"].items():
            col_name = f"{question[:40]}... [{model_name}]"
            output[col_name] = output[question]
            for idx, pred in zip(indices, preds):
                output.at[idx, col_name] = pred

    output.to_csv(RESULTS_DIR / "half_questions_imputed.csv", index=False)
    print(f"\n[SAVED] results/half_questions_imputed.csv")
