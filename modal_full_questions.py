"""Impute fully-blanked survey questions using multiple LLMs on Modal.

For each fully-blanked question (100% missing, 0 known answers):
1. Estimate a target distribution from semantically similar populated questions
2. Ask each LLM to RANK all possible answers per respondent (structured output)
3. Greedily allocate answers to match the estimated distribution

Usage:
    uv run modal run modal_full_questions.py
    uv run modal run modal_full_questions.py --full
    uv run modal run modal_full_questions.py --validate  # test estimation on half-blanked questions
"""

import json
from pathlib import Path

import modal

app = modal.App("survey-full-imputation")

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

# ── Similar-question config for estimating target distributions ──

SIMILAR_QUESTIONS = {
    "Do you think policies in the United States would improve, get worse or mostly stay the same if more elected officials were Women ?": {
        "references": [
            {
                "column": "Do you think policies in the United States would improve, get worse or mostly stay the same if more elected officials were From poor backgrounds ?",
            },
            {
                "column": "Do you think policies in the United States would improve, get worse or mostly stay the same if more elected officials were Religious ?",
            },
            {
                "column": "Do you think policies in the United States would improve, get worse or mostly stay the same if more elected officials were Young adults ?",
            },
        ],
    },
    "How much of a problem, if at all, China\u2019s growing technological power be for the U.S. ?": {
        "references": [
            {
                "column": "How much of a problem, if at all, China\u2019s policies on human rights be for the U.S. ?",
            },
            {
                "column": "How much of a problem, if at all, China\u2019s military power be for the U.S. ?",
            },
        ],
    },
    "Which statement comes closer to your view, even if neither is exactly right? When dealing with major international issues, our country should\u2026": {
        "references": [
            {
                "column": "Which statement comes closer to your view, even if neither is exactly right?.1",
                "label_mapping": {
                    "Most elected officials don\u2019t care what people like me think": "Follow its own interests even when other countries strongly disagree",
                    "Most elected officials care what people like me think": "Take into account the interests of other countries even if it means making compromises with them",
                    "Refused": "Refused",
                },
            },
            {
                "column": "Which statement comes closer to your view, even if neither is exactly right?.2",
                "label_mapping": {
                    "We should pay less attention to problems overseas and concentrate on problems here at home": "Follow its own interests even when other countries strongly disagree",
                    "It\u2019s best for the future of our country to be active in world affairs": "Take into account the interests of other countries even if it means making compromises with them",
                },
            },
        ],
    },
    "Would Experts, not elected officials, make decisions according to what they think is best for the country be a good or bad way of governing this country?": {
        "references": [
            {
                "column": "How satisfied are you with the way democracy is working in the U.S.?",
                "label_mapping": {
                    "Very satisfied": "Very good",
                    "Somewhat satisfied": "Somewhat good",
                    "Not too satisfied": "Somewhat bad",
                    "Not at all satisfied": "Very bad",
                    "Refused": "Refused",
                },
            },
        ],
    },
}

# Similar-question config for half-blanked questions (used in --validate mode)
SIMILAR_QUESTIONS_HALF = {
    "How confident are you that American social media companies Use your personal information in ways that you feel comfortable with?": {
        "references": [
            {
                "column": "How confident are you that Chinese social media companies Use your personal information in ways that you feel comfortable with?",
            },
            {
                "column": "How confident are you that Chinese social media companies Follow what their privacy policies say they will do with your personal information?",
            },
        ],
    },
    "How do you prefer to get The basic facts about an issue or event  ? ": {
        "references": [
            {
                "column": "How do you prefer to get The most in-depth information about an issue or event  ? ",
            },
            {
                "column": "How do you prefer to get Opinions or takes on an issue or event  ? ",
            },
        ],
    },
    "Do you have a favorable or unfavorable opinion of The European Union ?": {
        "references": [
            {
                "column": "Do you have a favorable or unfavorable opinion of India ?",
            },
            {
                "column": "Do you have a favorable or unfavorable opinion of Russia ?",
            },
            {
                "column": "Do you have a favorable or unfavorable opinion of NATO, that is, North Atlantic Treaty Organization ?",
            },
        ],
    },
}


# ── Distribution estimation ──

_embedding_model = None


def _get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        from sentence_transformers import SentenceTransformer
        _embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedding_model


def estimate_target_distribution(
    df, question: str, possible_answers: list[str], config_dict: dict | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Estimate target distribution by similarity-weighted average of reference distributions.

    Returns (distribution, weights) where weights maps reference column -> weight.
    """
    import numpy as np

    config_dict = config_dict or SIMILAR_QUESTIONS
    config = config_dict[question]
    ref_cols = [ref["column"] for ref in config["references"]]

    # Compute cosine-similarity weights
    model = _get_embedding_model()
    embeddings = model.encode([question] + ref_cols)
    target_emb = embeddings[0]
    ref_embs = embeddings[1:]
    sims = np.array([
        np.dot(target_emb, ref_emb) / (np.linalg.norm(target_emb) * np.linalg.norm(ref_emb))
        for ref_emb in ref_embs
    ])
    weights_arr = sims / sims.sum()
    weights = {col: float(w) for col, w in zip(ref_cols, weights_arr)}

    ref_dists = []
    for ref in config["references"]:
        col = ref["column"]
        mapping = ref.get("label_mapping")
        values = df[col].dropna()
        if mapping:
            values = values.map(mapping).dropna()
        counts = values.value_counts(normalize=True)
        dist = {ans: counts.get(ans, 0.0) for ans in possible_answers}
        ref_dists.append(dist)

    # Weighted average across references
    avg = {}
    for ans in possible_answers:
        avg[ans] = float(np.sum([weights_arr[i] * ref_dists[i][ans] for i in range(len(ref_dists))]))

    # Normalize to sum to 1.0
    total = sum(avg.values())
    if total > 0:
        avg = {ans: v / total for ans, v in avg.items()}

    return avg, weights


def compute_target_counts_from_distribution(dist: dict[str, float], n: int) -> dict[str, int]:
    """Convert a proportion distribution to integer counts summing to n."""
    raw = {ans: pct * n for ans, pct in dist.items()}
    counts = {ans: int(round(v)) for ans, v in raw.items()}
    diff = n - sum(counts.values())
    if diff != 0:
        largest = max(counts, key=counts.get)
        counts[largest] += diff
    return counts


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
    df, question: str, possible_answers: list[str], estimated_dist: dict[str, float], full: bool = False,
) -> tuple[list[int], list[str]]:
    """Build prompts for all rows (all are missing). Returns (row_indices, prompts)."""
    import pandas as pd

    blanked = _get_blanked_questions()
    if full:
        context_cols = [
            c for c in df.columns
            if c not in DEMO_COLS and c != question and c not in blanked and c != "Unique ID"
        ]
    else:
        context_cols = CONTEXT_COLS

    # Estimated distribution as context
    dist_lines = []
    for ans, pct in sorted(estimated_dist.items(), key=lambda x: -x[1]):
        if pct > 0:
            dist_lines.append(f'  {pct:.0%} answered "{ans}"')
    dist_text = "\n".join(dist_lines)

    row_indices = []
    prompts = []
    for idx, row in df.iterrows():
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

ESTIMATED DISTRIBUTION (from similar questions in this survey):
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


def evaluate_full_imputation(
    question: str, estimated_dist: dict[str, float],
    all_rankings: dict[str, list[list[str]]], imputed: dict[str, list[str]],
    possible: list[str],
):
    """Evaluate imputed answers against estimated target. No ground truth needed."""
    import numpy as np
    import pandas as pd
    from scipy.spatial.distance import jensenshannon

    all_cats = sorted(set(possible))
    target_vec = np.array([estimated_dist.get(c, 0) for c in all_cats])
    n = len(next(iter(imputed.values())))

    print(f"\n{'='*70}")
    print(f"  {question[:65]}...")
    print(f"{'='*70}")
    print(f"  Rows: {n}")

    # Distribution table: target | top-1 | allocated per model
    print(f"\n  {'Answer':<35} {'Target':>6}", end="")
    for name in imputed:
        print(f" {'Top1':>7} {'Alloc':>7}", end="")
    print()
    print(f"  {'─'*35} {'─'*6}", end="")
    for _ in imputed:
        print(f" {'─'*7} {'─'*7}", end="")
    print()

    # Compute top-1 distributions
    top1_vecs = {}
    for name, rankings in all_rankings.items():
        top1s = [r[0] if r else None for r in rankings]
        top1_counts = pd.Series(top1s).value_counts(normalize=True)
        top1_vecs[name] = np.array([top1_counts.get(c, 0) for c in all_cats])

    alloc_vecs = {}
    for name, preds in imputed.items():
        pred_counts = pd.Series(preds).value_counts(normalize=True)
        alloc_vecs[name] = np.array([pred_counts.get(c, 0) for c in all_cats])

    for cat in all_cats:
        t = estimated_dist.get(cat, 0)
        print(f"  {cat:<35} {t:5.1%}", end="")
        for name in imputed:
            t1 = pd.Series([r[0] for r in all_rankings[name] if r]).value_counts(normalize=True).get(cat, 0)
            a = pd.Series(imputed[name]).value_counts(normalize=True).get(cat, 0)
            print(f" {t1:6.1%} {a:6.1%}", end="")
        print()

    # Per-model metrics
    names = list(imputed.keys())
    print(f"\n  {'Model':<20} {'JS top1↔tgt':>12} {'JS alloc↔tgt':>13} {'Top1=Alloc':>11}")
    print(f"  {'─'*56}")

    for name in names:
        js_top1 = jensenshannon(target_vec, top1_vecs[name])
        js_alloc = jensenshannon(target_vec, alloc_vecs[name])
        rankings = all_rankings[name]
        allocated = imputed[name]
        same = sum(a == r[0] for a, r in zip(allocated, rankings) if r)
        same_pct = same / n
        print(f"  {name:<20} {js_top1:>11.4f} {js_alloc:>12.4f} {same_pct:>10.1%}")

    # Inter-model individual-level agreement (top-1 picks)
    if len(names) > 1:
        print(f"\n  Inter-model agreement (% same top-1 pick per respondent):")
        for i, n1 in enumerate(names):
            for n2 in names[i + 1:]:
                agree = sum(
                    r1[0] == r2[0]
                    for r1, r2 in zip(all_rankings[n1], all_rankings[n2])
                    if r1 and r2
                )
                pct = agree / n
                print(f"    {n1} vs {n2}: {pct:.1%}")


# ── Validation (test estimation pipeline on half-blanked questions) ──


def validate_question(
    df, question: str, possible: list[str], full: bool,
    gemini_flash, gpt, claude,
) -> dict:
    """Run estimation pipeline on known answers of a half-blanked question."""
    import pandas as pd

    estimated_dist, ref_weights = estimate_target_distribution(df, question, possible, SIMILAR_QUESTIONS_HALF)
    known_answers = df.loc[df[question].notna(), question].tolist()
    n_known = len(known_answers)
    target_counts = compute_target_counts_from_distribution(estimated_dist, n_known)

    # Build prompts for the known rows (to measure accuracy)
    blanked = _get_blanked_questions()
    if full:
        context_cols = [
            c for c in df.columns
            if c not in DEMO_COLS and c != question and c not in blanked and c != "Unique ID"
        ]
    else:
        context_cols = CONTEXT_COLS

    dist_lines = []
    for ans, pct in sorted(estimated_dist.items(), key=lambda x: -x[1]):
        if pct > 0:
            dist_lines.append(f'  {pct:.0%} answered "{ans}"')
    dist_text = "\n".join(dist_lines)

    row_indices = []
    prompts = []
    for idx, row in df.iterrows():
        if pd.isna(row[question]):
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

ESTIMATED DISTRIBUTION (from similar questions in this survey):
{dist_text}

QUESTION: {question}

POSSIBLE ANSWERS:
{json.dumps(possible)}

Rank ALL answers from most likely to least likely for this specific respondent."""
        prompts.append(prompt)

    # Actual known distribution
    known_dist = pd.Series(known_answers).value_counts(normalize=True).to_dict()

    print(f"\n[VALIDATE] {question[:60]}...")
    print(f"  Known answers: {n_known}, Target quotas (from estimation): {target_counts}")
    print(f"  Reference weights (cosine similarity):")
    for ref_col, w in ref_weights.items():
        print(f"    {w:.3f}  {ref_col[:80]}")
    print(f"  Estimated dist: { {k: f'{v:.0%}' for k, v in estimated_dist.items() if v > 0} }")
    print(f"  Actual dist:    { {k: f'{v:.0%}' for k, v in known_dist.items()} }")

    # JS divergence between estimated and actual distributions
    import numpy as np
    from scipy.spatial.distance import jensenshannon
    all_cats = sorted(set(possible))
    est_vec = np.array([estimated_dist.get(c, 0) for c in all_cats])
    actual_vec = np.array([known_dist.get(c, 0) for c in all_cats])
    js_est_vs_actual = jensenshannon(est_vec, actual_vec)
    print(f"  JS div (estimated vs actual): {js_est_vs_actual:.4f}")

    flash_future = gemini_flash.predict.spawn(prompts, possible)
    gpt_future = gpt.predict.spawn(prompts, possible)
    claude_future = claude.predict.spawn(prompts, possible)

    all_rankings = {
        "Gemini Flash": flash_future.get(),
        "GPT-4o-mini": gpt_future.get(),
        "Claude Opus": claude_future.get(),
    }

    print(f"\n  {'Model':<20} {'Top-1 Acc':>10} {'Allocated Acc':>14} {'Top-1 = Alloc':>14}")
    print(f"  {'─'*58}")

    for name, rankings in all_rankings.items():
        allocated = allocate_answers(rankings, target_counts)

        top1_correct = sum(
            r[0] == true for r, true in zip(rankings, known_answers) if r
        )
        top1_acc = top1_correct / n_known

        alloc_correct = sum(
            a == true for a, true in zip(allocated, known_answers)
        )
        alloc_acc = alloc_correct / n_known

        same = sum(
            a == r[0] for a, r in zip(allocated, rankings) if r
        )
        same_pct = same / n_known

        print(f"  {name:<20} {top1_acc:>9.1%} {alloc_acc:>13.1%} {same_pct:>13.1%}")

    # Inter-model top-1 agreement
    names = list(all_rankings.keys())
    print(f"\n  Individual-level agreement (% same top-1 pick):")
    for i, n1 in enumerate(names):
        for n2 in names[i + 1:]:
            agree = sum(
                r1[0] == r2[0]
                for r1, r2 in zip(all_rankings[n1], all_rankings[n2])
                if r1 and r2
            )
            pct = agree / n_known
            print(f"    {n1} vs {n2}: {pct:.1%}")


# ── Entrypoint ──


@app.local_entrypoint()
def main(full: bool = False, validate: bool = False):
    import pandas as pd

    df = pd.read_csv(DATA_DIR / "data.csv")

    gemini_flash = GeminiFlash()
    gpt = GPT4oMini()
    claude = ClaudeOpus()

    if validate:
        with open(DATA_DIR / "questions_half.json") as f:
            half_questions = json.load(f)

        mode = "all opinion columns" if full else f"{len(CONTEXT_COLS)} hardcoded columns"
        print(f"Context mode: {mode}")
        print(f"\n*** VALIDATION MODE: testing estimation pipeline on half-blanked questions ***")
        print(f"Half-blanked questions: {len(half_questions)}")

        for q_info in half_questions:
            validate_question(
                df, q_info["question"], q_info["possible_answers"],
                full, gemini_flash, gpt, claude,
            )
        return

    with open(DATA_DIR / "questions_full.json") as f:
        full_questions = json.load(f)

    mode = "all opinion columns" if full else f"{len(CONTEXT_COLS)} hardcoded columns"
    print(f"Context mode: {mode}")
    print(f"Fully-blanked questions: {len(full_questions)}")

    all_results = {}

    for q_info in full_questions:
        question = q_info["question"]
        possible = q_info["possible_answers"]

        estimated_dist, ref_weights = estimate_target_distribution(df, question, possible)
        target_counts = compute_target_counts_from_distribution(estimated_dist, len(df))

        row_indices, prompts = build_prompts_for_question(
            df, question, possible, estimated_dist, full=full,
        )

        print(f"\n[LAUNCH] {question[:60]}... ({len(prompts)} to impute)")
        print(f"  Reference weights (cosine similarity):")
        for ref_col, w in ref_weights.items():
            print(f"    {w:.3f}  {ref_col[:80]}")
        print(f"  Estimated distribution: {estimated_dist}")
        print(f"  Target quotas: {target_counts}")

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

        imputed = {
            name: allocate_answers(rankings, target_counts)
            for name, rankings in all_rankings.items()
        }

        evaluate_full_imputation(question, estimated_dist, all_rankings, imputed, possible)
        all_results[question] = {"imputed": imputed, "row_indices": row_indices}

    # Save imputed values
    output = df.copy()
    for question, data in all_results.items():
        indices = data["row_indices"]
        for model_name, preds in data["imputed"].items():
            col_name = f"{question[:40]}... [{model_name}]"
            for idx, pred in zip(indices, preds):
                output.at[idx, col_name] = pred

    output.to_csv(RESULTS_DIR / "full_questions_imputed.csv", index=False)
    print(f"\n[SAVED] results/full_questions_imputed.csv")
