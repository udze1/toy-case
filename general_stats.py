"""General statistics and distributions for the survey dataset."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

DATA_DIR = Path(__file__).parent / "data"
RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)
df = pd.read_csv(DATA_DIR / "data.csv")

with open(DATA_DIR / "questions_half.json") as f:
    half_questions = [q["question"] for q in json.load(f)]
with open(DATA_DIR / "questions_full.json") as f:
    full_questions = [q["question"] for q in json.load(f)]

blanked_questions = set(half_questions + full_questions)

# Identify demographic vs opinion columns
DEMOGRAPHIC_COLS = [
    "Unique ID",
    "Citizenship",
    "Combining ideology and party identification",
    "Marital status",
    "Race-Ethnicity",
    "Birthplace",
    "Ideology",
    "Education level category 2",
    "Gender",
    "Age category",
    "Family income",
    "Religion",
    "Do you use TikTok?",
]

# ── 1. Demographics overview ──

demo_cols_present = [c for c in DEMOGRAPHIC_COLS if c in df.columns and c != "Unique ID"]

fig, axes = plt.subplots(3, 4, figsize=(22, 14))
fig.suptitle("Demographic Distributions (n=100)", fontsize=16, fontweight="bold")
axes = axes.flatten()

for i, col in enumerate(demo_cols_present):
    if i >= len(axes):
        break
    ax = axes[i]
    counts = df[col].value_counts()
    # Shorten labels
    labels = [str(v)[:25] for v in counts.index]
    bars = ax.barh(labels, counts.values, color="steelblue", edgecolor="white")
    ax.set_title(col[:40], fontsize=9, fontweight="bold")
    ax.tick_params(axis="y", labelsize=7)
    ax.invert_yaxis()
    # Add count labels
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                str(val), va="center", fontsize=7)

# Hide unused axes
for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

plt.tight_layout()
plt.savefig(RESULTS_DIR / "demographics.png", dpi=150, bbox_inches="tight")
plt.close()
print("[SAVED] results/demographics.png")


# ── 2. Opinion questions: find most extreme distributions ──

opinion_cols = [c for c in df.columns if c not in DEMOGRAPHIC_COLS and c not in blanked_questions]

# Compute entropy (low entropy = extreme/skewed distribution)
entropies = {}
for col in opinion_cols:
    counts = df[col].value_counts(normalize=True)
    # Shannon entropy
    entropy = -(counts * np.log2(counts.clip(1e-10))).sum()
    max_entropy = np.log2(len(counts))
    normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0
    entropies[col] = {
        "entropy": entropy,
        "normalized": normalized_entropy,
        "top_answer": counts.index[0],
        "top_pct": counts.values[0],
        "n_categories": len(counts),
    }

entropy_df = pd.DataFrame(entropies).T.sort_values("normalized")

print("\n" + "=" * 70)
print("TOP 10 MOST SKEWED opinion distributions (lowest entropy)")
print("=" * 70)
for _, row in entropy_df.head(10).iterrows():
    print(f"  [{row['normalized']:.2f}] {row.name[:65]}")
    print(f"         → {row['top_pct']:.0%} say \"{row['top_answer']}\"")

print("\n" + "=" * 70)
print("TOP 10 MOST UNIFORM opinion distributions (highest entropy)")
print("=" * 70)
for _, row in entropy_df.tail(10).iterrows():
    print(f"  [{row['normalized']:.2f}] {row.name[:65]}")
    print(f"         → {row['top_pct']:.0%} say \"{row['top_answer']}\"")

# ── 3. Plot the 5 most skewed + 5 most uniform ──

extreme_cols = list(entropy_df.head(5).index) + list(entropy_df.tail(5).index)

fig, axes = plt.subplots(2, 5, figsize=(24, 10))
fig.suptitle("Most Skewed (top) vs Most Uniform (bottom) Opinion Distributions", fontsize=14, fontweight="bold")

for i, col in enumerate(extreme_cols):
    ax = axes[i // 5, i % 5]
    counts = df[col].value_counts()
    labels = [str(v)[:30] for v in counts.index]
    colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(counts)))
    ax.barh(labels, counts.values, color=colors, edgecolor="white")
    ax.set_title(col[:35] + "...", fontsize=8, fontweight="bold")
    ax.tick_params(axis="y", labelsize=6)
    ax.invert_yaxis()
    for bar, val in zip(ax.patches, counts.values):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                f"{val}%", va="center", fontsize=6)

plt.tight_layout()
plt.savefig(RESULTS_DIR / "distributions_extreme.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n[SAVED] results/distributions_extreme.png")


# ── 4. Half-blanked questions: show known 50% distribution ──

half_cols = [c for c in df.columns if c in half_questions]

if half_cols:
    fig, axes = plt.subplots(1, len(half_cols), figsize=(7 * len(half_cols), 5))
    if len(half_cols) == 1:
        axes = [axes]
    fig.suptitle("Half-Blanked Questions — Distribution of Known 50%", fontsize=13, fontweight="bold")

    for i, col in enumerate(half_cols):
        ax = axes[i]
        counts = df[col].dropna().value_counts(normalize=True)
        labels = [str(v)[:30] for v in counts.index]
        ax.barh(labels, counts.values * 100, color="coral", edgecolor="white")
        ax.set_title(col[:50] + "...", fontsize=9, fontweight="bold")
        ax.set_xlabel("% of known answers")
        ax.tick_params(axis="y", labelsize=7)
        ax.invert_yaxis()
        for bar, val in zip(ax.patches, counts.values):
            ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                    f"{val:.0%}", va="center", fontsize=7)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "half_blanked_distributions.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[SAVED] results/half_blanked_distributions.png")


# ── 5. Summary stats ──

print("\n" + "=" * 70)
print("DATASET SUMMARY")
print("=" * 70)
print(f"  Respondents:           {len(df)}")
print(f"  Total columns:         {len(df.columns)}")
print(f"  Demographic columns:   {len(demo_cols_present)}")
print(f"  Opinion columns:       {len(opinion_cols)}")
print(f"  Half-blanked (50%):    {len(half_cols)} questions")
print(f"  Fully-blanked (100%):  {len(full_questions)} questions")
print(f"  Fully populated:       {sum(df[c].isna().sum() == 0 for c in df.columns)}")
