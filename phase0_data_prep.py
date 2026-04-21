"""
Phase 0 — Data Preparation & Shared Config
==========================================
Run this first. Cleans the AllRecipes CSV, defines the 5 benchmark queries,
and initialises the results log that all three RAG methods will write to.

Usage:
    python phase0_data_prep.py --csv data/allrecipes.csv
"""

import argparse
import json
import os
import pandas as pd
from pathlib import Path
from datetime import datetime

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR    = Path("data")
RESULTS_DIR = Path("results")
GRAPHS_DIR  = Path("graphs")

for d in [DATA_DIR, RESULTS_DIR, GRAPHS_DIR]:
    d.mkdir(exist_ok=True)

CLEAN_CSV   = DATA_DIR / "recipes_clean.csv"
LOGS_FILE   = RESULTS_DIR / "logs.json"

# ── Benchmark queries (shared across ALL methods — do not change order) ────────
BENCHMARK_QUERIES = [
    {
        "id": "Q1",
        "type": "exact_keyword",
        "query": "Show me chicken soup recipes",
        "description": "Simple keyword retrieval — tests basic recall",
    },
    {
        "id": "Q2",
        "type": "constraint_based",
        "query": "Give me recipes that take under 30 minutes and have fewer than 6 ingredients",
        "description": "Structured constraint — tests filtering logic",
    },
    {
        "id": "Q3",
        "type": "semantic_vague",
        "query": "I want something warm and comforting for a rainy evening",
        "description": "Vague semantic intent — tests fuzzy matching",
    },
    {
        "id": "Q4",
        "type": "multi_hop_relational",
        "query": "What ingredients appear in both Italian and Asian recipes in this collection?",
        "description": "Cross-entity reasoning — tests relational retrieval",
    },
    {
        "id": "Q5",
        "type": "aggregation",
        "query": "What are the most common cooking techniques used in dessert recipes?",
        "description": "Aggregation over the corpus — tests synthesis",
    },
]

# ── Expected CSV columns (adjust if yours differ) ─────────────────────────────
COLUMN_MAP = {
    # raw name in your CSV  →  canonical name used throughout the project
    "title":         "name",
    "recipe_name":   "name",
    "name":          "name",
    "ingredients":   "ingredients",
    "directions":    "instructions",
    "instructions":  "instructions",
    "steps":         "instructions",
    "categories":    "tags",
    "tags":          "tags",
    "cuisine_path":  "tags",        # AllRecipes uses cuisine_path e.g. "/Desserts/Fruit"
    "cuisine":       "cuisine",
    "prep_time":     "prep_time",
    "cook_time":     "cook_time",
    "total_time":    "total_time",
    "servings":      "servings",
    "calories":      "calories",
    "nutrition":     "nutrition_raw",   # raw string e.g. "Total Fat 18g ..."
    "rating":        "rating",
    "review_count":  "review_count",
}

REQUIRED_COLS = {"name", "ingredients", "instructions"}


def load_and_clean(csv_path: str) -> pd.DataFrame:
    print(f"Loading {csv_path} ...")
    df = pd.read_csv(csv_path)
    print(f"  Raw shape: {df.shape}")

    # Normalise column names to lowercase
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # Rename to canonical names
    rename = {k: v for k, v in COLUMN_MAP.items() if k in df.columns}
    df = df.rename(columns=rename)

    # Keep only columns that exist after renaming
    keep = [c for c in set(COLUMN_MAP.values()) if c in df.columns]
    df = df[keep]

    # Validate required columns are present
    missing = REQUIRED_COLS - set(df.columns)
    if missing:
        raise ValueError(
            f"CSV is missing required columns after mapping: {missing}\n"
            f"Available columns: {list(df.columns)}\n"
            f"Update COLUMN_MAP in phase0_data_prep.py to match your CSV."
        )

    # Drop rows missing critical fields
    before = len(df)
    df = df.dropna(subset=["name", "ingredients"])
    print(f"  Dropped {before - len(df)} rows with missing name/ingredients")

    # Clean text fields
    for col in ["name", "ingredients", "instructions", "tags"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    # Parse time strings → numeric minutes
    # Handles: "30 mins", "1 hrs", "1 hrs 30 mins", "1 hr 15 mins", plain "45"
    def parse_time_to_minutes(val) -> float:
        import re
        if pd.isna(val):
            return float("nan")
        s = str(val).strip().lower()
        try:                          # already a plain number
            return float(s)
        except ValueError:
            pass
        hours   = re.search(r"(\d+)\s*hr", s)
        minutes = re.search(r"(\d+)\s*min", s)
        total   = 0
        if hours:
            total += int(hours.group(1)) * 60
        if minutes:
            total += int(minutes.group(1))
        return float(total) if total > 0 else float("nan")

    for col in ["prep_time", "cook_time", "total_time"]:
        if col in df.columns:
            df[col] = df[col].apply(parse_time_to_minutes)

    # Note: this dataset's nutrition field contains macros (fat, carbs, protein)
    # but no total calorie count — so calories column will not be populated.
    # Graph 1 Panel 4 falls back to recipe rating distribution instead.
    if "nutrition_raw" in df.columns and "calories" not in df.columns:
        df["calories"] = float("nan")  # placeholder so downstream code doesn't break

    # Reset index
    # Drop duplicate recipes (same name scraped multiple times)
    before = len(df)
    df = df.drop_duplicates(subset=["name"], keep="first")
    print(f"  Dropped {before - len(df)} duplicate recipe names")

    # Reset index
    df = df.reset_index(drop=True)
    df["recipe_id"] = df.index  # stable integer id used by all pipelines

    print(f"  Clean shape: {df.shape}")
    print(f"  Columns: {list(df.columns)}")
    return df


def save_clean(df: pd.DataFrame):
    df.to_csv(CLEAN_CSV, index=False)
    print(f"Saved cleaned CSV → {CLEAN_CSV}")


def init_logs():
    """Create or reset the results log file."""
    if LOGS_FILE.exists():
        print(f"Logs file already exists at {LOGS_FILE} — leaving intact.")
        return
    log_data = {
        "created_at": datetime.utcnow().isoformat(),
        "benchmark_queries": BENCHMARK_QUERIES,
        "runs": [],
    }
    LOGS_FILE.write_text(json.dumps(log_data, indent=2))
    print(f"Initialised logs → {LOGS_FILE}")


def append_result(method: str, query_id: str, answer: str,
                  latency_s: float, prompt_tokens: int, completion_tokens: int,
                  extra: dict = None):
    """
    Called by each RAG method after answering a query.
    Thread-safe for sequential runs (not concurrent).
    """
    data = json.loads(LOGS_FILE.read_text())
    entry = {
        "method":            method,
        "query_id":          query_id,
        "answer":            answer,
        "latency_s":         round(latency_s, 3),
        "prompt_tokens":     prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens":      prompt_tokens + completion_tokens,
        "timestamp":         datetime.utcnow().isoformat(),
    }
    if extra:
        entry.update(extra)
    data["runs"].append(entry)
    LOGS_FILE.write_text(json.dumps(data, indent=2))


def print_dataset_summary(df: pd.DataFrame):
    print("\n── Dataset Summary ──────────────────────────────")
    print(f"  Total recipes     : {len(df)}")
    if "tags" in df.columns:
        raw    = df["tags"].dropna().astype(str)
        sample = raw.iloc[0] if len(raw) > 0 else ""
        sep    = "/" if "/" in sample else ","
        tag_counts = raw.str.split(sep).explode().str.strip().str.strip("/")
        tag_counts = tag_counts[tag_counts.str.len() > 1]
        print(f"  Unique categories : {tag_counts.nunique()}")
    if "total_time" in df.columns:
        valid = df["total_time"].dropna()
        if len(valid) > 0:
            print(f"  Avg total time    : {valid.mean():.0f} min")
            print(f"  % under 30 min    : {(valid < 30).mean()*100:.1f}%")
        else:
            print(f"  Total time        : column present but values could not be parsed")
    if "calories" in df.columns:
        valid = df["calories"].dropna()
        if len(valid) > 0:
            print(f"  Avg calories      : {valid.mean():.0f}")
    print("─────────────────────────────────────────────────\n")


# ── EDA Graph (Graph 1) ────────────────────────────────────────────────────────
def generate_eda_graph(df: pd.DataFrame):
    """
    Graph 1 — Dataset overview: 4-panel EDA figure saved to graphs/graph1_eda.png
    Panels: tag distribution, cook time histogram, calories distribution,
            ingredient count distribution.
    """
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    import numpy as np

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("AllRecipes Dataset — Exploratory Overview", fontsize=14, fontweight="bold", y=1.01)
    palette = ["#2563EB", "#7C3AED", "#DC2626", "#059669"]

    # ── Panel 1: Top 15 cuisine categories (from cuisine_path or tags) ──
    ax = axes[0, 0]
    if "tags" in df.columns:
        raw = df["tags"].dropna().astype(str)
        # cuisine_path format: "/Desserts/Fruits/Pies" → split on "/"
        # tags format: "Italian, Pasta" → split on ","
        sample = raw.iloc[0]
        sep = "/" if "/" in sample else ","
        tags = raw.str.split(sep).explode().str.strip().str.strip("/")
        tags = tags[tags.str.len() > 1]
        top_tags = tags.value_counts().head(15)
        ax.barh(top_tags.index[::-1], top_tags.values[::-1], color=palette[0], alpha=0.85)
        ax.set_title("Top 15 Cuisine / Category Tags", fontweight="bold")
        ax.set_xlabel("Count")
        ax.spines[["top", "right"]].set_visible(False)
    else:
        ax.text(0.5, 0.5, "No tags column found", ha="center", va="center")
        ax.set_title("Recipe Tags")

    # ── Panel 2: Cook time histogram ──
    ax = axes[0, 1]
    if "total_time" in df.columns:
        times = df["total_time"].dropna()
        times = times[times <= 180]  # cap at 3 hours for readability
        ax.hist(times, bins=30, color=palette[1], alpha=0.85, edgecolor="white", linewidth=0.5)
        ax.axvline(30, color="#DC2626", linestyle="--", linewidth=1.2, label="30 min")
        ax.axvline(60, color="#F59E0B", linestyle="--", linewidth=1.2, label="60 min")
        ax.set_title("Cook Time Distribution (≤180 min)", fontweight="bold")
        ax.set_xlabel("Minutes")
        ax.set_ylabel("Count")
        ax.legend(fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    else:
        ax.text(0.5, 0.5, "No time column found", ha="center", va="center")
        ax.set_title("Cook Time")

    # ── Panel 3: Ingredient count per recipe ──
    ax = axes[1, 0]
    if "ingredients" in df.columns:
        # Estimate ingredient count by splitting on commas or newlines
        ing_counts = df["ingredients"].str.split(r"[,\n]").apply(
            lambda x: len([i for i in x if len(i.strip()) > 2]) if isinstance(x, list) else 0
        )
        ing_counts = ing_counts[ing_counts > 0]
        ax.hist(ing_counts, bins=range(1, 30), color=palette[2], alpha=0.85,
                edgecolor="white", linewidth=0.5)
        ax.axvline(ing_counts.median(), color="#1E40AF", linestyle="--",
                   linewidth=1.2, label=f"Median: {ing_counts.median():.0f}")
        ax.set_title("Ingredients per Recipe", fontweight="bold")
        ax.set_xlabel("Number of ingredients")
        ax.set_ylabel("Count")
        ax.legend(fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    else:
        ax.text(0.5, 0.5, "No 'ingredients' column", ha="center", va="center")

    # ── Panel 4: Calories OR Rating distribution ──
    ax = axes[1, 1]
    cal_data = df["calories"].dropna() if "calories" in df.columns else pd.Series([], dtype=float)
    cal_data = cal_data[(cal_data > 0) & (cal_data < 2000)]

    if len(cal_data) > 10:
        ax.hist(cal_data, bins=30, color=palette[3], alpha=0.85, edgecolor="white", linewidth=0.5)
        ax.axvline(cal_data.median(), color="#7C3AED", linestyle="--",
                   linewidth=1.2, label=f"Median: {cal_data.median():.0f} kcal")
        ax.set_title("Calorie Distribution (< 2000 kcal)", fontweight="bold")
        ax.set_xlabel("Calories")
        ax.set_ylabel("Count")
        ax.legend(fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    elif "rating" in df.columns:
        # Fallback: show rating distribution — useful context for the article
        ratings = df["rating"].dropna()
        ratings = ratings[(ratings >= 1) & (ratings <= 5)]
        ax.hist(ratings, bins=20, color=palette[3], alpha=0.85, edgecolor="white", linewidth=0.5)
        ax.axvline(ratings.median(), color="#7C3AED", linestyle="--",
                   linewidth=1.2, label=f"Median: {ratings.median():.1f}")
        ax.set_title("Recipe Rating Distribution", fontweight="bold")
        ax.set_xlabel("Rating (out of 5)")
        ax.set_ylabel("Count")
        ax.legend(fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    else:
        ax.text(0.5, 0.5, "No calories or rating data", ha="center", va="center",
                transform=ax.transAxes, color="#9CA3AF")
        ax.set_title("Calories / Rating")

    plt.tight_layout()
    out = GRAPHS_DIR / "graph1_eda.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {out}")


# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/allrecipes.csv",
                        help="Path to the raw AllRecipes CSV")
    args = parser.parse_args()

    df = load_and_clean(args.csv)
    save_clean(df)
    init_logs()
    print_dataset_summary(df)
    generate_eda_graph(df)
    print("\nPhase 0 complete. Run phase1_vector_rag.py next.")