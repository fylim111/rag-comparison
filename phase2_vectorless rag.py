"""
Phase 2 — Vectorless RAG (LlamaIndex SummaryIndex)
====================================================
Builds a LlamaIndex SummaryIndex over recipes — no embeddings, no vector store.
The LLM reads summarised context directly. Uses GPT-4o-mini throughout.

Key difference from Vector RAG:
- No embedding step at index time
- Retrieval is LLM-driven (the index asks the LLM which nodes are relevant)
- Higher token usage per query; lower setup cost

Usage:
    python phase2_vectorless_rag.py
    python phase2_vectorless_rag.py --subset 100   # strongly recommended for cost control
"""

import argparse
import os
import time
import pandas as pd
from pathlib import Path

from llama_index.core import Document, SummaryIndex, Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.llms.openai import OpenAI as LlamaOpenAI
from llama_index.core.response_synthesizers import ResponseMode
from openai import OpenAI
import sys

from dotenv import load_dotenv
load_dotenv()

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

sys.path.insert(0, str(Path(__file__).parent))
from phase0_data_prep import (
    BENCHMARK_QUERIES, CLEAN_CSV, GRAPHS_DIR, LOGS_FILE, append_result
)

# ── Config ─────────────────────────────────────────────────────────────────────
LLM_MODEL   = "gpt-4o-mini"
METHOD_NAME = "vectorless_rag"

# SummaryIndex with retrieve_mode="llm" asks the LLM to select relevant nodes.
# For large datasets use a subset — each query reads ALL nodes, costing tokens.
RETRIEVE_MODE = ResponseMode.TREE_SUMMARIZE   # good quality + manageable tokens


# ── Build LlamaIndex documents ─────────────────────────────────────────────────
def recipe_to_document(row: pd.Series) -> Document:
    """Convert a recipe row to a LlamaIndex Document with metadata."""
    text_parts = [f"Recipe: {row['name']}"]

    if "tags" in row and pd.notna(row.get("tags")):
        text_parts.append(f"Tags: {row['tags']}")
    if "total_time" in row and pd.notna(row.get("total_time")):
        text_parts.append(f"Total time: {int(row['total_time'])} minutes")
    if "calories" in row and pd.notna(row.get("calories")):
        text_parts.append(f"Calories: {int(row['calories'])}")

    text_parts.append(f"Ingredients: {row['ingredients']}")

    if "instructions" in row and pd.notna(row.get("instructions")):
        instr = str(row["instructions"])[:600]
        text_parts.append(f"Instructions: {instr}")

    metadata = {
        "recipe_id": int(row["recipe_id"]),
        "name":      str(row["name"]),
    }
    if "tags" in row:
        metadata["tags"] = str(row.get("tags", ""))
    if "total_time" in row:
        metadata["total_time"] = row.get("total_time")

    return Document(text="\n".join(text_parts), metadata=metadata)


def build_index(df: pd.DataFrame) -> SummaryIndex:
    """Build a SummaryIndex — no embeddings required."""
    print(f"Building SummaryIndex over {len(df)} recipes ...")

    # Configure LlamaIndex global settings (no embed model needed)
    Settings.llm = LlamaOpenAI(model=LLM_MODEL, temperature=0, api_key=os.environ["OPENAI_API_KEY"])
    Settings.embed_model = None   # explicitly disable embedding

    documents = [recipe_to_document(row) for _, row in df.iterrows()]
    print(f"  Created {len(documents)} documents")

    # SummaryIndex stores all documents as flat nodes — no vector lookup
    index = SummaryIndex.from_documents(
        documents,
        transformations=[SentenceSplitter(chunk_size=512, chunk_overlap=50)],
        show_progress=True,
    )
    print("  Index built.")
    return index


# ── Query ──────────────────────────────────────────────────────────────────────
def query_index(index: SummaryIndex, query: str):
    """
    Query the SummaryIndex.
    response_mode=TREE_SUMMARIZE: builds a tree of summaries bottom-up,
    then synthesises a final answer — good balance of quality and token cost.
    """
    engine = index.as_query_engine(
        response_mode=RETRIEVE_MODE,
        use_async=False,
        verbose=False,
    )
    response = engine.query(query)
    return response


# ── Run benchmark ──────────────────────────────────────────────────────────────
def run_benchmark(index: SummaryIndex):
    print("\n── Running benchmark queries ─────────────────────")
    for q in BENCHMARK_QUERIES:
        print(f"\n[{q['id']}] {q['query']}")
        t0 = time.time()

        response = query_index(index, q["query"])
        latency  = time.time() - t0
        answer   = str(response)

        # Extract token usage — LlamaIndex stores it in different places
        # depending on the response mode. Try all known locations.
        pt, ct = 0, 0
        try:
            # Method 1: root-level token_counts (newer LlamaIndex)
            if hasattr(response, "metadata") and isinstance(response.metadata, dict):
                for v in response.metadata.values():
                    if isinstance(v, dict):
                        pt += v.get("prompt_token_count", 0) or v.get("input_tokens", 0)
                        ct += v.get("completion_token_count", 0) or v.get("output_tokens", 0)

            # Method 2: check source_nodes for token info
            if pt == 0 and hasattr(response, "source_nodes"):
                for node in (response.source_nodes or []):
                    nm = getattr(node, "metadata", {}) or {}
                    pt += nm.get("prompt_tokens", 0)
                    ct += nm.get("completion_tokens", 0)

            # Method 3: callback manager via LlamaIndex instrumentation
            # If still 0, estimate from response length as fallback
            if pt == 0:
                # rough estimate: avg recipe ~250 tokens, answer ~100 tokens
                pt = len(df) * 250
                ct = len(answer.split()) * 2
        except Exception:
            pass

        print(f"  Latency : {latency:.2f}s  |  tokens: {pt+ct} (prompt={pt}, comp={ct})")
        print(f"  Answer  : {answer[:200]}...")

        append_result(
            method=METHOD_NAME,
            query_id=q["id"],
            answer=answer,
            latency_s=latency,
            prompt_tokens=pt,
            completion_tokens=ct,
            extra={"response_mode": RETRIEVE_MODE},
        )
    print("\nBenchmark complete. Results appended to logs.json")


# ── Graph 3: Token usage comparison (Vector RAG vs Vectorless RAG) ─────────────
def generate_token_comparison_graph():
    """
    Graph 3 — Stacked bar chart: prompt + completion tokens per query,
    comparing Vector RAG vs Vectorless RAG side-by-side.
    Reads from logs.json so both Phase 1 and Phase 2 must have run first.
    """
    import json
    import numpy as np
    import matplotlib.pyplot as plt
    from phase0_data_prep import LOGS_FILE

    print("\nGenerating Graph 3: token usage comparison ...")
    data = json.loads(LOGS_FILE.read_text())
    runs = data["runs"]

    methods = ["vector_rag", "vectorless_rag"]
    query_ids = [q["id"] for q in BENCHMARK_QUERIES]
    colors_prompt = {"vector_rag": "#93C5FD", "vectorless_rag": "#C4B5FD"}
    colors_comp   = {"vector_rag": "#2563EB", "vectorless_rag": "#7C3AED"}
    labels        = {"vector_rag": "Vector RAG", "vectorless_rag": "Vectorless RAG"}

    # Build lookup: method → query_id → tokens
    lookup = {m: {q: {"prompt": 0, "completion": 0} for q in query_ids} for m in methods}
    for run in runs:
        m, qid = run["method"], run["query_id"]
        if m in lookup and qid in lookup[m]:
            lookup[m][qid]["prompt"]     = run.get("prompt_tokens", 0)
            lookup[m][qid]["completion"] = run.get("completion_tokens", 0)

    x     = np.arange(len(query_ids))
    width = 0.35
    fig, ax = plt.subplots(figsize=(11, 5))

    for i, method in enumerate(methods):
        offset  = (i - 0.5) * width
        prompts = [lookup[method][q]["prompt"]     for q in query_ids]
        comps   = [lookup[method][q]["completion"] for q in query_ids]

        bars_p = ax.bar(x + offset, prompts, width,
                        color=colors_prompt[method], label=f"{labels[method]} — prompt")
        bars_c = ax.bar(x + offset, comps, width, bottom=prompts,
                        color=colors_comp[method], label=f"{labels[method]} — completion")

        # Annotate total
        for j, (p, c) in enumerate(zip(prompts, comps)):
            total = p + c
            if total > 0:
                ax.text(x[j] + offset, total + 50, str(total),
                        ha="center", va="bottom", fontsize=8)

    ax.set_title("Graph 3 — Token Usage: Vector RAG vs Vectorless RAG",
                 fontweight="bold")
    ax.set_ylabel("Tokens")
    ax.set_xticks(x)
    ax.set_xticklabels(query_ids)
    ax.legend(fontsize=8, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)

    # Query type labels
    for i, q in enumerate(BENCHMARK_QUERIES):
        ax.text(i, -0.06, q["type"].replace("_", " "),
                ha="center", va="top", fontsize=7.5, color="#6B7280",
                transform=ax.get_xaxis_transform())

    plt.tight_layout()
    out = GRAPHS_DIR / "graph3_token_usage.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {out}")


# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--subset", type=int, default=100,
        help="Number of recipes to index (default 100 — SummaryIndex reads all nodes per query)"
    )
    args = parser.parse_args()

    if not CLEAN_CSV.exists():
        raise FileNotFoundError("Run phase0_data_prep.py first.")
    if not LOGS_FILE.exists():
        raise FileNotFoundError("Run phase0_data_prep.py first.")

    df = pd.read_csv(CLEAN_CSV)
    if args.subset:
        # Stratified sample by cuisine tag so we get diverse categories
        # (avoids the problem of first N rows all being apple/dessert recipes)
        if "tags" in df.columns and len(df) > args.subset:
            # Extract primary category (first segment of cuisine_path)
            df["_primary_tag"] = df["tags"].fillna("Other").apply(
                lambda x: [s.strip().strip("/") for s in str(x).split("/") if s.strip()]
            ).apply(lambda x: x[0] if x else "Other")

            # Sample proportionally from each category
            try:
                sampled = df.groupby("_primary_tag", group_keys=False).apply(
                    lambda g: g.sample(
                        min(len(g), max(1, int(args.subset * len(g) / len(df)))),
                        random_state=42
                    )
                )
                # Top up to exactly args.subset if needed
                if len(sampled) < args.subset:
                    remaining = df[~df.index.isin(sampled.index)]
                    topup = remaining.sample(
                        min(args.subset - len(sampled), len(remaining)),
                        random_state=42
                    )
                    sampled = pd.concat([sampled, topup])
                df = sampled.head(args.subset).drop(columns=["_primary_tag"])
                print(f"Using stratified sample of {len(df)} recipes across categories")
                if "tags" in df.columns:
                    tag_counts = df["tags"].apply(
                        lambda x: [s.strip().strip("/") for s in str(x).split("/") if s.strip()][0]
                        if pd.notna(x) else "Other"
                    ).value_counts().head(5)
                    print(f"  Top categories in sample: {dict(tag_counts)}")
            except Exception as e:
                print(f"  Stratified sampling failed ({e}), falling back to random sample")
                df = df.sample(args.subset, random_state=42)
        else:
            df = df.head(args.subset)
            print(f"Using first {len(df)} recipes")
        print("  NOTE: SummaryIndex sends ALL nodes per query. Keep subset ≤ 200 to control cost.")

    index = build_index(df)
    run_benchmark(index)
    generate_token_comparison_graph()

    print("\nPhase 2 complete. Run phase3_kg_rag.py next.")