"""
Phase 1 — Vector RAG
=====================
Embeds recipes using OpenAI text-embedding-3-small, builds a FAISS index,
retrieves top-k chunks per query, and answers with GPT-4o-mini.

Also generates Graph 2: chunk strategy comparison (retrieval score vs chunk type).

Usage:
    python phase1_vector_rag.py
    python phase1_vector_rag.py --subset 200   # cheaper dev run
"""

import argparse
import json
import os
import time
import numpy as np
import pandas as pd
import faiss
from pathlib import Path
from openai import OpenAI

# Import shared config
import sys

from dotenv import load_dotenv
load_dotenv()

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
sys.path.insert(0, str(Path(__file__).parent))
from phase0_data_prep import (
    BENCHMARK_QUERIES, CLEAN_CSV, GRAPHS_DIR, LOGS_FILE, append_result
)

# ── Config ─────────────────────────────────────────────────────────────────────
EMBED_MODEL    = "text-embedding-3-small"
LLM_MODEL      = "gpt-4o-mini"
TOP_K          = 5
CHUNK_STRATEGY = "full"   # options: "full" | "split"
METHOD_NAME    = "vector_rag"

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])


# ── Chunking strategies ────────────────────────────────────────────────────────
def chunk_full(row: pd.Series) -> str:
    """Single chunk: all recipe fields concatenated."""
    parts = [f"Recipe: {row['name']}"]
    if "tags" in row and pd.notna(row.get("tags")):
        parts.append(f"Tags: {row['tags']}")
    if "total_time" in row and pd.notna(row.get("total_time")):
        parts.append(f"Total time: {int(row['total_time'])} minutes")
    if "calories" in row and pd.notna(row.get("calories")):
        parts.append(f"Calories: {int(row['calories'])}")
    parts.append(f"Ingredients: {row['ingredients']}")
    if "instructions" in row and pd.notna(row.get("instructions")):
        instr = str(row["instructions"])[:800]  # cap length
        parts.append(f"Instructions: {instr}")
    return "\n".join(parts)


def chunk_split(row: pd.Series) -> list[str]:
    """Two chunks per recipe: metadata+ingredients / instructions."""
    meta = chunk_full(row)
    # Instruction chunk separately for recipes with long steps
    instr_chunk = f"Recipe: {row['name']}\nInstructions: {row.get('instructions', '')}"
    return [meta, instr_chunk]


def build_chunks(df: pd.DataFrame, strategy: str = "full") -> tuple[list[str], list[int]]:
    """
    Returns:
        chunks    — list of text strings to embed
        chunk_ids — parallel list of recipe_id for each chunk
    """
    chunks, chunk_ids = [], []
    for _, row in df.iterrows():
        if strategy == "split":
            for c in chunk_split(row):
                chunks.append(c)
                chunk_ids.append(int(row["recipe_id"]))
        else:
            chunks.append(chunk_full(row))
            chunk_ids.append(int(row["recipe_id"]))
    return chunks, chunk_ids


# ── Embedding ──────────────────────────────────────────────────────────────────
def embed_texts(texts: list[str], batch_size: int = 100) -> np.ndarray:
    """Embed texts in batches; returns (N, dim) float32 array."""
    all_embeddings = []
    total = len(texts)
    for i in range(0, total, batch_size):
        batch = texts[i : i + batch_size]
        response = client.embeddings.create(model=EMBED_MODEL, input=batch)
        vecs = [item.embedding for item in response.data]
        all_embeddings.extend(vecs)
        print(f"  Embedded {min(i + batch_size, total)}/{total}", end="\r")
    print()
    return np.array(all_embeddings, dtype="float32")


# ── FAISS index ────────────────────────────────────────────────────────────────
def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """Inner-product index (cosine similarity after L2 normalisation)."""
    faiss.normalize_L2(embeddings)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    print(f"FAISS index built: {index.ntotal} vectors, dim={dim}")
    return index


def retrieve(query: str, index: faiss.IndexFlatIP,
             chunks: list[str], chunk_ids: list[int],
             df: pd.DataFrame, top_k: int = TOP_K):
    """Embed query and return top-k (chunk_text, recipe_id, score) tuples."""
    q_vec = np.array(
        client.embeddings.create(model=EMBED_MODEL, input=[query]).data[0].embedding,
        dtype="float32"
    ).reshape(1, -1)
    faiss.normalize_L2(q_vec)
    scores, indices = index.search(q_vec, top_k)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        results.append({
            "chunk":     chunks[idx],
            "recipe_id": chunk_ids[idx],
            "score":     float(score),
        })
    return results


# ── LLM answer ─────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a helpful recipe assistant. Answer the user's question
based ONLY on the recipe context provided. Be specific and mention recipe names.
If the context doesn't contain enough information, say so clearly."""

def answer_query(query: str, retrieved: list[dict]) -> tuple[str, int, int]:
    """
    Returns (answer_text, prompt_tokens, completion_tokens).
    """
    context = "\n\n---\n\n".join(r["chunk"] for r in retrieved)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": f"Context:\n{context}\n\nQuestion: {query}"},
    ]
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        temperature=0,
        max_tokens=512,
    )
    answer = response.choices[0].message.content
    return answer, response.usage.prompt_tokens, response.usage.completion_tokens


# ── Run benchmark ──────────────────────────────────────────────────────────────
def run_benchmark(index, chunks, chunk_ids, df):
    print("\n── Running benchmark queries ─────────────────────")
    for q in BENCHMARK_QUERIES:
        print(f"\n[{q['id']}] {q['query']}")
        t0 = time.time()
        retrieved = retrieve(q["query"], index, chunks, chunk_ids, df)
        answer, pt, ct = answer_query(q["query"], retrieved)
        latency = time.time() - t0

        print(f"  Latency : {latency:.2f}s  |  tokens: {pt+ct} (prompt={pt}, comp={ct})")
        print(f"  Answer  : {answer[:200]}...")

        append_result(
            method=METHOD_NAME,
            query_id=q["id"],
            answer=answer,
            latency_s=latency,
            prompt_tokens=pt,
            completion_tokens=ct,
            extra={
                "top_k": TOP_K,
                "chunk_strategy": CHUNK_STRATEGY,
                "top_scores": [r["score"] for r in retrieved],
            }
        )
    print("\nBenchmark complete. Results appended to logs.json")


# ── Graph 2: Chunk strategy comparison ────────────────────────────────────────
def generate_chunk_comparison_graph(df: pd.DataFrame):
    """
    Graph 2 — Bar chart comparing avg top-1 retrieval score for 'full' vs 'split'
    chunking strategy across all 5 benchmark queries.

    This requires embedding both chunk sets, which costs tokens.
    We run a lightweight version: sample 200 recipes max.
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    print("\nGenerating Graph 2: chunk strategy comparison ...")
    sample = df.head(200)
    strategies = ["full", "split"]
    results = {s: [] for s in strategies}

    for strat in strategies:
        print(f"  Building index for strategy='{strat}' ...")
        c, cids = build_chunks(sample, strategy=strat)
        embs = embed_texts(c)
        idx  = build_faiss_index(embs)

        for q in BENCHMARK_QUERIES:
            retrieved = retrieve(q["query"], idx, c, cids, sample, top_k=1)
            results[strat].append(retrieved[0]["score"])

    # ── Plot ──
    query_labels = [q["id"] for q in BENCHMARK_QUERIES]
    x = np.arange(len(query_labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    bars1 = ax.bar(x - width/2, results["full"],  width, label="Full chunk",
                   color="#2563EB", alpha=0.85)
    bars2 = ax.bar(x + width/2, results["split"], width, label="Split chunk",
                   color="#7C3AED", alpha=0.85)

    ax.set_title("Graph 2 — Chunk Strategy: Top-1 Retrieval Score per Query",
                 fontweight="bold")
    ax.set_ylabel("Cosine similarity score")
    ax.set_xticks(x)
    ax.set_xticklabels(query_labels)
    ax.set_ylim(0, 1)
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)

    # Annotate bars
    for bar in [*bars1, *bars2]:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                f"{h:.2f}", ha="center", va="bottom", fontsize=9)

    # Add query type annotations below x-axis
    type_labels = [q["type"].replace("_", " ") for q in BENCHMARK_QUERIES]
    for i, lbl in enumerate(type_labels):
        ax.text(i, -0.08, lbl, ha="center", va="top", fontsize=8,
                color="#6B7280", transform=ax.get_xaxis_transform())

    plt.tight_layout()
    out = GRAPHS_DIR / "graph2_chunk_strategy.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {out}")


# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", type=int, default=None,
                        help="Limit to N recipes (for dev/testing)")
    parser.add_argument("--skip-graph2", action="store_true",
                        help="Skip Graph 2 generation (saves ~200 embedding calls)")
    args = parser.parse_args()

    if not CLEAN_CSV.exists():
        raise FileNotFoundError("Run phase0_data_prep.py first.")
    if not LOGS_FILE.exists():
        raise FileNotFoundError("Run phase0_data_prep.py first (logs not initialised).")

    df = pd.read_csv(CLEAN_CSV)
    if args.subset:
        df = df.head(args.subset)
        print(f"Using subset of {len(df)} recipes")

    print(f"\nBuilding chunks (strategy='{CHUNK_STRATEGY}') ...")
    chunks, chunk_ids = build_chunks(df, strategy=CHUNK_STRATEGY)
    print(f"  {len(chunks)} chunks from {len(df)} recipes")

    print("\nEmbedding chunks ...")
    embeddings = embed_texts(chunks)

    print("\nBuilding FAISS index ...")
    index = build_faiss_index(embeddings)

    run_benchmark(index, chunks, chunk_ids, df)

    if not args.skip_graph2:
        generate_chunk_comparison_graph(df)

    print("\nPhase 1 complete. Run phase2_vectorless_rag.py next.")