"""
Phase 3 — Knowledge Graph RAG
==============================
Extracts entities from recipes using GPT-4o-mini (structured JSON output),
builds a NetworkX graph, retrieves relevant subgraphs at query time,
serialises them into a prompt, and answers with GPT-4o-mini.

Also generates Graph 4: D3.js-ready graph exported as interactive HTML.

Entity types extracted:
    Ingredient, Technique, Cuisine, DietaryTag

Relationship types:
    USES_INGREDIENT, USES_TECHNIQUE, BELONGS_TO_CUISINE, HAS_DIETARY_TAG

Usage:
    python phase3_kg_rag.py
    python phase3_kg_rag.py --subset 150 --skip-extract  (if entities.json exists)
"""

import argparse
import json
import os
import time
import re
import numpy as np
import pandas as pd
import networkx as nx
from pathlib import Path
from openai import OpenAI
from collections import Counter

import sys
from dotenv import load_dotenv
load_dotenv()

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
sys.path.insert(0, str(Path(__file__).parent))
from phase0_data_prep import (
    BENCHMARK_QUERIES, CLEAN_CSV, GRAPHS_DIR, RESULTS_DIR, LOGS_FILE, append_result
)

# ── Config ─────────────────────────────────────────────────────────────────────
LLM_MODEL        = "gpt-4o-mini"
METHOD_NAME      = "kg_rag"
ENTITIES_CACHE   = RESULTS_DIR / "entities.json"
GRAPH_CACHE      = RESULTS_DIR / "graph_data.json"

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])


# ── Entity extraction ──────────────────────────────────────────────────────────
EXTRACTION_SYSTEM = """You are a culinary knowledge graph extractor.
Given a recipe, extract structured entities in JSON. Return ONLY valid JSON, no markdown.

Format:
{
  "ingredients": ["chicken breast", "garlic", ...],
  "techniques":  ["sauté", "simmer", ...],
  "cuisines":    ["Italian", "Asian", ...],
  "dietary_tags": ["vegetarian", "gluten-free", ...]
}

Rules:
- ingredients: normalised lowercase, no quantities (e.g. "olive oil" not "2 tbsp olive oil")
- techniques: cooking methods only (e.g. "bake", "fry", "fold")
- cuisines: origin cuisines, empty list if unclear
- dietary_tags: diet labels only, empty list if none apply
- Keep each list concise (max 10 items per field)"""


def extract_entities_for_recipe(recipe_text: str) -> dict:
    """Call GPT-4o-mini to extract entities from one recipe."""
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": EXTRACTION_SYSTEM},
            {"role": "user",   "content": recipe_text},
        ],
        temperature=0,
        max_tokens=300,
    )
    raw = response.choices[0].message.content.strip()
    # Strip markdown fences if present
    raw = re.sub(r"```json|```", "", raw).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"ingredients": [], "techniques": [], "cuisines": [], "dietary_tags": []}


def recipe_to_text(row: pd.Series) -> str:
    parts = [f"Name: {row['name']}"]
    parts.append(f"Ingredients: {row['ingredients']}")
    if "tags" in row and pd.notna(row.get("tags")):
        parts.append(f"Tags: {row['tags']}")
    if "instructions" in row and pd.notna(row.get("instructions")):
        parts.append(f"Instructions: {str(row['instructions'])[:400]}")
    return "\n".join(parts)


def extract_all_entities(df: pd.DataFrame) -> list[dict]:
    """
    Extract entities for all recipes, with caching.
    Returns list of {recipe_id, name, entities} dicts.
    """
    if ENTITIES_CACHE.exists():
        print(f"Loading cached entities from {ENTITIES_CACHE} ...")
        return json.loads(ENTITIES_CACHE.read_text())

    print(f"Extracting entities from {len(df)} recipes (this calls the LLM once per recipe) ...")
    all_entities = []
    for i, (_, row) in enumerate(df.iterrows()):
        text = recipe_to_text(row)
        entities = extract_entities_for_recipe(text)
        all_entities.append({
            "recipe_id": int(row["recipe_id"]),
            "name":      str(row["name"]),
            "entities":  entities,
        })
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(df)}", end="\r")

    print(f"\nExtraction complete: {len(all_entities)} recipes processed")
    ENTITIES_CACHE.write_text(json.dumps(all_entities, indent=2))
    print(f"Cached → {ENTITIES_CACHE}")
    return all_entities


# ── Graph construction ─────────────────────────────────────────────────────────
def build_graph(all_entities: list[dict]) -> nx.Graph:
    """
    Build a NetworkX graph.

    Node types:
        recipe      — each recipe is a node
        ingredient  — shared ingredient nodes
        technique   — cooking technique nodes
        cuisine     — cuisine nodes
        dietary_tag — dietary label nodes

    Edges connect recipes to their entity nodes.
    Shared entity nodes create implicit recipe-recipe connections.
    """
    G = nx.Graph()

    for rec in all_entities:
        rid   = f"recipe::{rec['recipe_id']}"
        rname = rec["name"]
        G.add_node(rid, type="recipe", label=rname, recipe_id=rec["recipe_id"])

        ents = rec["entities"]

        for ing in ents.get("ingredients", []):
            if not ing.strip():
                continue
            nid = f"ingredient::{ing.lower().strip()}"
            G.add_node(nid, type="ingredient", label=ing.lower().strip())
            G.add_edge(rid, nid, relation="USES_INGREDIENT")

        for tech in ents.get("techniques", []):
            if not tech.strip():
                continue
            nid = f"technique::{tech.lower().strip()}"
            G.add_node(nid, type="technique", label=tech.lower().strip())
            G.add_edge(rid, nid, relation="USES_TECHNIQUE")

        for cuisine in ents.get("cuisines", []):
            if not cuisine.strip():
                continue
            nid = f"cuisine::{cuisine.lower().strip()}"
            G.add_node(nid, type="cuisine", label=cuisine.lower().strip())
            G.add_edge(rid, nid, relation="BELONGS_TO_CUISINE")

        for tag in ents.get("dietary_tags", []):
            if not tag.strip():
                continue
            nid = f"dietary_tag::{tag.lower().strip()}"
            G.add_node(nid, type="dietary_tag", label=tag.lower().strip())
            G.add_edge(rid, nid, relation="HAS_DIETARY_TAG")

    print(f"Graph built: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    return G


# ── Subgraph retrieval ─────────────────────────────────────────────────────────

# Keywords that hint at entity types — used to steer subgraph extraction
ENTITY_TYPE_HINTS = {
    "ingredient": ["ingredient", "contain", "made with", "uses", "include"],
    "technique":  ["technique", "method", "cook", "bake", "fry", "preparation"],
    "cuisine":    ["italian", "asian", "japanese", "chinese", "mexican", "indian",
                   "french", "thai", "cuisine", "origin"],
    "dietary_tag":["vegetarian", "vegan", "gluten", "dairy", "keto", "healthy"],
}

def query_to_entity_hints(query: str) -> dict[str, list[str]]:
    """
    Simple keyword scan to find entity values mentioned in the query.
    Returns {entity_type: [matching_values]}.
    """
    query_lower = query.lower()
    hints = {}
    for etype, keywords in ENTITY_TYPE_HINTS.items():
        matches = [kw for kw in keywords if kw in query_lower]
        if matches:
            hints[etype] = matches
    return hints


def retrieve_subgraph(query: str, G: nx.Graph, max_recipes: int = 10) -> tuple[nx.Graph, list[str]]:
    """
    Find recipes and entity nodes relevant to the query.

    Strategy:
    1. Look for entity node labels matching query keywords
    2. Collect all recipes connected to those entity nodes
    3. Return subgraph of those recipes + their direct neighbours
    """
    query_lower = query.lower()
    query_tokens = set(re.findall(r"\b\w+\b", query_lower))

    # Score each non-recipe node by overlap with query tokens
    scores = {}
    for node, data in G.nodes(data=True):
        if data.get("type") == "recipe":
            continue
        label = data.get("label", "")
        label_tokens = set(re.findall(r"\b\w+\b", label.lower()))
        overlap = len(label_tokens & query_tokens)
        if overlap > 0:
            scores[node] = overlap

    if not scores:
        # Fallback: return the highest-degree recipe nodes (most connected = most general)
        recipe_nodes = [(n, G.degree(n)) for n, d in G.nodes(data=True) if d.get("type") == "recipe"]
        top_recipes  = sorted(recipe_nodes, key=lambda x: -x[1])[:max_recipes]
        seed_nodes   = [r[0] for r in top_recipes]
    else:
        # Get top entity nodes, then find their connected recipes
        top_entities = sorted(scores, key=lambda n: -scores[n])[:20]
        connected_recipes = []
        for ent_node in top_entities:
            for neighbor in G.neighbors(ent_node):
                if G.nodes[neighbor].get("type") == "recipe":
                    connected_recipes.append((neighbor, scores[ent_node]))
        # Rank recipes by total entity score
        recipe_scores = Counter()
        for r, s in connected_recipes:
            recipe_scores[r] += s
        seed_nodes = [r for r, _ in recipe_scores.most_common(max_recipes)]
        # Also keep the top entity nodes as context
        seed_nodes += top_entities[:10]

    # Build subgraph: seed nodes + their 1-hop neighbours
    nodes_to_include = set(seed_nodes)
    for n in seed_nodes:
        nodes_to_include.update(G.neighbors(n))

    subgraph = G.subgraph(nodes_to_include).copy()

    # Extract human-readable recipe names
    recipe_names = [
        G.nodes[n]["label"] for n in seed_nodes
        if G.nodes[n].get("type") == "recipe"
    ]
    return subgraph, recipe_names


def subgraph_to_context(subgraph: nx.Graph, max_chars: int = 3000) -> str:
    """
    Serialise a subgraph to a text description the LLM can reason over.
    Format: one line per recipe with its connected entities.
    """
    lines = []
    for node, data in subgraph.nodes(data=True):
        if data.get("type") != "recipe":
            continue
        recipe_label = data["label"]
        neighbours = []
        for neighbor in subgraph.neighbors(node):
            ndata    = subgraph.nodes[neighbor]
            ntype    = ndata.get("type", "")
            nlabel   = ndata.get("label", "")
            edge     = subgraph.edges[node, neighbor]
            relation = edge.get("relation", "RELATED_TO")
            neighbours.append(f"{relation}({nlabel})")
        line = f"- {recipe_label}: {', '.join(neighbours[:15])}"
        lines.append(line)
        if sum(len(l) for l in lines) > max_chars:
            break
    return "\n".join(lines)


# ── LLM answer ─────────────────────────────────────────────────────────────────
KG_SYSTEM_PROMPT = """You are a culinary assistant with access to a recipe knowledge graph.
The graph context shows recipes and their relationships (ingredients, techniques, cuisines, dietary tags).
Answer the user's question based on the graph context. Be specific, cite recipe names, and explain relationships.
For relational or aggregation questions, reason across multiple recipes in the context."""


def answer_from_graph(query: str, context: str) -> tuple[str, int, int]:
    messages = [
        {"role": "system", "content": KG_SYSTEM_PROMPT},
        {"role": "user",   "content": f"Graph context:\n{context}\n\nQuestion: {query}"},
    ]
    response = client.chat.completions.create(
        model=LLM_MODEL, messages=messages, temperature=0, max_tokens=512
    )
    answer = response.choices[0].message.content
    return answer, response.usage.prompt_tokens, response.usage.completion_tokens


# ── Run benchmark ──────────────────────────────────────────────────────────────
def run_benchmark(G: nx.Graph):
    print("\n── Running benchmark queries ─────────────────────")
    for q in BENCHMARK_QUERIES:
        print(f"\n[{q['id']}] {q['query']}")
        t0 = time.time()

        subgraph, recipe_names = retrieve_subgraph(q["query"], G)
        context = subgraph_to_context(subgraph)
        answer, pt, ct = answer_from_graph(q["query"], context)
        latency = time.time() - t0

        print(f"  Subgraph  : {subgraph.number_of_nodes()} nodes, {subgraph.number_of_edges()} edges")
        print(f"  Recipes   : {recipe_names[:3]} ...")
        print(f"  Latency   : {latency:.2f}s  |  tokens: {pt+ct}")
        print(f"  Answer    : {answer[:200]}...")

        append_result(
            method=METHOD_NAME,
            query_id=q["id"],
            answer=answer,
            latency_s=latency,
            prompt_tokens=pt,
            completion_tokens=ct,
            extra={
                "subgraph_nodes": subgraph.number_of_nodes(),
                "subgraph_edges": subgraph.number_of_edges(),
                "retrieved_recipes": recipe_names[:10],
            }
        )
    print("\nBenchmark complete. Results appended to logs.json")


# ── Graph 4: Export graph as D3.js interactive HTML ───────────────────────────
def export_graph_html(G: nx.Graph, max_nodes: int = 300):
    """
    Graph 4 — Interactive D3.js force-directed network graph.
    Dark background, glowing nodes, colour-coded by entity type.
    Exported as a standalone HTML file.
    """
    print("\nGenerating Graph 4: D3.js network graph ...")

    # Sample the graph for visualisation (keep most-connected nodes)
    if G.number_of_nodes() > max_nodes:
        top_nodes = sorted(G.degree, key=lambda x: -x[1])[:max_nodes]
        top_node_ids = {n for n, _ in top_nodes}
        subG = G.subgraph(top_node_ids).copy()
    else:
        subG = G

    # Build D3-compatible node and link lists
    node_id_map = {n: i for i, n in enumerate(subG.nodes())}
    type_colors = {
        "recipe":      "#60A5FA",   # blue
        "ingredient":  "#34D399",   # green
        "technique":   "#F59E0B",   # amber
        "cuisine":     "#F472B6",   # pink
        "dietary_tag": "#A78BFA",   # purple
    }
    nodes = []
    for n, data in subG.nodes(data=True):
        nodes.append({
            "id":    node_id_map[n],
            "label": data.get("label", n)[:30],
            "type":  data.get("type", "unknown"),
            "color": type_colors.get(data.get("type", ""), "#9CA3AF"),
            "degree": subG.degree(n),
        })

    links = []
    for u, v, data in subG.edges(data=True):
        links.append({
            "source":   node_id_map[u],
            "target":   node_id_map[v],
            "relation": data.get("relation", ""),
        })

    graph_json = json.dumps({"nodes": nodes, "links": links})

    # Legend data
    legend_items = [
        {"type": "Recipe",       "color": "#60A5FA"},
        {"type": "Ingredient",   "color": "#34D399"},
        {"type": "Technique",    "color": "#F59E0B"},
        {"type": "Cuisine",      "color": "#F472B6"},
        {"type": "Dietary tag",  "color": "#A78BFA"},
    ]
    legend_js = json.dumps(legend_items)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Recipe Knowledge Graph</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: #0f1117; color: #e5e7eb; font-family: 'Segoe UI', sans-serif; overflow: hidden; }}
  #header {{ position: absolute; top: 16px; left: 20px; z-index: 10; }}
  #header h1 {{ font-size: 16px; font-weight: 600; color: #f9fafb; letter-spacing: 0.02em; }}
  #header p  {{ font-size: 11px; color: #9ca3af; margin-top: 4px; }}
  #controls {{ position: absolute; top: 16px; right: 20px; z-index: 10; display: flex; flex-direction: column; gap: 8px; }}
  #legend {{ background: rgba(17,24,39,0.9); border: 1px solid #374151;
             border-radius: 8px; padding: 10px 14px; }}
  #legend h3  {{ font-size: 11px; font-weight: 600; color: #d1d5db; margin-bottom: 6px;
                 text-transform: uppercase; letter-spacing: 0.05em; }}
  .legend-row {{ display: flex; align-items: center; gap: 8px; margin-bottom: 4px;
                 font-size: 11px; color: #9ca3af; cursor: pointer; user-select: none; }}
  .legend-row:hover {{ color: #e5e7eb; }}
  .legend-row.muted {{ opacity: 0.35; }}
  .dot {{ width: 9px; height: 9px; border-radius: 50%; flex-shrink: 0; }}
  #search-box {{ background: rgba(17,24,39,0.9); border: 1px solid #374151;
                 border-radius: 8px; padding: 8px 12px; }}
  #search-box input {{ background: #1f2937; border: 1px solid #374151; border-radius: 4px;
                       color: #e5e7eb; font-size: 11px; padding: 4px 8px; width: 160px;
                       outline: none; }}
  #search-box input::placeholder {{ color: #6b7280; }}
  #search-box input:focus {{ border-color: #60A5FA; }}
  #tooltip {{ position: absolute; pointer-events: none; background: rgba(17,24,39,0.97);
              border: 1px solid #4b5563; border-radius: 6px; padding: 10px 14px;
              font-size: 12px; color: #e5e7eb; display: none; z-index: 20; max-width: 240px; }}
  #tooltip .t-name {{ font-weight: 600; margin-bottom: 3px; }}
  #tooltip .t-type {{ color: #9ca3af; font-size: 11px; margin-bottom: 4px; }}
  #tooltip .t-conn {{ color: #60A5FA; font-size: 11px; }}
  svg {{ width: 100vw; height: 100vh; }}
  .link {{ stroke: #374151; stroke-opacity: 0.35; stroke-width: 0.8; }}
  .link.highlighted {{ stroke: #60A5FA; stroke-opacity: 0.9; stroke-width: 1.5; }}
  .node circle {{ stroke-width: 1.5; cursor: pointer; transition: opacity 0.2s; }}
  .node circle:hover {{ stroke-width: 2.5; filter: brightness(1.4); }}
  .node.dimmed circle {{ opacity: 0.12; }}
  .node.dimmed text  {{ opacity: 0; }}
  .node text {{ font-size: 10px; fill: #d1d5db; pointer-events: none; }}
  #stats {{ position: absolute; bottom: 16px; left: 20px; font-size: 11px; color: #6b7280; }}
  #hint  {{ position: absolute; bottom: 16px; right: 20px; font-size: 11px; color: #4b5563; }}
</style>
</head>
<body>
<div id="header">
  <h1>Recipe Knowledge Graph</h1>
  <p>Force-directed · scroll to zoom · drag to pan · click node to highlight</p>
</div>
<div id="controls">
  <div id="search-box">
    <input type="text" id="search" placeholder="Search nodes..." oninput="searchNodes(this.value)">
  </div>
  <div id="legend"><h3>Node types</h3></div>
</div>
<div id="tooltip"></div>
<svg id="graph"></svg>
<div id="stats"></div>
<div id="hint">scroll to zoom · drag nodes · click to highlight neighbours</div>

<script src="https://cdnjs.cloudflare.com/ajax/libs/d3/7.8.5/d3.min.js"></script>
<script>
const graphData = {graph_json};
const legendItems = {legend_js};

// ── Legend with filter toggle ──
const leg = d3.select('#legend');
const hiddenTypes = new Set();
legendItems.forEach(item => {{
  const row = leg.append('div').attr('class', 'legend-row').attr('id', 'leg-' + item.type)
    .on('click', () => toggleType(item.type, row.node()));
  row.append('div').attr('class', 'dot').style('background', item.color);
  row.append('span').text(item.type);
}});

function toggleType(type, el) {{
  if (hiddenTypes.has(type)) {{ hiddenTypes.delete(type); el.classList.remove('muted'); }}
  else {{ hiddenTypes.add(type); el.classList.add('muted'); }}
  node.each(function(d) {{
    d3.select(this).classed('dimmed', hiddenTypes.has(d.type));
  }});
  link.classed('dimmed-link', d =>
    hiddenTypes.has(graphData.nodes[d.source.index || d.source].type) ||
    hiddenTypes.has(graphData.nodes[d.target.index || d.target].type)
  );
}}

const W = window.innerWidth, H = window.innerHeight;
const svg = d3.select('#graph').attr('viewBox', `0 0 ${{W}} ${{H}}`);
const g = svg.append('g');
svg.call(d3.zoom().scaleExtent([0.05, 8]).on('zoom', e => g.attr('transform', e.transform)));

// ── Simulation — stronger repulsion for better spread ──
const sim = d3.forceSimulation(graphData.nodes)
  .force('link',    d3.forceLink(graphData.links).id(d => d.id).distance(d => {{
    // longer distance for recipe-recipe, shorter for entity-entity
    const stype = graphData.nodes[d.source] ? graphData.nodes[d.source].type : '';
    return stype === 'recipe' ? 90 : 55;
  }}).strength(0.3))
  .force('charge',  d3.forceManyBody().strength(d => d.type === 'recipe' ? -280 : -140))
  .force('center',  d3.forceCenter(W / 2, H / 2))
  .force('collide', d3.forceCollide().radius(d => nodeRadius(d) + 6).strength(0.8))
  .alphaDecay(0.015);   // slower cooling = better final layout

function nodeRadius(d) {{
  if (d.type === 'recipe')    return Math.min(6 + d.degree * 0.4, 20);
  if (d.type === 'ingredient') return Math.min(4 + d.degree * 0.5, 16);
  return Math.min(4 + d.degree * 0.3, 12);
}}

const link = g.append('g').selectAll('line')
  .data(graphData.links).join('line').attr('class', 'link');

const node = g.append('g').selectAll('g')
  .data(graphData.nodes).join('g').attr('class', 'node')
  .call(d3.drag()
    .on('start', (e, d) => {{ if (!e.active) sim.alphaTarget(0.3).restart(); d.fx = d.x; d.fy = d.y; }})
    .on('drag',  (e, d) => {{ d.fx = e.x; d.fy = e.y; }})
    .on('end',   (e, d) => {{ if (!e.active) sim.alphaTarget(0); d.fx = null; d.fy = null; }}));

node.append('circle')
  .attr('r', nodeRadius)
  .attr('fill', d => d.color + '28')
  .attr('stroke', d => d.color);

// Only show labels for high-degree nodes (degree > 8)
node.filter(d => d.degree > 8)
  .append('text')
  .attr('dy', d => -(nodeRadius(d) + 4))
  .attr('text-anchor', 'middle')
  .attr('font-size', d => d.type === 'recipe' ? '10px' : '9px')
  .text(d => d.label.length > 22 ? d.label.slice(0, 20) + '…' : d.label);

// ── Click to highlight neighbourhood ──
let selected = null;
node.on('click', (e, d) => {{
  e.stopPropagation();
  if (selected === d.id) {{
    selected = null;
    node.classed('dimmed', false);
    link.classed('highlighted', false).style('stroke', null).style('stroke-opacity', null);
    return;
  }}
  selected = d.id;
  const neighbours = new Set([d.id]);
  graphData.links.forEach(l => {{
    const sid = typeof l.source === 'object' ? l.source.id : l.source;
    const tid = typeof l.target === 'object' ? l.target.id : l.target;
    if (sid === d.id) neighbours.add(tid);
    if (tid === d.id) neighbours.add(sid);
  }});
  node.classed('dimmed', n => !neighbours.has(n.id));
  link.classed('highlighted', l => {{
    const sid = typeof l.source === 'object' ? l.source.id : l.source;
    const tid = typeof l.target === 'object' ? l.target.id : l.target;
    return sid === d.id || tid === d.id;
  }});
}});
svg.on('click', () => {{
  selected = null;
  node.classed('dimmed', false);
  link.classed('highlighted', false);
}});

// ── Tooltip ──
const tooltip = document.getElementById('tooltip');
node.on('mouseover', (e, d) => {{
  tooltip.style.display = 'block';
  tooltip.innerHTML = `<div class="t-name">${{d.label}}</div>
    <div class="t-type">${{d.type}}</div>
    <div class="t-conn">connected to ${{d.degree}} nodes</div>`;
}}).on('mousemove', e => {{
  tooltip.style.left = (e.clientX + 14) + 'px';
  tooltip.style.top  = (e.clientY - 10) + 'px';
}}).on('mouseout', () => {{ tooltip.style.display = 'none'; }});

// ── Search ──
function searchNodes(q) {{
  if (!q) {{ node.classed('dimmed', false); link.classed('highlighted', false); return; }}
  const ql = q.toLowerCase();
  node.classed('dimmed', d => !d.label.toLowerCase().includes(ql));
}}

// ── Stats ──
document.getElementById('stats').textContent =
  `${{graphData.nodes.length}} nodes · ${{graphData.links.length}} edges`;

sim.on('tick', () => {{
  link.attr('x1', d => d.source.x).attr('y1', d => d.source.y)
      .attr('x2', d => d.target.x).attr('y2', d => d.target.y);
  node.attr('transform', d => `translate(${{d.x}},${{d.y}})`);
}});
</script>
</body>
</html>"""

    out = GRAPHS_DIR / "graph4_knowledge_graph.html"
    out.write_text(html)
    print(f"Saved → {out}  (open in browser)")

    # Also save a static summary graph using matplotlib for the article
    _export_static_graph_summary(G)


def _export_static_graph_summary(G: nx.Graph):
    """Static PNG showing entity type distribution and top connected nodes."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Graph 4 — Knowledge Graph Summary", fontweight="bold")

    # Panel 1: Node type distribution
    ax = axes[0]
    type_counts = Counter(d.get("type", "unknown") for _, d in G.nodes(data=True))
    types  = list(type_counts.keys())
    counts = list(type_counts.values())
    colors = ["#60A5FA", "#34D399", "#F59E0B", "#F472B6", "#A78BFA", "#9CA3AF"]
    ax.bar(types, counts, color=colors[:len(types)], alpha=0.85, edgecolor="white", linewidth=0.5)
    ax.set_title("Node type distribution", fontweight="bold")
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=20)
    ax.spines[["top", "right"]].set_visible(False)
    for i, (t, c) in enumerate(zip(types, counts)):
        ax.text(i, c + 5, str(c), ha="center", fontsize=9)

    # Panel 2: Top 15 highest-degree non-recipe nodes (most shared entities)
    ax = axes[1]
    entity_degrees = [
        (d.get("label", n), G.degree(n), d.get("type", ""))
        for n, d in G.nodes(data=True)
        if d.get("type") != "recipe"
    ]
    top_entities = sorted(entity_degrees, key=lambda x: -x[1])[:15]
    labels = [e[0][:20] for e in top_entities]
    degrees = [e[1] for e in top_entities]
    etypes = [e[2] for e in top_entities]
    bar_colors_map = {"ingredient": "#34D399", "technique": "#F59E0B",
                      "cuisine": "#F472B6", "dietary_tag": "#A78BFA"}
    bar_colors = [bar_colors_map.get(t, "#9CA3AF") for t in etypes]

    ax.barh(labels[::-1], degrees[::-1], color=bar_colors[::-1], alpha=0.85)
    ax.set_title("Top 15 most-connected entities", fontweight="bold")
    ax.set_xlabel("Degree (recipes connected)")
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    out = GRAPHS_DIR / "graph4_kg_summary.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {out}")


# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", type=int, default=150,
                        help="Number of recipes for entity extraction (default 150)")
    parser.add_argument("--skip-extract", action="store_true",
                        help="Skip extraction if entities.json already exists")
    args = parser.parse_args()

    if not CLEAN_CSV.exists():
        raise FileNotFoundError("Run phase0_data_prep.py first.")
    if not LOGS_FILE.exists():
        raise FileNotFoundError("Run phase0_data_prep.py first.")

    df = pd.read_csv(CLEAN_CSV)
    if args.subset:
        df = df.head(args.subset)
        print(f"Using subset of {len(df)} recipes")

    if args.skip_extract and ENTITIES_CACHE.exists():
        print("Skipping extraction (--skip-extract flag set)")
        all_entities = json.loads(ENTITIES_CACHE.read_text())
    else:
        all_entities = extract_all_entities(df)

    print("\nBuilding knowledge graph ...")
    G = build_graph(all_entities)

    run_benchmark(G)
    export_graph_html(G)

    print("\nPhase 3 complete. Run phase4_comparison.py next.")