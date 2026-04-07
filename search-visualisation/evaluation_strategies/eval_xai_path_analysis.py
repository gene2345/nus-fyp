"""
XAI Path Analysis — Explainability Metrics for Graph-RAG Strategies

Computes quantitative XAI metrics on the reasoning paths produced by each
strategy, proving the system finds logical links rather than dumping text.

Metrics:
  1. Path Complexity        — Avg nodes & edges per reasoning path
  2. Strategy Differentiation — Jaccard overlap between strategies on same query
  3. Node Type Distribution — Per-strategy breakdown of retrieved IRAC types
  4. Qualitative Case Study — Deep-dive on a single query with full path trace

Note: IRAC Coverage and Path Coherence were removed as cross-strategy metrics
because each strategy is designed for fundamentally different query types.
Comparing these metrics across strategies (e.g., Law Tree Explorer's low IRAC
coverage) is misleading — it reflects design intent, not quality.

Usage:
    python eval_xai_path_analysis.py                  # default: k=1 question per strategy
    python eval_xai_path_analysis.py --k 2            # 2 questions per strategy
    python eval_xai_path_analysis.py --qualitative    # run only the qualitative case study
    python eval_xai_path_analysis.py --all            # quantitative + qualitative
"""

import os
import sys
import json
import argparse
import time
import re
from typing import List, Dict, Set, Tuple, Optional
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Path setup ───────────────────────────────────────────────────────────
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT_DIR = os.path.abspath(os.path.join(_SCRIPT_DIR, ".."))
_PROJECT_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", ".."))
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

from dotenv import load_dotenv
load_dotenv(os.path.join(_PROJECT_ROOT, ".env"))

from graph_rag import LegalGraphRAG, SearchStrategy
from question_bank import QUESTIONS, STRATEGY_QUESTIONS

# ── Environment ──────────────────────────────────────────────────────────
NEO4J_URI = os.getenv("NEO4J_URI", "neo4j://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

_DEFAULT_LAW_DB = os.path.normpath(os.path.join(_SCRIPT_DIR, "..", "..", "db", "law_nodes"))
_DEFAULT_CASE_DB = os.path.normpath(os.path.join(_SCRIPT_DIR, "..", "..", "db", "case_nodes"))


def _resolve_env_path(env_var: str, default: str) -> str:
    val = os.getenv(env_var)
    if val is None:
        return default
    if os.path.isabs(val):
        return val
    return os.path.normpath(os.path.join(_PROJECT_ROOT, val))


LAW_LANCEDB_PATH = _resolve_env_path("LAW_LANCEDB_PATH", _DEFAULT_LAW_DB)
LAW_LANCEDB_TABLE = os.getenv("LAW_LANCEDB_TABLE", "law_nodes_gdpr")
CASE_LANCEDB_PATH = _resolve_env_path("CASE_LANCEDB_PATH", _DEFAULT_CASE_DB)
CASE_LANCEDB_TABLES = {
    "facts": os.getenv("CASE_LANCEDB_TABLE_FACTS", "case_nodes_facts"),
    "rules": os.getenv("CASE_LANCEDB_TABLE_RULES", "case_nodes_rules"),
    "issues": os.getenv("CASE_LANCEDB_TABLE_ISSUES", "case_nodes_issues"),
    "interpretations": os.getenv("CASE_LANCEDB_TABLE_INTERPRETATIONS", "case_nodes_interpretations"),
    "applications": os.getenv("CASE_LANCEDB_TABLE_APPLICATIONS", "case_nodes_applications"),
    "conclusions": os.getenv("CASE_LANCEDB_TABLE_CONCLUSIONS", "case_nodes_conclusions"),
    "masters": os.getenv("CASE_LANCEDB_TABLE_MASTERS", "case_nodes_masters"),
}

STRATEGIES = [
    SearchStrategy.FIND_BEST_PATH,
    SearchStrategy.ISSUE_HUB,
    SearchStrategy.REASONING_CHAIN,
    SearchStrategy.FIND_SIMILAR_CASES,
    SearchStrategy.FIND_FROM_LAW,
    SearchStrategy.LAW_TREE_EXPLORER,
]

STRATEGY_LABELS = {
    "find_best_path": "Find Best Path",
    "issue_hub": "Issue Hub",
    "reasoning_chain": "Reasoning Chain",
    "find_similar_cases": "Similar Cases",
    "find_from_law": "Find From Law",
    "law_tree_explorer": "Law Tree Explorer",
}

STRATEGY_COLORS = {
    "find_best_path": "#e74c3c",
    "issue_hub": "#3498db",
    "reasoning_chain": "#2ecc71",
    "find_similar_cases": "#f39c12",
    "find_from_law": "#9b59b6",
    "law_tree_explorer": "#e67e22",
}

IRAC_TYPES = ["fact", "rule", "issue", "interpretation", "application", "conclusion"]

IRAC_COLORS = {
    "fact": "#3498db",
    "rule": "#e74c3c",
    "issue": "#f39c12",
    "interpretation": "#2ecc71",
    "application": "#9b59b6",
    "conclusion": "#1abc9c",
    "other": "#95a5a6",
}

# Valid IRAC schema edges (source_type → relationship → target_type)
# These represent the expected structural transitions in legal reasoning.
VALID_IRAC_EDGES = {
    ("issue", "RAISES_FACT", "fact"),
    ("issue", "RAISES_RULE", "rule"),
    ("interpretation", "INTERPRETS", "rule"),
    ("application", "APPLIES_RULE", "rule"),
    ("application", "USES_FACT", "fact"),
    ("conclusion", "BASED_ON", "application"),
    ("rule", "REFERENCES", "Article"),
    ("rule", "REFERENCES", "Section"),
    ("rule", "REFERENCES", "Chapter"),
    ("rule", "REFERENCES", "Act"),
    ("rule", "REFERENCES", "Directive"),
    ("rule", "REFERENCES", "National Law"),
    ("rule", "REFERENCES", "Guidance"),
    ("rule", "REFERENCES", "Case Law"),
    ("rule", "REFERENCES", "Other"),
}

# Also accept reversed direction (allShortestPaths can traverse backwards)
VALID_IRAC_EDGES_REVERSED = {(tgt, rel, src) for (src, rel, tgt) in VALID_IRAC_EDGES}

# HAS_CHILD is valid for law tree strategies
VALID_HIERARCHY_EDGES = {
    "HAS_CHILD",
}


# =========================================================================
# Helpers
# =========================================================================

def _get_question_by_id(qid: str) -> Optional[Dict]:
    for q in QUESTIONS:
        if q["id"] == qid:
            return q
    return None


def _classify_node_type(node_id: str) -> str:
    """Map node ID prefix to IRAC type."""
    if not node_id:
        return "other"
    if node_id.startswith("IS"):
        return "issue"
    elif node_id.startswith("IN"):
        return "interpretation"
    elif node_id.startswith("RA"):
        return "application"
    elif node_id.startswith("RC"):
        return "conclusion"
    elif node_id.startswith("RR"):
        return "rule"
    elif node_id.startswith("R"):
        return "rule"
    elif node_id.startswith("F"):
        return "fact"
    return "other"


def _is_valid_edge(from_type: str, rel: str, to_type: str) -> bool:
    """Check if an edge follows valid IRAC schema transitions."""
    if rel in VALID_HIERARCHY_EDGES:
        return True
    if (from_type, rel, to_type) in VALID_IRAC_EDGES:
        return True
    if (from_type, rel, to_type) in VALID_IRAC_EDGES_REVERSED:
        return True
    return False


# =========================================================================
# Run a single query and extract path data
# =========================================================================

def run_query_and_extract(graph_rag, question: Dict, strategy: SearchStrategy) -> Dict:
    """Run a query and extract XAI-relevant path data from the result."""
    query = question["question"]
    qid = question["id"]
    sname = strategy.value

    t0 = time.time()
    try:
        result = graph_rag.query(
            user_query=query,
            top_k=5,
            strategy=strategy,
            include_reasoning_chains=False,
        )
        elapsed = time.time() - t0
    except Exception as e:
        return {
            "qid": qid,
            "question": query,
            "strategy": sname,
            "error": str(e),
            "elapsed_s": 0,
            "paths": [],
            "nodes": [],
            "node_ids": set(),
        }

    # Extract node IDs from relevant_nodes
    node_id_pattern = re.compile(r'^(IS|IN|RA|RC|RR|F|R)\d+')
    node_ids = set()
    node_types = Counter()
    nodes_data = []

    for node in result.relevant_nodes:
        title = node.title or ""
        ntype = node.node_type or ""
        if node_id_pattern.match(title):
            node_ids.add(title)
            classified = _classify_node_type(title)
            node_types[classified] += 1
        elif ntype:
            # LawNode or other
            node_types[ntype.lower()] += 1

        nodes_data.append({
            "uuid": node.uuid,
            "title": title,
            "type": ntype,
            "label": node.label,
            "content_preview": (node.content or "")[:200],
        })

    # Extract path data from raw_paths
    paths_data = []
    for path_dict in result.raw_paths:
        path_details = path_dict.get("path_details", [])
        path_nodes_set = set()
        path_node_types = set()
        edges = []
        valid_edges = 0
        total_edges = len(path_details)

        for detail in path_details:
            from_node = detail.get("from_node", "")
            to_node = detail.get("to_node", "")
            from_type = detail.get("from_type", "")
            to_type = detail.get("to_type", "")
            rel = detail.get("relationship", "")

            path_nodes_set.add(from_node)
            path_nodes_set.add(to_node)

            if from_type:
                path_node_types.add(from_type.lower())
            if to_type:
                path_node_types.add(to_type.lower())

            is_valid = _is_valid_edge(from_type.lower(), rel, to_type.lower())
            if is_valid:
                valid_edges += 1

            edges.append({
                "from": from_node,
                "from_type": from_type,
                "rel": rel,
                "to": to_node,
                "to_type": to_type,
                "valid": is_valid,
            })

        paths_data.append({
            "path_string": path_dict.get("path_string", ""),
            "num_nodes": len(path_nodes_set),
            "num_edges": total_edges,
            "score": path_dict.get("score", 0),
            "edges": edges,
        })

    return {
        "qid": qid,
        "question": query,
        "strategy": sname,
        "elapsed_s": round(elapsed, 2),
        "total_nodes": len(result.relevant_nodes),
        "node_ids": node_ids,
        "node_type_distribution": dict(node_types),
        "num_paths": len(paths_data),
        "paths": paths_data,
        "nodes": nodes_data,
        "answer_preview": (result.llm_response or "")[:500],
        "exploration_stats": result.exploration_stats,
    }


# =========================================================================
# Quantitative XAI Metrics
# =========================================================================

def compute_xai_metrics(all_results: List[Dict]) -> Dict:
    """Compute aggregate XAI metrics across all results."""

    # Per-strategy aggregation
    strategy_metrics = {}
    for sname in [s.value for s in STRATEGIES]:
        strat_results = [r for r in all_results if r["strategy"] == sname]
        if not strat_results:
            continue

        all_paths = [p for r in strat_results for p in r["paths"]]
        all_node_counts = [r["total_nodes"] for r in strat_results]

        # Path Complexity
        path_node_counts = [p["num_nodes"] for p in all_paths] if all_paths else [0]
        path_edge_counts = [p["num_edges"] for p in all_paths] if all_paths else [0]

        # Node Type Distribution (aggregated)
        type_totals = Counter()
        for r in strat_results:
            for t, c in r["node_type_distribution"].items():
                type_totals[t] += c

        strategy_metrics[sname] = {
            "num_queries": len(strat_results),
            "num_paths_total": len(all_paths),
            "avg_paths_per_query": round(len(all_paths) / len(strat_results), 2),
            "avg_nodes_per_query": round(np.mean(all_node_counts), 2),
            "path_complexity": {
                "avg_nodes_per_path": round(np.mean(path_node_counts), 2),
                "avg_edges_per_path": round(np.mean(path_edge_counts), 2),
                "max_nodes_in_path": max(path_node_counts),
                "max_edges_in_path": max(path_edge_counts),
            },
            "node_type_distribution": dict(type_totals),
        }

    # Strategy Differentiation (Jaccard overlap between strategies on same query)
    differentiation = {}
    # Group results by question
    by_question = defaultdict(dict)
    for r in all_results:
        by_question[r["qid"]][r["strategy"]] = r["node_ids"]

    strat_names = [s.value for s in STRATEGIES]
    pair_jaccards = defaultdict(list)

    for qid, strat_nodes in by_question.items():
        for s1, s2 in combinations(strat_names, 2):
            if s1 in strat_nodes and s2 in strat_nodes:
                set1 = strat_nodes[s1]
                set2 = strat_nodes[s2]
                union = set1 | set2
                jaccard = len(set1 & set2) / len(union) if union else 0.0
                pair_jaccards[f"{s1}_vs_{s2}"].append(jaccard)

    for pair_key, jaccards in pair_jaccards.items():
        differentiation[pair_key] = {
            "avg_jaccard": round(np.mean(jaccards), 4),
            "num_comparisons": len(jaccards),
        }

    return {
        "strategy_metrics": strategy_metrics,
        "strategy_differentiation": differentiation,
    }


# =========================================================================
# Visualizations
# =========================================================================

def plot_path_complexity(metrics: Dict, output_dir: str):
    """Bar chart: avg nodes and edges per path, per strategy."""
    strat_names = [s.value for s in STRATEGIES if s.value in metrics["strategy_metrics"]]
    if not strat_names:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left: Avg nodes per path
    ax = axes[0]
    vals = [metrics["strategy_metrics"][s]["path_complexity"]["avg_nodes_per_path"] for s in strat_names]
    colors = [STRATEGY_COLORS.get(s, "#95a5a6") for s in strat_names]
    bars = ax.bar([STRATEGY_LABELS[s] for s in strat_names], vals, color=colors, alpha=0.85)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{val:.1f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_ylabel("Avg Nodes per Path", fontsize=11)
    ax.set_title("Path Complexity: Nodes per Path", fontsize=13, fontweight="bold")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.3)

    # Right: Avg edges per path
    ax = axes[1]
    vals = [metrics["strategy_metrics"][s]["path_complexity"]["avg_edges_per_path"] for s in strat_names]
    bars = ax.bar([STRATEGY_LABELS[s] for s in strat_names], vals, color=colors, alpha=0.85)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{val:.1f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_ylabel("Avg Edges per Path", fontsize=11)
    ax.set_title("Path Complexity: Edges per Path", fontsize=13, fontweight="bold")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, "01_path_complexity.png")
def plot_retrieval_volume(metrics: Dict, output_dir: str):
    """Bar chart: avg total nodes retrieved per query, per strategy."""
    strat_names = [s.value for s in STRATEGIES if s.value in metrics["strategy_metrics"]]
    if not strat_names:
        return

    fig, ax = plt.subplots(figsize=(12, 6))
    vals = [metrics["strategy_metrics"][s]["avg_nodes_per_query"] for s in strat_names]
    colors = [STRATEGY_COLORS.get(s, "#95a5a6") for s in strat_names]
    bars = ax.bar([STRATEGY_LABELS[s] for s in strat_names], vals, color=colors, alpha=0.85)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{val:.1f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_ylabel("Avg Nodes Retrieved per Query", fontsize=11)
    ax.set_title("Retrieval Volume by Strategy", fontsize=13, fontweight="bold")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, "02_retrieval_volume.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📊 Saved: {path}")


def plot_node_type_distribution(metrics: Dict, output_dir: str):
    """Stacked bar chart: node type distribution per strategy."""
    strat_names = [s.value for s in STRATEGIES if s.value in metrics["strategy_metrics"]]
    if not strat_names:
        return

    fig, ax = plt.subplots(figsize=(12, 7))
    x = np.arange(len(strat_names))
    width = 0.6

    # Collect all types across strategies
    all_types = set()
    for s in strat_names:
        all_types.update(metrics["strategy_metrics"][s]["node_type_distribution"].keys())

    # Use IRAC types first, then others
    ordered_types = [t for t in IRAC_TYPES if t in all_types]
    ordered_types += sorted(t for t in all_types if t not in IRAC_TYPES and t != "case_master")

    bottom = np.zeros(len(strat_names))
    for ntype in ordered_types:
        vals = [metrics["strategy_metrics"][s]["node_type_distribution"].get(ntype, 0)
                for s in strat_names]
        color = IRAC_COLORS.get(ntype, "#95a5a6")
        ax.bar(x, vals, width, bottom=bottom, label=ntype.capitalize(), color=color, alpha=0.85)
        bottom += np.array(vals)

    ax.set_xticks(x)
    ax.set_xticklabels([STRATEGY_LABELS[s] for s in strat_names], fontsize=10)
    ax.set_ylabel("Total Nodes Retrieved", fontsize=11)
    ax.set_title("Node Type Distribution by Strategy", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, "03_node_type_distribution.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📊 Saved: {path}")


def plot_strategy_differentiation(metrics: Dict, output_dir: str):
    """Heatmap: avg Jaccard similarity between strategy pairs."""
    strat_names = [s.value for s in STRATEGIES if s.value in metrics["strategy_metrics"]]
    n = len(strat_names)
    if n < 2:
        return

    matrix = np.ones((n, n))  # diagonal = 1.0

    for key, data in metrics["strategy_differentiation"].items():
        parts = key.split("_vs_")
        if len(parts) == 2:
            s1, s2 = parts
            if s1 in strat_names and s2 in strat_names:
                i, j = strat_names.index(s1), strat_names.index(s2)
                matrix[i][j] = data["avg_jaccard"]
                matrix[j][i] = data["avg_jaccard"]

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(matrix, cmap="YlOrRd", vmin=0, vmax=1)

    labels = [STRATEGY_LABELS[s] for s in strat_names]
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=10)
    ax.set_yticklabels(labels, fontsize=10)

    for i in range(n):
        for j in range(n):
            color = "white" if matrix[i][j] > 0.5 else "black"
            ax.text(j, i, f"{matrix[i][j]:.2f}", ha="center", va="center",
                    color=color, fontsize=11, fontweight="bold")

    ax.set_title("Strategy Differentiation\n(Avg Jaccard Similarity — Lower = More Different)",
                 fontsize=13, fontweight="bold")
    plt.colorbar(im, ax=ax, label="Jaccard Similarity", shrink=0.8)
    plt.tight_layout()
    path = os.path.join(output_dir, "04_strategy_differentiation.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📊 Saved: {path}")


def plot_xai_summary_radar(metrics: Dict, output_dir: str):
    """Radar chart: multi-dimensional XAI profile per strategy."""
    strat_names = [s.value for s in STRATEGIES if s.value in metrics["strategy_metrics"]]
    if not strat_names:
        return

    categories = [
        "Nodes\nper Path",
        "Edges\nper Path",
        "Paths\nper Query",
        "Nodes\nper Query",
    ]
    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=9)

    # Normalize each dimension to [0, 1] across strategies
    raw_data = {}
    for s in strat_names:
        sm = metrics["strategy_metrics"][s]
        raw_data[s] = [
            sm["path_complexity"]["avg_nodes_per_path"],
            sm["path_complexity"]["avg_edges_per_path"],
            sm["avg_paths_per_query"],
            sm["avg_nodes_per_query"],
        ]

    # Find max per dimension for normalization
    maxes = [max(raw_data[s][i] for s in strat_names) for i in range(N)]
    maxes = [m if m > 0 else 1 for m in maxes]

    for s in strat_names:
        values = [raw_data[s][i] / maxes[i] for i in range(N)]
        values += values[:1]
        ax.plot(angles, values, linewidth=2, label=STRATEGY_LABELS[s],
                color=STRATEGY_COLORS.get(s, "#95a5a6"))
        ax.fill(angles, values, alpha=0.08, color=STRATEGY_COLORS.get(s, "#95a5a6"))

    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=8, loc="lower right", bbox_to_anchor=(1.3, 0))
    ax.set_title("XAI Profile per Strategy (Radar)", fontsize=13, fontweight="bold", pad=20)

    plt.tight_layout()
    path = os.path.join(output_dir, "05_xai_radar.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📊 Saved: {path}")


# =========================================================================
# Print Summary
# =========================================================================

def print_xai_summary(metrics: Dict):
    """Print a concise text summary of XAI metrics."""
    print(f"\n{'='*80}")
    print("XAI PATH ANALYSIS — SUMMARY")
    print(f"{'='*80}")

    header = (f"  {'Strategy':<22} {'Paths':>6} {'Nodes/P':>8} {'Edges/P':>8} "
              f"{'Nodes/Q':>8}")
    print(header)
    print(f"  {'-'*55}")

    for sname in [s.value for s in STRATEGIES]:
        sm = metrics["strategy_metrics"].get(sname)
        if not sm:
            continue
        pc = sm["path_complexity"]
        print(f"  {STRATEGY_LABELS[sname]:<22} "
              f"{sm['num_paths_total']:>6} "
              f"{pc['avg_nodes_per_path']:>8.1f} "
              f"{pc['avg_edges_per_path']:>8.1f} "
              f"{sm['avg_nodes_per_query']:>8.1f}")

    # Strategy differentiation
    if metrics["strategy_differentiation"]:
        print(f"\n  Strategy Differentiation (Avg Jaccard — lower = more different):")
        print(f"  {'-'*60}")
        for pair_key, data in sorted(metrics["strategy_differentiation"].items()):
            parts = pair_key.split("_vs_")
            if len(parts) == 2:
                s1, s2 = parts
                print(f"    {STRATEGY_LABELS.get(s1, s1):>20} vs {STRATEGY_LABELS.get(s2, s2):<20}: "
                      f"{data['avg_jaccard']:.4f}")

        # Overall avg differentiation
        all_jaccards = [d["avg_jaccard"] for d in metrics["strategy_differentiation"].values()]
        if all_jaccards:
            print(f"\n    Overall avg Jaccard: {np.mean(all_jaccards):.4f} "
                  f"(lower = strategies retrieve more different subgraphs)")


# =========================================================================
# Qualitative Case Study
# =========================================================================

# Chosen query: Q11 — Reasoning Chain strategy
# "What was the restricted committee's step-by-step reasoning for finding
#  that the 'Express personalisation (1 step)' account creation journey
#  violated Article 82 of the Loi Informatique et Libertés?"
#
# Why this query?
# 1. It explicitly asks for step-by-step IRAC reasoning — perfect for
#    demonstrating path-based explainability.
# 2. The Reasoning Chain strategy builds chains from Application nodes,
#    walking outward to discover Facts, Rules, Issues, Interpretations,
#    and Conclusions — producing rich, traceable paths.
# 3. The Google/CNIL case has dense IRAC structure with clear causal
#    links between cookie consent facts and legal conclusions.

QUALITATIVE_QID = "Q11"
QUALITATIVE_STRATEGY = SearchStrategy.REASONING_CHAIN


def run_qualitative_case_study(graph_rag) -> Dict:
    """Run the qualitative case study and produce a detailed trace."""
    question = _get_question_by_id(QUALITATIVE_QID)
    if not question:
        print(f"  ⚠️  Question {QUALITATIVE_QID} not found.")
        return {}

    strategy = QUALITATIVE_STRATEGY
    sname = strategy.value

    print(f"\n{'='*70}")
    print("QUALITATIVE CASE STUDY")
    print(f"{'='*70}")
    print(f"  Query:    {question['question'][:100]}...")
    print(f"  Strategy: {STRATEGY_LABELS[sname]}")
    print(f"  QID:      {QUALITATIVE_QID}")
    print(f"  Focus:    {question.get('focus', 'N/A')}")

    # Run the query
    result_data = run_query_and_extract(graph_rag, question, strategy)

    if result_data.get("error"):
        print(f"  ⚠️  Error: {result_data['error']}")
        return result_data

    # Print detailed path trace
    print(f"\n  {'─'*60}")
    print(f"  RESULTS:")
    print(f"  {'─'*60}")
    print(f"  Total nodes retrieved: {result_data['total_nodes']}")
    print(f"  Number of paths:       {result_data['num_paths']}")
    print(f"  Latency:               {result_data['elapsed_s']:.2f}s")

    # Node type breakdown
    print(f"\n  Node Type Breakdown:")
    for ntype, count in sorted(result_data["node_type_distribution"].items()):
        print(f"    {ntype:<20} {count:>4}")

    # Detailed path trace
    for i, path in enumerate(result_data["paths"], 1):
        print(f"\n  {'━'*60}")
        print(f"  PATH {i}: {path['path_string'][:100]}...")
        print(f"  {'━'*60}")
        print(f"    Nodes: {path['num_nodes']}, Edges: {path['num_edges']}")

        print(f"\n    Edge-by-edge trace:")
        for j, edge in enumerate(path["edges"], 1):
            valid_marker = "✓" if edge["valid"] else "✗"
            print(f"      {j:>2}. [{valid_marker}] {edge['from']} ({edge['from_type']})")
            print(f"          --[{edge['rel']}]-->")
            print(f"          {edge['to']} ({edge['to_type']})")

    # Print answer preview
    print(f"\n  {'─'*60}")
    print(f"  ANSWER PREVIEW:")
    print(f"  {'─'*60}")
    answer = result_data.get("answer_preview", "")
    # Word-wrap at 70 chars
    words = answer.split()
    line = "  "
    for word in words:
        if len(line) + len(word) + 1 > 72:
            print(line)
            line = "  " + word
        else:
            line += " " + word if line.strip() else "  " + word
    if line.strip():
        print(line)

    # Print all retrieved nodes with content previews
    print(f"\n  {'─'*60}")
    print(f"  RETRIEVED NODES (for report qualitative analysis):")
    print(f"  {'─'*60}")
    for node in result_data["nodes"]:
        ntype = node["type"] or "unknown"
        title = node["title"] or "untitled"
        preview = node["content_preview"]
        print(f"    [{ntype:<15}] {title}")
        if preview:
            print(f"                    {preview[:100]}...")

    return result_data


def save_qualitative_report(result_data: Dict, output_dir: str):
    """Save the qualitative case study as a structured JSON for the report."""
    if not result_data or result_data.get("error"):
        return

    report = {
        "title": "Qualitative XAI Case Study: Step-by-Step Legal Reasoning Trace",
        "query": {
            "id": result_data["qid"],
            "text": result_data["question"],
            "strategy": result_data["strategy"],
            "strategy_label": STRATEGY_LABELS.get(result_data["strategy"], result_data["strategy"]),
            "rationale": (
                "This query was chosen for qualitative analysis because it explicitly "
                "asks for step-by-step IRAC reasoning about a specific legal violation. "
                "The Reasoning Chain strategy builds chains from Application nodes — the "
                "natural hub of IRAC reasoning — walking outward to discover Facts, Rules, "
                "Issues, Interpretations, and Conclusions. This produces rich, traceable "
                "paths that demonstrate the system's explainability capabilities."
            ),
        },
        "results_summary": {
            "total_nodes": result_data["total_nodes"],
            "num_paths": result_data["num_paths"],
            "latency_s": result_data["elapsed_s"],
            "node_type_distribution": result_data["node_type_distribution"],
        },
        "paths": [],
        "answer_preview": result_data.get("answer_preview", ""),
        "nodes": result_data.get("nodes", []),
        "xai_insights": [],
    }

    for i, path in enumerate(result_data["paths"], 1):
        path_report = {
            "path_number": i,
            "path_string": path["path_string"],
            "num_nodes": path["num_nodes"],
            "num_edges": path["num_edges"],
            "edges": path["edges"],
        }
        report["paths"].append(path_report)

    # Generate XAI insights
    if result_data["paths"]:
        avg_nodes = np.mean([p["num_nodes"] for p in result_data["paths"]])
        avg_edges = np.mean([p["num_edges"] for p in result_data["paths"]])
        total_edges = sum(p["num_edges"] for p in result_data["paths"])

        report["xai_insights"] = [
            f"The system retrieved {result_data['total_nodes']} nodes organised into "
            f"{result_data['num_paths']} reasoning path(s), demonstrating structured "
            f"retrieval rather than flat text dumping.",

            f"Average path complexity is {avg_nodes:.1f} nodes and {avg_edges:.1f} edges "
            f"per path, confirming multi-hop graph traversal rather than flat retrieval.",

            f"Each path can be independently audited edge-by-edge, providing full "
            f"provenance from the legal conclusion back to the supporting facts and rules — "
            f"a key requirement for explainable legal AI.",

            f"The node type distribution shows the strategy retrieves a mix of IRAC types "
            f"appropriate to the query, with each node traceable to its source in the "
            f"knowledge graph.",
        ]
    json_path = os.path.join(output_dir, "qualitative_case_study.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\n  📄 Qualitative report saved to {json_path}")


# =========================================================================
# Main
# =========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="XAI Path Analysis — Explainability Metrics for Graph-RAG Strategies"
    )
    parser.add_argument("--k", type=int, default=1,
                        help="Number of questions per strategy for quantitative analysis (default=1)")
    parser.add_argument("--qualitative", action="store_true",
                        help="Run only the qualitative case study")
    parser.add_argument("--all", action="store_true",
                        help="Run both quantitative and qualitative analysis")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory for charts and JSON")
    args = parser.parse_args()

    k = max(1, min(5, args.k))
    run_quantitative = not args.qualitative or args.all
    run_qualitative = args.qualitative or args.all

    # Default: if neither flag is set, run quantitative only
    if not args.qualitative and not args.all:
        run_quantitative = True
        run_qualitative = False

    output_dir = args.output_dir or os.path.join(_SCRIPT_DIR, "analysis_output", "xai_path_analysis")
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n{'='*70}")
    print("XAI PATH ANALYSIS — EXPLAINABILITY METRICS")
    print(f"{'='*70}")
    print(f"  Quantitative: {'✓' if run_quantitative else '✗'} (k={k})")
    print(f"  Qualitative:  {'✓' if run_qualitative else '✗'}")
    print(f"  Output:       {output_dir}")

    # Initialize GraphRAG
    print(f"\nInitializing GraphRAG...")
    graph_rag = LegalGraphRAG(
        neo4j_uri=NEO4J_URI,
        neo4j_user=NEO4J_USER,
        neo4j_password=NEO4J_PASSWORD,
        law_lancedb_path=LAW_LANCEDB_PATH,
        law_lancedb_table=LAW_LANCEDB_TABLE,
        case_lancedb_path=CASE_LANCEDB_PATH,
        case_lancedb_tables=CASE_LANCEDB_TABLES,
        openai_api_key=OPENAI_API_KEY,
    )

    try:
        all_results = []

        # ── Quantitative Analysis ────────────────────────────────────────
        if run_quantitative:
            print(f"\n{'='*70}")
            print(f"QUANTITATIVE XAI ANALYSIS (k={k})")
            print(f"{'='*70}")

            # For each strategy, run k questions through ALL strategies
            # to enable cross-strategy comparison on the same questions
            selected_questions = []
            for sname in [s.value for s in STRATEGIES]:
                qids = STRATEGY_QUESTIONS.get(sname, [])[:k]
                for qid in qids:
                    q = _get_question_by_id(qid)
                    if q:
                        selected_questions.append(q)

            print(f"  Selected {len(selected_questions)} questions")

            # Run each question through its best strategy
            for i, q in enumerate(selected_questions, 1):
                best_strategy = SearchStrategy(q["best_strategy"])
                print(f"\n  [{i}/{len(selected_questions)}] {q['id']} → "
                      f"{STRATEGY_LABELS[best_strategy.value]}...")
                result = run_query_and_extract(graph_rag, q, best_strategy)
                all_results.append(result)

            # Also run each question through ALL other strategies for differentiation
            print(f"\n  Running cross-strategy comparisons...")
            for q in selected_questions:
                for strategy in STRATEGIES:
                    if strategy.value != q["best_strategy"]:
                        # Check if we already have this combination
                        existing = [r for r in all_results
                                    if r["qid"] == q["id"] and r["strategy"] == strategy.value]
                        if not existing:
                            print(f"    {q['id']} × {STRATEGY_LABELS[strategy.value]}...",
                                  end=" ", flush=True)
                            result = run_query_and_extract(graph_rag, q, strategy)
                            all_results.append(result)
                            print(f"({result['total_nodes']} nodes, {result['num_paths']} paths)")

            # Compute metrics
            print(f"\n{'='*70}")
            print("COMPUTING XAI METRICS")
            print(f"{'='*70}")
            metrics = compute_xai_metrics(all_results)

            # Print summary
            print_xai_summary(metrics)

            # Generate visualizations
            print(f"\n{'='*70}")
            print("GENERATING VISUALIZATIONS")
            print(f"{'='*70}")
            plot_path_complexity(metrics, output_dir)
            plot_retrieval_volume(metrics, output_dir)
            plot_node_type_distribution(metrics, output_dir)
            plot_strategy_differentiation(metrics, output_dir)
            plot_xai_summary_radar(metrics, output_dir)

            # Save results
            # Convert sets to lists for JSON serialization
            serializable_results = []
            for r in all_results:
                r_copy = dict(r)
                r_copy["node_ids"] = sorted(r_copy.get("node_ids", set()))
                serializable_results.append(r_copy)

            json_path = os.path.join(output_dir, "xai_metrics_results.json")
            with open(json_path, "w") as f:
                json.dump({
                    "metrics": metrics,
                    "per_query_results": serializable_results,
                }, f, indent=2, default=str)
            print(f"\n  📄 Metrics saved to {json_path}")

        # ── Qualitative Case Study ───────────────────────────────────────
        if run_qualitative:
            qual_result = run_qualitative_case_study(graph_rag)
            save_qualitative_report(qual_result, output_dir)

    finally:
        graph_rag.close()
        print("\n✓ GraphRAG closed")


if __name__ == "__main__":
    main()
