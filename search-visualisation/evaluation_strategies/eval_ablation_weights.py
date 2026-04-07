"""
Ablation Study: Find Best Path Scoring Weights

Grid-searches different (length_weight, coverage_weight) combinations for the
_score_path heuristic in strategy_find_best_path.py.

For each weight combination:
  1. Monkey-patches _score_path with the new weights
  2. Runs Q1-Q5 (Find Best Path questions) through the GraphRAG system
  3. Evaluates faithfulness with both RAGAS and DeepEval
  4. Records the average score

Produces:
  - Console comparison table
  - Heatmap visualization
  - JSON results file

Usage:
    python eval_ablation_weights.py                    # Full grid search
    python eval_ablation_weights.py --quick             # Quick mode (3 questions)
    python eval_ablation_weights.py --ragas-only        # Skip DeepEval
    python eval_ablation_weights.py --deepeval-only     # Skip RAGAS
"""

import os
import sys
import json
import argparse
import time
import copy
from typing import List, Dict, Tuple, Optional
from collections import defaultdict

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# ── Path setup ───────────────────────────────────────────────────────────
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT_DIR = os.path.abspath(os.path.join(_SCRIPT_DIR, ".."))
_PROJECT_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", ".."))
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

from dotenv import load_dotenv
load_dotenv(os.path.join(_PROJECT_ROOT, ".env"))

# ── Import the evaluation helpers from the existing LLM judge script ─────
from eval_grounding_llm_judge import (
    run_ragas_faithfulness,
    run_deepeval_faithfulness,
    run_fresh_query,
    extract_node_contents_from_result,
    _HAS_RAGAS,
    _HAS_DEEPEVAL,
    STRATEGY_LABELS,
)

from graph_rag import LegalGraphRAG, SearchStrategy
from question_bank import QUESTIONS, STRATEGY_QUESTIONS

# ── Import the strategy module so we can monkey-patch _score_path ────────
# Note: `strategies.strategy_find_best_path` resolves to the *function* due
# to the package __init__.py re-export.  We need the *module* object so we
# can monkey-patch `_score_path` at the module level.
import importlib
fbp_module = importlib.import_module("strategies.strategy_find_best_path")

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


# =========================================================================
# Weight Grid Definition
# =========================================================================

# The original weights: length=0.3, coverage=0.4, bonus=additive
# We grid-search over (length_weight, coverage_weight) pairs.
# The bonus component is always additive (not weighted), so we keep it as-is.

WEIGHT_GRID = [
    # (length_weight, coverage_weight, label)
    (0.1, 0.6, "L=0.1, C=0.6"),
    (0.2, 0.5, "L=0.2, C=0.5"),
    (0.3, 0.4, "L=0.3, C=0.4 (original)"),
    (0.4, 0.3, "L=0.4, C=0.3"),
    (0.5, 0.2, "L=0.5, C=0.2"),
    (0.5, 0.5, "L=0.5, C=0.5"),
    (0.0, 0.7, "L=0.0, C=0.7"),
    (0.3, 0.3, "L=0.3, C=0.3"),
]


def make_patched_score_path(length_weight: float, coverage_weight: float):
    """
    Create a patched _score_path function with custom weights.
    The bonus logic remains identical to the original.
    """
    def _score_path_patched(path: Dict, user_query: str = "") -> float:
        length = path["length"]
        node_types = path.get("node_types", set())

        # Length score (same logic as original)
        if length <= 1:
            length_score = 0.3
        elif length == 2:
            length_score = 0.85
        elif length <= 5:
            length_score = 1.0
        elif length <= 7:
            length_score = 0.6
        else:
            length_score = 0.3

        # Coverage score (same logic as original)
        irac_types = {"fact", "rule", "issue", "interpretation", "application", "conclusion"}
        coverage = len(node_types & irac_types)
        coverage_score = coverage / 6.0

        # Bonus (identical to original)
        bonus = 0.0
        if "issue" in node_types:
            bonus += 0.15
        if "interpretation" in node_types:
            bonus += 0.10
        if "application" in node_types:
            bonus += 0.15
        if "conclusion" in node_types:
            bonus += 0.10
        if "fact" in node_types and "rule" in node_types:
            bonus += 0.10

        return (length_score * length_weight) + (coverage_score * coverage_weight) + bonus

    return _score_path_patched


# =========================================================================
# Core Ablation Runner
# =========================================================================

def run_ablation_for_weights(
    graph_rag: LegalGraphRAG,
    questions: List[Dict],
    length_weight: float,
    coverage_weight: float,
    label: str,
    run_ragas: bool = True,
    run_deepeval: bool = True,
) -> Dict:
    """
    Run a single ablation experiment with the given weights.

    1. Monkey-patch _score_path in the strategy module
    2. Run all questions through Find Best Path
    3. Evaluate with RAGAS and/or DeepEval
    4. Restore original _score_path
    """
    print(f"\n{'─'*60}")
    print(f"  ABLATION: {label}")
    print(f"  length_weight={length_weight}, coverage_weight={coverage_weight}")
    print(f"{'─'*60}")

    # Save original function
    original_score_path = fbp_module._score_path

    # Monkey-patch
    patched_fn = make_patched_score_path(length_weight, coverage_weight)
    fbp_module._score_path = patched_fn
    print(f"  ✓ Patched _score_path with weights ({length_weight}, {coverage_weight})")

    # Run queries
    data = []
    for i, q in enumerate(questions, 1):
        print(f"  [{i}/{len(questions)}] {q['id']}: {q['question'][:80]}...")
        result = run_fresh_query(graph_rag, q, SearchStrategy.FIND_BEST_PATH)
        data.append(result)

    # Evaluate
    ragas_scores = [None] * len(data)
    deepeval_scores = [None] * len(data)

    if run_ragas and _HAS_RAGAS:
        ragas_scores = run_ragas_faithfulness(data)

    if run_deepeval and _HAS_DEEPEVAL:
        deepeval_scores = run_deepeval_faithfulness(data)

    # Restore original
    fbp_module._score_path = original_score_path
    print(f"  ✓ Restored original _score_path")

    # Compute averages
    valid_ragas = [s for s in ragas_scores if s is not None]
    valid_deepeval = [s for s in deepeval_scores if s is not None]
    valid_all = valid_ragas + valid_deepeval

    result = {
        "label": label,
        "length_weight": length_weight,
        "coverage_weight": coverage_weight,
        "questions": [d["qid"] for d in data],
        "ragas_scores": ragas_scores,
        "deepeval_scores": deepeval_scores,
        "ragas_mean": float(np.mean(valid_ragas)) if valid_ragas else None,
        "deepeval_mean": float(np.mean(valid_deepeval)) if valid_deepeval else None,
        "combined_mean": float(np.mean(valid_all)) if valid_all else None,
        "per_question": [],
    }

    for i, d in enumerate(data):
        result["per_question"].append({
            "qid": d["qid"],
            "question": d["question"],
            "node_count": d.get("node_count", 0),
            "ragas": ragas_scores[i],
            "deepeval": deepeval_scores[i],
        })

    return result


# =========================================================================
# Visualization
# =========================================================================

def print_results_table(all_results: List[Dict]):
    """Print a formatted comparison table."""
    print(f"\n{'='*80}")
    print("ABLATION STUDY RESULTS: Find Best Path Scoring Weights")
    print(f"{'='*80}")

    header = f"  {'Weight Config':<30} {'RAGAS':>10} {'DeepEval':>10} {'Combined':>10}"
    print(header)
    print(f"  {'─'*62}")

    # Sort by combined mean descending
    sorted_results = sorted(
        all_results,
        key=lambda r: r.get("combined_mean") or 0,
        reverse=True
    )

    for r in sorted_results:
        ragas_str = f"{r['ragas_mean']:.4f}" if r['ragas_mean'] is not None else "N/A"
        deepeval_str = f"{r['deepeval_mean']:.4f}" if r['deepeval_mean'] is not None else "N/A"
        combined_str = f"{r['combined_mean']:.4f}" if r['combined_mean'] is not None else "N/A"

        marker = " ★" if "(original)" in r["label"] else ""
        print(f"  {r['label']:<30} {ragas_str:>10} {deepeval_str:>10} {combined_str:>10}{marker}")

    # Per-question breakdown for original vs others
    print(f"\n  {'─'*62}")
    print(f"  PER-QUESTION BREAKDOWN:")
    print(f"  {'─'*62}")

    for r in sorted_results:
        print(f"\n  {r['label']}:")
        for pq in r["per_question"]:
            r_str = f"{pq['ragas']:.3f}" if pq['ragas'] is not None else "N/A"
            d_str = f"{pq['deepeval']:.3f}" if pq['deepeval'] is not None else "N/A"
            print(f"    {pq['qid']}: RAGAS={r_str}, DeepEval={d_str} ({pq['node_count']} nodes)")


def plot_ablation_results(all_results: List[Dict], output_dir: str):
    """Generate ablation study visualizations."""
    os.makedirs(output_dir, exist_ok=True)

    # Sort by combined mean
    sorted_results = sorted(
        all_results,
        key=lambda r: r.get("combined_mean") or 0,
        reverse=True
    )

    labels = [r["label"] for r in sorted_results]
    ragas_means = [r["ragas_mean"] or 0 for r in sorted_results]
    deepeval_means = [r["deepeval_mean"] or 0 for r in sorted_results]
    combined_means = [r["combined_mean"] or 0 for r in sorted_results]

    # ── Chart 1: Grouped bar chart ──────────────────────────────────────
    fig, ax = plt.subplots(figsize=(14, 7))
    x = np.arange(len(labels))
    width = 0.25

    bars_ragas = ax.bar(x - width, [v * 100 for v in ragas_means], width,
                        label="RAGAS", color="#2ecc71", alpha=0.85)
    bars_deepeval = ax.bar(x, [v * 100 for v in deepeval_means], width,
                           label="DeepEval", color="#e74c3c", alpha=0.85)
    bars_combined = ax.bar(x + width, [v * 100 for v in combined_means], width,
                           label="Combined Avg", color="#3498db", alpha=0.85)

    # Highlight original
    for i, label in enumerate(labels):
        if "(original)" in label:
            ax.axvline(x=i, color="gold", linestyle="--", alpha=0.5, linewidth=2)
            ax.annotate("Original", xy=(i, max(combined_means) * 100 + 3),
                       ha="center", fontsize=9, color="goldenrod", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8, rotation=30, ha="right")
    ax.set_ylabel("Faithfulness (%)", fontsize=11)
    ax.set_ylim(0, 110)
    ax.set_title("Ablation Study: Find Best Path Scoring Weights\n"
                 "(RAGAS & DeepEval Faithfulness)",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    # Add value labels on bars
    for bars in [bars_ragas, bars_deepeval, bars_combined]:
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax.annotate(f'{height:.1f}',
                           xy=(bar.get_x() + bar.get_width() / 2, height),
                           xytext=(0, 3), textcoords="offset points",
                           ha='center', va='bottom', fontsize=7)

    plt.tight_layout()
    chart_path = os.path.join(output_dir, "ablation_weights_comparison.png")
    plt.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📊 Saved: {chart_path}")

    # ── Chart 2: Heatmap (length_weight vs coverage_weight) ─────────────
    # Only works if we have enough data points
    length_weights = sorted(set(r["length_weight"] for r in all_results))
    coverage_weights = sorted(set(r["coverage_weight"] for r in all_results))

    if len(length_weights) >= 2 and len(coverage_weights) >= 2:
        # Build lookup
        score_lookup = {}
        for r in all_results:
            key = (r["length_weight"], r["coverage_weight"])
            score_lookup[key] = r.get("combined_mean") or 0

        # Create heatmap matrix
        matrix = np.full((len(coverage_weights), len(length_weights)), np.nan)
        for i, cw in enumerate(coverage_weights):
            for j, lw in enumerate(length_weights):
                if (lw, cw) in score_lookup:
                    matrix[i, j] = score_lookup[(lw, cw)] * 100

        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(matrix, cmap="RdYlGn", aspect="auto",
                       vmin=50, vmax=100)

        ax.set_xticks(range(len(length_weights)))
        ax.set_xticklabels([f"{w:.1f}" for w in length_weights])
        ax.set_yticks(range(len(coverage_weights)))
        ax.set_yticklabels([f"{w:.1f}" for w in coverage_weights])
        ax.set_xlabel("Length Weight", fontsize=11)
        ax.set_ylabel("Coverage Weight", fontsize=11)
        ax.set_title("Ablation Heatmap: Combined Faithfulness (%)\n"
                     "(Length Weight × Coverage Weight)",
                     fontsize=12, fontweight="bold")

        # Add text annotations
        for i in range(len(coverage_weights)):
            for j in range(len(length_weights)):
                val = matrix[i, j]
                if not np.isnan(val):
                    color = "white" if val < 70 else "black"
                    ax.text(j, i, f"{val:.1f}%", ha="center", va="center",
                           color=color, fontsize=10, fontweight="bold")

        plt.colorbar(im, ax=ax, label="Combined Faithfulness (%)")
        plt.tight_layout()
        heatmap_path = os.path.join(output_dir, "ablation_weights_heatmap.png")
        plt.savefig(heatmap_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  📊 Saved: {heatmap_path}")

    # ── Chart 3: Per-question comparison (original vs worst) ────────────
    original = next((r for r in all_results if "(original)" in r["label"]), None)
    if original and len(all_results) > 1:
        # Find the config with lowest combined score
        non_original = [r for r in all_results if "(original)" not in r["label"]]
        worst = min(non_original, key=lambda r: r.get("combined_mean") or 0)
        best_alt = max(non_original, key=lambda r: r.get("combined_mean") or 0)

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        for ax, compare, title_suffix in [
            (axes[0], worst, "vs Worst Alternative"),
            (axes[1], best_alt, "vs Best Alternative"),
        ]:
            qids = [pq["qid"] for pq in original["per_question"]]
            x = np.arange(len(qids))
            width = 0.35

            # Combined scores per question
            orig_scores = []
            comp_scores = []
            for pq_orig, pq_comp in zip(original["per_question"], compare["per_question"]):
                vals_orig = [v for v in [pq_orig["ragas"], pq_orig["deepeval"]] if v is not None]
                vals_comp = [v for v in [pq_comp["ragas"], pq_comp["deepeval"]] if v is not None]
                orig_scores.append(np.mean(vals_orig) * 100 if vals_orig else 0)
                comp_scores.append(np.mean(vals_comp) * 100 if vals_comp else 0)

            ax.bar(x - width/2, orig_scores, width,
                   label=f"Original ({original['label']})", color="#2ecc71", alpha=0.85)
            ax.bar(x + width/2, comp_scores, width,
                   label=f"{compare['label']}", color="#e74c3c", alpha=0.85)

            ax.set_xticks(x)
            ax.set_xticklabels(qids, fontsize=10)
            ax.set_ylabel("Combined Faithfulness (%)", fontsize=10)
            ax.set_ylim(0, 110)
            ax.set_title(f"Original {title_suffix}", fontsize=11, fontweight="bold")
            ax.legend(fontsize=8)
            ax.grid(axis="y", alpha=0.3)

        plt.suptitle("Per-Question Ablation Comparison", fontsize=13, fontweight="bold")
        plt.tight_layout()
        comparison_path = os.path.join(output_dir, "ablation_per_question_comparison.png")
        plt.savefig(comparison_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  📊 Saved: {comparison_path}")


# =========================================================================
# Main
# =========================================================================

def _get_question_by_id(qid: str) -> Optional[Dict]:
    for q in QUESTIONS:
        if q["id"] == qid:
            return q
    return None


def main():
    parser = argparse.ArgumentParser(
        description="Ablation Study: Find Best Path Scoring Weights"
    )
    parser.add_argument("--quick", action="store_true",
                        help="Quick mode: only 3 questions instead of 5")
    parser.add_argument("--ragas-only", action="store_true",
                        help="Only run RAGAS (skip DeepEval)")
    parser.add_argument("--deepeval-only", action="store_true",
                        help="Only run DeepEval (skip RAGAS)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory for results")
    parser.add_argument("--grid", type=str, default=None,
                        help="Custom grid as JSON, e.g. '[[0.3,0.4],[0.5,0.5]]'")
    args = parser.parse_args()

    run_ragas = not args.deepeval_only
    run_deepeval = not args.ragas_only

    output_dir = args.output_dir or os.path.join(
        _SCRIPT_DIR, "analysis_output", "ablation_weights"
    )
    os.makedirs(output_dir, exist_ok=True)

    # Check library availability
    if run_ragas and not _HAS_RAGAS:
        print("⚠ RAGAS not installed. Skipping RAGAS evaluation.")
        run_ragas = False
    if run_deepeval and not _HAS_DEEPEVAL:
        print("⚠ DeepEval not installed. Skipping DeepEval evaluation.")
        run_deepeval = False
    if not run_ragas and not run_deepeval:
        print("✗ Neither RAGAS nor DeepEval available. Install at least one.")
        return

    # Determine questions
    fbp_qids = STRATEGY_QUESTIONS.get("find_best_path", [])
    if args.quick:
        fbp_qids = fbp_qids[:3]
    questions = [_get_question_by_id(qid) for qid in fbp_qids]
    questions = [q for q in questions if q is not None]

    if not questions:
        print("✗ No Find Best Path questions found in question bank.")
        return

    # Determine weight grid
    grid = WEIGHT_GRID
    if args.grid:
        try:
            custom = json.loads(args.grid)
            grid = [(lw, cw, f"L={lw}, C={cw}") for lw, cw in custom]
        except Exception as e:
            print(f"✗ Invalid --grid JSON: {e}")
            return

    # Print config
    print(f"\n{'='*70}")
    print("ABLATION STUDY: Find Best Path Scoring Weights")
    print(f"{'='*70}")
    print(f"  Questions: {len(questions)} ({', '.join(q['id'] for q in questions)})")
    print(f"  Weight combinations: {len(grid)}")
    print(f"  RAGAS: {'✓' if run_ragas else '✗'}")
    print(f"  DeepEval: {'✓' if run_deepeval else '✗'}")
    print(f"  Output: {output_dir}")
    print()

    for lw, cw, label in grid:
        print(f"    {label}")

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

    all_results = []
    t_start = time.time()

    try:
        for lw, cw, label in grid:
            result = run_ablation_for_weights(
                graph_rag=graph_rag,
                questions=questions,
                length_weight=lw,
                coverage_weight=cw,
                label=label,
                run_ragas=run_ragas,
                run_deepeval=run_deepeval,
            )
            all_results.append(result)

            # Print running summary
            r_str = f"{result['ragas_mean']:.4f}" if result['ragas_mean'] is not None else "N/A"
            d_str = f"{result['deepeval_mean']:.4f}" if result['deepeval_mean'] is not None else "N/A"
            c_str = f"{result['combined_mean']:.4f}" if result['combined_mean'] is not None else "N/A"
            print(f"  → {label}: RAGAS={r_str}, DeepEval={d_str}, Combined={c_str}")

    finally:
        graph_rag.close()
        print("✓ GraphRAG closed")

    elapsed = time.time() - t_start
    print(f"\n  Total time: {elapsed:.1f}s ({elapsed/60:.1f} min)")

    # Print results
    print_results_table(all_results)

    # Generate charts
    print(f"\n{'='*70}")
    print("GENERATING VISUALIZATIONS")
    print(f"{'='*70}")
    plot_ablation_results(all_results, output_dir)

    # Save JSON results
    json_path = os.path.join(output_dir, "ablation_weights_results.json")
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\n📄 Results saved to {json_path}")

    # Print final summary
    print(f"\n{'='*70}")
    print("ABLATION SUMMARY")
    print(f"{'='*70}")

    sorted_results = sorted(
        all_results,
        key=lambda r: r.get("combined_mean") or 0,
        reverse=True
    )

    best = sorted_results[0]
    original = next((r for r in all_results if "(original)" in r["label"]), None)

    print(f"\n  🏆 Best config: {best['label']}")
    print(f"     Combined faithfulness: {best['combined_mean']:.4f}" if best['combined_mean'] else "     Combined: N/A")

    if original and original != best:
        diff = (best.get("combined_mean") or 0) - (original.get("combined_mean") or 0)
        print(f"\n  📊 Original config: {original['label']}")
        print(f"     Combined faithfulness: {original['combined_mean']:.4f}" if original['combined_mean'] else "     Combined: N/A")
        print(f"     Difference from best: {diff:+.4f} ({diff*100:+.1f}%)")
    elif original == best:
        print(f"\n  ✅ Original weights are already optimal!")


if __name__ == "__main__":
    main()
