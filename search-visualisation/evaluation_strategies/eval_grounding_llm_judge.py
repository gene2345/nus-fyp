"""
LLM-as-Judge Grounding Evaluation — RAGAS & DeepEval

Evaluates answer grounding/faithfulness using LLM-as-judge approaches:
  1. RAGAS faithfulness — LLM-as-judge via ragas library
  2. DeepEval faithfulness — LLM-as-judge via deepeval library

Runs fresh queries against the GraphRAG system and evaluates faithfulness.

Usage:
    python eval_grounding_llm_judge.py --k 1                # 1 question per strategy
    python eval_grounding_llm_judge.py --k 2                # 2 questions per strategy
    python eval_grounding_llm_judge.py --k 1 --ragas-only   # skip deepeval
    python eval_grounding_llm_judge.py --k 1 --deepeval-only  # skip ragas

Requirements:
    pip install ragas deepeval datasets langchain-openai
"""

import os
import sys
import json
import argparse
import asyncio
import time
from typing import List, Dict, Optional
from collections import defaultdict

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Path setup ───────────────────────────────────────────────────────────
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT_DIR = os.path.abspath(os.path.join(_SCRIPT_DIR, ".."))
_PROJECT_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", ".."))
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

from dotenv import load_dotenv
load_dotenv(os.path.join(_PROJECT_ROOT, ".env"))

# ── Lazy imports for optional libraries ──────────────────────────────────
_HAS_RAGAS = False
_HAS_DEEPEVAL = False

try:
    from ragas import evaluate as ragas_evaluate
    from ragas import SingleTurnSample, EvaluationDataset
    from ragas.metrics import Faithfulness
    from ragas.llms import LangchainLLMWrapper
    from langchain_openai import ChatOpenAI
    _HAS_RAGAS = True
except ImportError:
    pass

try:
    from deepeval.metrics import FaithfulnessMetric
    from deepeval.test_case import LLMTestCase
    _HAS_DEEPEVAL = True
except ImportError:
    pass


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


# =========================================================================
# Helper: Extract contexts from fresh query
# =========================================================================

def extract_node_contents_from_result(result) -> List[str]:
    """Extract node content strings from a QueryResult object."""
    import re
    pattern = re.compile(r'^(IS|IN|RA|RC|RR|F|R)\d+')
    contents = []
    for node in result.relevant_nodes:
        if node.title and pattern.match(node.title) and node.content:
            contents.append(node.content)
    return contents


def run_fresh_query(graph_rag, question: Dict, strategy: SearchStrategy) -> Dict:
    """Run a single query and return question, answer, and contexts."""
    query = question["question"]
    t0 = time.time()
    try:
        result = graph_rag.query(
            user_query=query,
            top_k=5,
            strategy=strategy,
            include_reasoning_chains=False,
        )
        elapsed = time.time() - t0
        contexts = extract_node_contents_from_result(result)
        return {
            "qid": question["id"],
            "question": query,
            "strategy": strategy.value,
            "answer": result.llm_response or "",
            "contexts": contexts,
            "elapsed_s": round(elapsed, 2),
            "node_count": len(contexts),
        }
    except Exception as e:
        return {
            "qid": question["id"],
            "question": query,
            "strategy": strategy.value,
            "answer": f"Error: {e}",
            "contexts": [],
            "elapsed_s": 0,
            "node_count": 0,
            "error": str(e),
        }


# =========================================================================
# RAGAS Faithfulness
# =========================================================================

# Maximum number of context chunks to pass to LLM-as-judge evaluators.
# Graph RAG strategies like Issue Hub (69 nodes) and Similar Cases (107 nodes)
# produce many structured IRAC contexts. A higher limit ensures the judge LLM
# sees enough supporting evidence without being overwhelmed.
_MAX_JUDGE_CONTEXTS = 25


def _prepare_contexts_for_judge(contexts: List[str], max_chunks: int = _MAX_JUDGE_CONTEXTS) -> List[str]:
    """
    Prepare contexts for LLM-as-judge evaluation:
    1. Deduplicate near-identical contexts
    2. Limit to max_chunks (keep longest/most informative)
    3. Merge very short contexts (<100 chars) with neighbours
    """
    if not contexts:
        return ["No context available."]

    # Deduplicate: remove contexts that are substrings of others
    unique = []
    sorted_by_len = sorted(contexts, key=len, reverse=True)
    for ctx in sorted_by_len:
        ctx_stripped = ctx.strip()
        if not ctx_stripped:
            continue
        is_dup = False
        for existing in unique:
            if ctx_stripped in existing or existing in ctx_stripped:
                is_dup = True
                break
        if not is_dup:
            unique.append(ctx_stripped)

    # Sort by length descending (longer = more informative)
    unique.sort(key=len, reverse=True)

    # Limit to max_chunks
    selected = unique[:max_chunks]

    # Merge very short contexts (<100 chars) into their neighbours
    merged = []
    buffer = ""
    for ctx in selected:
        if len(ctx) < 100:
            buffer += " " + ctx
        else:
            if buffer:
                merged.append(buffer.strip())
                buffer = ""
            merged.append(ctx)
    if buffer:
        if merged:
            merged[-1] += " " + buffer.strip()
        else:
            merged.append(buffer.strip())

    return merged if merged else ["No context available."]


def _select_relevant_contexts(answer: str, contexts: List[str], max_chunks: int = _MAX_JUDGE_CONTEXTS) -> List[str]:
    """
    Select the most relevant contexts for a given answer using TF-IDF similarity.
    This ensures the judge LLM sees the contexts most likely to support the answer,
    rather than just the longest ones.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    if not contexts:
        return ["No context available."]
    if len(contexts) <= max_chunks:
        return contexts

    try:
        vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
        tfidf_matrix = vectorizer.fit_transform([answer] + contexts)
        similarities = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()
        ranked_indices = similarities.argsort()[::-1][:max_chunks]
        selected = [contexts[i] for i in sorted(ranked_indices)]
        return selected
    except Exception:
        return sorted(contexts, key=len, reverse=True)[:max_chunks]


def _customize_ragas_prompts(faithfulness_metric: "Faithfulness"):
    """
    Customize RAGAS prompts for legal domain evaluation.

    Default RAGAS NLI prompt requires statements to be "directly inferred" from context,
    which is too strict for legal RAG where answers naturally:
    - Synthesize information across multiple source nodes
    - Paraphrase legal provisions in plain language
    - Draw reasonable legal inferences from facts + rules
    - Use standard legal terminology not verbatim in sources

    We relax the NLI criterion to "supported by or reasonably inferable from" the context,
    and adapt the statement generator to avoid over-atomizing compound legal statements.
    """
    prompts = faithfulness_metric.get_prompts()

    # ── Customize NLI (verdict) prompt ───────────────────────────────────
    nli_prompt = prompts["n_l_i_statement_prompt"]
    nli_prompt.instruction = (
        "You are evaluating the faithfulness of statements from a legal analysis answer "
        "against retrieved source context from a legal knowledge graph. "
        "The context contains case facts, legal rules, interpretations, applications, and conclusions.\n\n"
        "For each statement, return verdict 1 if the statement is SUPPORTED by the context. "
        "A statement is supported if:\n"
        "- It can be directly found in or inferred from the context, OR\n"
        "- It is a reasonable paraphrase or summary of information in the context, OR\n"
        "- It synthesizes information from multiple parts of the context in a logically valid way, OR\n"
        "- It uses standard legal terminology to describe concepts present in the context, OR\n"
        "- It states a well-known legal principle that is referenced or implied by the context.\n\n"
        "Return verdict 0 ONLY if the statement:\n"
        "- Introduces factual claims with no basis in the context, OR\n"
        "- Contradicts the context, OR\n"
        "- Fabricates specific details (dates, amounts, names) not in the context.\n\n"
        "Transitional phrases, structural sentences (e.g., 'Here is a step-by-step analysis'), "
        "and standard legal framing should receive verdict 1 as they are not factual claims."
    )

    # ── Customize statement generator prompt ─────────────────────────────
    sg_prompt = prompts["statement_generator_prompt"]
    sg_prompt.instruction = (
        "Given a question and an answer about a legal case, break down the answer into statements. "
        "Each statement should be a self-contained claim. Rules:\n"
        "1. Do NOT split compound legal statements that form a single logical unit "
        "(e.g., 'Article 7 requires consent to be free, specific, informed, and unambiguous' is ONE statement).\n"
        "2. Transitional or structural sentences (e.g., 'Here is the analysis', 'In summary') "
        "should be OMITTED — do not include them as statements.\n"
        "3. Replace all pronouns with the actual entity names.\n"
        "4. Keep legal citations intact within statements.\n"
        "Format the outputs in JSON."
    )

    faithfulness_metric.set_prompts(**prompts)


def run_ragas_faithfulness(data: List[Dict]) -> List[float]:
    """
    Run RAGAS faithfulness metric on the data using the v0.4+ API.
    Uses gpt-4o-mini as the judge LLM with customized legal-domain prompts.
    Selects most relevant contexts via TF-IDF similarity to avoid overwhelming the judge.
    Evaluates per-sample for robustness (batch mode can silently fail).
    Returns a list of faithfulness scores (0-1) per question.
    """
    if not _HAS_RAGAS:
        print("  ⚠ RAGAS not installed. Run: pip install ragas langchain-openai")
        return [None] * len(data)

    print(f"\n  Running RAGAS faithfulness evaluation (v0.4 API, legal-domain prompts, max {_MAX_JUDGE_CONTEXTS} contexts)...")

    # ── Configure LLM as the judge ───────────────────────────────────────
    evaluator_llm = LangchainLLMWrapper(
        ChatOpenAI(model="gpt-4o-mini", temperature=0)
    )
    faithfulness_metric = Faithfulness(llm=evaluator_llm)

    # ── Customize prompts for legal domain ───────────────────────────────
    _customize_ragas_prompts(faithfulness_metric)
    print("    ✓ Legal-domain prompts applied (relaxed NLI + legal statement generator)")

    # ── Evaluate per-sample for reliability ──────────────────────────────
    scores = []
    for i, d in enumerate(data):
        raw_contexts = d.get("contexts", [])
        # First deduplicate, then select most relevant via TF-IDF
        deduped = _prepare_contexts_for_judge(raw_contexts, max_chunks=50)
        relevant = _select_relevant_contexts(d["answer"], deduped, max_chunks=_MAX_JUDGE_CONTEXTS)
        print(f"    [{i+1}/{len(data)}] {d['qid']} ({len(raw_contexts)}→{len(relevant)} ctx)...",
              end=" ", flush=True)
        try:
            sample = SingleTurnSample(
                user_input=d["question"],
                response=d["answer"],
                retrieved_contexts=relevant,
            )
            score = asyncio.run(faithfulness_metric.single_turn_ascore(sample))
            scores.append(float(score))
            print(f"score={score:.4f}")
        except Exception as e:
            print(f"error: {e}")
            scores.append(None)

    valid = [s for s in scores if s is not None]
    if valid:
        print(f"  ✓ RAGAS faithfulness complete. Mean: {np.mean(valid):.4f}")
    return scores


# =========================================================================
# DeepEval Faithfulness
# =========================================================================

def run_deepeval_faithfulness(data: List[Dict]) -> List[float]:
    """
    Run DeepEval FaithfulnessMetric on the data.
    Returns a list of faithfulness scores (0-1) per question.
    """
    if not _HAS_DEEPEVAL:
        print("  ⚠ DeepEval not installed. Run: pip install deepeval")
        return [None] * len(data)

    print("\n  Running DeepEval faithfulness evaluation...")

    metric = FaithfulnessMetric(
        threshold=0.5,
        model="gpt-4o-mini",
        include_reason=True,
    )

    scores = []
    for i, d in enumerate(data):
        raw_ctx_count = len(d.get("contexts", []))
        prepared_contexts = _prepare_contexts_for_judge(d.get("contexts", []))
        print(f"    [{i+1}/{len(data)}] {d['qid']} ({raw_ctx_count}→{len(prepared_contexts)} ctx)...",
              end=" ", flush=True)
        try:
            test_case = LLMTestCase(
                input=d["question"],
                actual_output=d["answer"],
                retrieval_context=prepared_contexts,
            )
            metric.measure(test_case)
            score = metric.score
            scores.append(score)
            print(f"score={score:.4f}")
        except Exception as e:
            print(f"error: {e}")
            scores.append(None)

    valid = [s for s in scores if s is not None]
    if valid:
        print(f"  ✓ DeepEval faithfulness complete. Mean: {np.mean(valid):.4f}")
    return scores


# =========================================================================
# Comparison & Visualization
# =========================================================================

def print_comparison_table(data: List[Dict], ragas_scores: List, deepeval_scores: List):
    """Print a comparison table of RAGAS and DeepEval faithfulness scores."""
    print(f"\n{'='*80}")
    print("FAITHFULNESS EVALUATION RESULTS")
    print(f"{'='*80}")

    header = (f"  {'QID':<6} {'Strategy':<22} "
              f"{'RAGAS':>10} {'DeepEval':>10}")
    print(header)
    print(f"  {'-'*50}")

    for i, d in enumerate(data):
        r_score = ragas_scores[i] if ragas_scores[i] is not None else float("nan")
        de_score = deepeval_scores[i] if deepeval_scores[i] is not None else float("nan")

        r_str = f"{r_score:.4f}" if not np.isnan(r_score) else "N/A"
        de_str = f"{de_score:.4f}" if not np.isnan(de_score) else "N/A"

        print(f"  {d['qid']:<6} {STRATEGY_LABELS.get(d['strategy'], d['strategy']):<22} "
              f"{r_str:>10} {de_str:>10}")

    # Per-strategy averages
    print(f"\n  {'─'*50}")
    print(f"  PER-STRATEGY AVERAGES:")
    print(f"  {'Strategy':<22} {'RAGAS':>10} {'DeepEval':>10}")
    print(f"  {'-'*44}")

    strat_data = defaultdict(lambda: {"ragas": [], "deepeval": []})
    for i, d in enumerate(data):
        s = d["strategy"]
        if ragas_scores[i] is not None:
            strat_data[s]["ragas"].append(ragas_scores[i])
        if deepeval_scores[i] is not None:
            strat_data[s]["deepeval"].append(deepeval_scores[i])

    for sname in [s.value for s in STRATEGIES]:
        sd = strat_data.get(sname)
        if not sd:
            continue
        r_avg = np.mean(sd["ragas"]) if sd["ragas"] else float("nan")
        de_avg = np.mean(sd["deepeval"]) if sd["deepeval"] else float("nan")

        r_str = f"{r_avg:.4f}" if not np.isnan(r_avg) else "N/A"
        de_str = f"{de_avg:.4f}" if not np.isnan(de_avg) else "N/A"

        print(f"  {STRATEGY_LABELS.get(sname, sname):<22} {r_str:>10} {de_str:>10}")

    # Overall
    all_r = [s for s in ragas_scores if s is not None]
    all_de = [s for s in deepeval_scores if s is not None]

    print(f"\n  {'─'*44}")
    overall_parts = [f"  {'OVERALL':<22}"]
    if all_r:
        overall_parts.append(f" {np.mean(all_r):>10.4f}")
    else:
        overall_parts.append(f" {'N/A':>10}")
    if all_de:
        overall_parts.append(f" {np.mean(all_de):>10.4f}")
    else:
        overall_parts.append(f" {'N/A':>10}")
    print("".join(overall_parts))

    # Correlation between RAGAS and DeepEval
    if all_r and all_de and len(all_r) == len(all_de):
        corr = np.corrcoef(all_r, all_de)[0, 1]
        print(f"\n  Pearson correlation (RAGAS vs DeepEval): {corr:.4f}")


def plot_comparison(data: List[Dict], ragas_scores: List, deepeval_scores: List, output_dir: str):
    """Generate comparison visualizations for RAGAS and DeepEval."""
    os.makedirs(output_dir, exist_ok=True)

    qids = [d["qid"] for d in data]
    strats = [d["strategy"] for d in data]

    # ── Chart 1: Grouped bar chart per question ──────────────────────────
    fig, ax = plt.subplots(figsize=(max(12, len(data) * 1.5), 7))
    x = np.arange(len(data))
    width = 0.35

    if any(s is not None for s in ragas_scores):
        r_vals = [s * 100 if s is not None else 0 for s in ragas_scores]
        ax.bar(x - width / 2, r_vals, width, label="RAGAS", color="#2ecc71", alpha=0.85)

    if any(s is not None for s in deepeval_scores):
        de_vals = [s * 100 if s is not None else 0 for s in deepeval_scores]
        ax.bar(x + width / 2, de_vals, width, label="DeepEval", color="#e74c3c", alpha=0.85)

    labels = [f"{qid}\n({STRATEGY_LABELS.get(s, s)[:8]})" for qid, s in zip(qids, strats)]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Faithfulness (%)", fontsize=11)
    ax.set_ylim(0, 110)
    ax.set_title("Faithfulness Comparison: RAGAS vs DeepEval",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "faithfulness_per_question.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📊 Saved: faithfulness_per_question.png")

    # ── Chart 2: Per-strategy average comparison ─────────────────────────
    strat_data = defaultdict(lambda: {"ragas": [], "deepeval": []})
    for i, d in enumerate(data):
        s = d["strategy"]
        if ragas_scores[i] is not None:
            strat_data[s]["ragas"].append(ragas_scores[i])
        if deepeval_scores[i] is not None:
            strat_data[s]["deepeval"].append(deepeval_scores[i])

    strat_names = [s.value for s in STRATEGIES if s.value in strat_data]
    if strat_names:
        fig, ax = plt.subplots(figsize=(10, 6))
        x = np.arange(len(strat_names))
        width = 0.35

        if any(strat_data[s]["ragas"] for s in strat_names):
            r_avgs = [np.mean(strat_data[s]["ragas"]) * 100 if strat_data[s]["ragas"] else 0
                      for s in strat_names]
            ax.bar(x - width / 2, r_avgs, width, label="RAGAS", color="#2ecc71", alpha=0.85)

        if any(strat_data[s]["deepeval"] for s in strat_names):
            de_avgs = [np.mean(strat_data[s]["deepeval"]) * 100 if strat_data[s]["deepeval"] else 0
                       for s in strat_names]
            ax.bar(x + width / 2, de_avgs, width, label="DeepEval", color="#e74c3c", alpha=0.85)

        ax.set_xticks(x)
        ax.set_xticklabels([STRATEGY_LABELS.get(s, s) for s in strat_names], fontsize=10)
        ax.set_ylabel("Avg Faithfulness (%)", fontsize=11)
        ax.set_ylim(0, 110)
        ax.set_title("Average Faithfulness by Strategy\n(RAGAS vs DeepEval)",
                     fontsize=13, fontweight="bold")
        ax.legend(fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "faithfulness_by_strategy.png"),
                    dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  📊 Saved: faithfulness_by_strategy.png")

    # ── Chart 3: Scatter plot — RAGAS vs DeepEval ────────────────────────
    valid_both = [(ragas_scores[i], deepeval_scores[i]) for i in range(len(data))
                  if ragas_scores[i] is not None and deepeval_scores[i] is not None]
    if valid_both:
        fig, ax = plt.subplots(figsize=(7, 6))
        rx, dey = zip(*valid_both)
        colors = [STRATEGY_COLORS.get(data[i]["strategy"], "#95a5a6")
                  for i in range(len(data))
                  if ragas_scores[i] is not None and deepeval_scores[i] is not None]
        ax.scatter(rx, dey, c=colors, s=80, alpha=0.8, edgecolors="white")
        ax.plot([0, 1], [0, 1], "k--", alpha=0.3, label="y=x")
        ax.set_xlabel("RAGAS Faithfulness", fontsize=11)
        ax.set_ylabel("DeepEval Faithfulness", fontsize=11)
        ax.set_title("RAGAS vs DeepEval Faithfulness", fontsize=13, fontweight="bold")
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

        # Add legend for strategy colors
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], marker='o', color='w',
                   markerfacecolor=STRATEGY_COLORS.get(s.value, "#95a5a6"),
                   markersize=8, label=STRATEGY_LABELS.get(s.value, s.value))
            for s in STRATEGIES
        ]
        ax.legend(handles=legend_elements, fontsize=8, loc="lower right")

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "faithfulness_scatter_ragas_vs_deepeval.png"),
                    dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  📊 Saved: faithfulness_scatter_ragas_vs_deepeval.png")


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
        description="LLM-as-Judge Grounding Evaluation — RAGAS & DeepEval"
    )
    parser.add_argument("--k", type=int, default=1,
                        help="Number of questions per strategy (default=1)")
    parser.add_argument("--ragas-only", action="store_true",
                        help="Only run RAGAS (skip DeepEval)")
    parser.add_argument("--deepeval-only", action="store_true",
                        help="Only run DeepEval (skip RAGAS)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory for charts")
    args = parser.parse_args()

    k = max(1, min(5, args.k))
    run_ragas = not args.deepeval_only
    run_deepeval = not args.ragas_only

    output_dir = args.output_dir or os.path.join(_SCRIPT_DIR, "analysis_output", "llm_judge")
    os.makedirs(output_dir, exist_ok=True)

    # Check library availability
    if run_ragas and not _HAS_RAGAS:
        print("⚠ RAGAS not installed. Install with: pip install ragas datasets")
        print("  Will skip RAGAS evaluation.\n")
        run_ragas = False

    if run_deepeval and not _HAS_DEEPEVAL:
        print("⚠ DeepEval not installed. Install with: pip install deepeval")
        print("  Will skip DeepEval evaluation.\n")
        run_deepeval = False

    if not run_ragas and not run_deepeval:
        print("✗ Neither RAGAS nor DeepEval is available. Install at least one:")
        print("  pip install ragas datasets")
        print("  pip install deepeval")
        return

    # ── Prepare data ─────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("LLM-AS-JUDGE FAITHFULNESS EVALUATION")
    print(f"{'='*70}")
    print(f"  k = {k} questions per strategy")
    print(f"  RAGAS: {'✓' if run_ragas else '✗'}")
    print(f"  DeepEval: {'✓' if run_deepeval else '✗'}")
    print(f"  Output: {output_dir}")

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
        # Run fresh queries
        print(f"\n  Running fresh queries...")
        data = []
        selected = []
        for sname in [s.value for s in STRATEGIES]:
            qids = STRATEGY_QUESTIONS.get(sname, [])[:k]
            for qid in qids:
                q = _get_question_by_id(qid)
                if q:
                    selected.append((q, SearchStrategy(sname)))

        for i, (q, strategy) in enumerate(selected, 1):
            print(f"  [{i}/{len(selected)}] {q['id']} → {STRATEGY_LABELS[strategy.value]}...")
            result = run_fresh_query(graph_rag, q, strategy)
            data.append(result)

        if not data:
            print("✗ No data to evaluate.")
            return

        print(f"\n  Prepared {len(data)} question-answer pairs for evaluation.")
        print(f"  Avg contexts per question: {np.mean([len(d['contexts']) for d in data]):.1f}")

        # ── Run LLM-as-Judge evaluations ─────────────────────────────────
        ragas_scores = [None] * len(data)
        deepeval_scores = [None] * len(data)

        if run_ragas:
            ragas_scores = run_ragas_faithfulness(data)

        if run_deepeval:
            deepeval_scores = run_deepeval_faithfulness(data)

        # ── Print comparison ─────────────────────────────────────────────
        print_comparison_table(data, ragas_scores, deepeval_scores)

        # ── Generate charts ──────────────────────────────────────────────
        print(f"\n{'='*70}")
        print("GENERATING VISUALIZATIONS")
        print(f"{'='*70}")
        plot_comparison(data, ragas_scores, deepeval_scores, output_dir)

        # ── Save detailed results ────────────────────────────────────────
        output_data = []
        for i, d in enumerate(data):
            output_data.append({
                "qid": d["qid"],
                "question": d["question"],
                "strategy": d["strategy"],
                "answer_preview": d["answer"][:500] if d.get("answer") else "",
                "num_contexts": len(d["contexts"]),
                "ragas_faithfulness": ragas_scores[i],
                "deepeval_faithfulness": deepeval_scores[i],
            })

        json_out = os.path.join(output_dir, "llm_judge_results.json")
        with open(json_out, "w") as f:
            json.dump(output_data, f, indent=2, default=str)
        print(f"\n📄 Results saved to {json_out}")

    finally:
        graph_rag.close()
        print("✓ GraphRAG closed")


if __name__ == "__main__":
    main()
