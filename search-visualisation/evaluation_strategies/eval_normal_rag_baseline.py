"""
Normal RAG Baseline — RAGAS & DeepEval Faithfulness Evaluation

Implements a vanilla RAG pipeline (PDF → chunk → embed → retrieve → LLM)
and evaluates faithfulness using the same RAGAS/DeepEval framework as the
Graph RAG evaluation, enabling direct comparison.

Usage:
    python eval_normal_rag_baseline.py                    # default: 1 question per strategy
    python eval_normal_rag_baseline.py --k 2              # 2 questions per strategy group
    python eval_normal_rag_baseline.py --ragas-only       # skip deepeval
    python eval_normal_rag_baseline.py --deepeval-only    # skip ragas
    python eval_normal_rag_baseline.py --top-k 10         # retrieve 10 chunks

Requirements:
    pip install ragas deepeval datasets langchain-openai pymupdf sentence-transformers scikit-learn
"""

import os
import sys
import json
import argparse
import asyncio
import time
import re
import numpy as np
from typing import List, Dict, Optional, Tuple
from collections import defaultdict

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

if not _HAS_RAGAS:
    try:
        from langchain_openai import ChatOpenAI
    except ImportError:
        pass

from question_bank import QUESTIONS, STRATEGY_QUESTIONS

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# ── PDF paths (all 5 cases) ─────────────────────────────────────────────
_CASES_PDF_DIR = os.path.normpath(
    os.path.join(_SCRIPT_DIR, "..", "..", "case-insertion", "cases_pdf")
)
PDF_PATHS = [
    os.path.join(_CASES_PDF_DIR, "google.pdf"),
    os.path.join(_CASES_PDF_DIR, "tiktok-gdpr.pdf"),
    os.path.join(_CASES_PDF_DIR, "marriot.pdf"),
    os.path.join(_CASES_PDF_DIR, "clearviewAI.pdf"),
    os.path.join(_CASES_PDF_DIR, "grindr.pdf"),
]

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-mpnet-base-v2")
INDEX_CACHE_PATH = os.path.join(_SCRIPT_DIR, "normal_rag_baseline_index.npz")
CHUNK_SIZE = 800
CHUNK_OVERLAP = 200

# Reuse strategy labels/colors from the LLM judge eval
STRATEGY_LABELS = {
    "find_best_path": "Find Best Path",
    "issue_hub": "Issue Hub",
    "reasoning_chain": "Reasoning Chain",
    "find_similar_cases": "Similar Cases",
    "find_from_law": "Find From Law",
    "law_tree_explorer": "Law Tree Explorer",
}

STRATEGY_ORDER = [
    "find_best_path", "issue_hub", "reasoning_chain",
    "find_similar_cases", "find_from_law", "law_tree_explorer",
]

# Max contexts for LLM-as-judge (same as Graph RAG eval)
_MAX_JUDGE_CONTEXTS = 15


# =========================================================================
# Normal RAG Pipeline
# =========================================================================

def load_pdfs(pdf_paths: List[str]) -> str:
    """Load multiple PDFs and concatenate text."""
    import pymupdf
    all_text = ""
    for pdf_path in pdf_paths:
        if not os.path.exists(pdf_path):
            print(f"  ⚠ PDF not found: {pdf_path}")
            continue
        doc = pymupdf.open(pdf_path)
        pdf_name = os.path.basename(pdf_path)
        all_text += f"\n\n=== SOURCE: {pdf_name} ===\n\n"
        for page in doc:
            all_text += page.get_text() + "\n"
        doc.close()
        print(f"  ✓ Loaded {pdf_name}")
    print(f"  Total text: {len(all_text):,} characters")
    return all_text


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[Dict]:
    """Split text into overlapping chunks with sentence-boundary awareness."""
    chunks = []
    start = 0
    chunk_id = 0
    while start < len(text):
        end = start + chunk_size
        if end < len(text):
            search_start = max(end - 100, start)
            last_period = text.rfind(". ", search_start, end + 50)
            last_newline = text.rfind("\n", search_start, end + 50)
            break_point = max(last_period, last_newline)
            if break_point > search_start:
                end = break_point + 1
        chunk_text_str = text[start:end].strip()
        if chunk_text_str:
            chunks.append({
                "text": chunk_text_str,
                "chunk_id": chunk_id,
                "start": start,
                "end": end,
            })
            chunk_id += 1
        start = end - overlap
        if start >= len(text):
            break
    return chunks


def build_index(
    pdf_paths: List[str],
    cache_path: str = INDEX_CACHE_PATH,
    force: bool = False,
) -> Tuple[List[Dict], "np.ndarray"]:
    """Build or load the vector index for PDF chunks."""
    from sentence_transformers import SentenceTransformer

    if not force and os.path.exists(cache_path):
        print(f"  Loading cached index from {cache_path}...")
        data = np.load(cache_path, allow_pickle=True)
        chunks = data["chunks"].tolist()
        embeddings = data["embeddings"]
        print(f"  Loaded {len(chunks)} chunks from cache")
        model = SentenceTransformer(EMBEDDING_MODEL)
        return chunks, embeddings, model

    print(f"  Loading PDFs...")
    text = load_pdfs(pdf_paths)
    print(f"  Chunking (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})...")
    chunks = chunk_text(text)
    print(f"  Created {len(chunks)} chunks")

    model = SentenceTransformer(EMBEDDING_MODEL)
    print(f"  Embedding {len(chunks)} chunks with {EMBEDDING_MODEL}...")
    chunk_texts = [c["text"] for c in chunks]
    embeddings = model.encode(chunk_texts, show_progress_bar=True, batch_size=32)

    np.savez(cache_path, chunks=np.array(chunks, dtype=object), embeddings=embeddings)
    print(f"  Index cached to {cache_path}")
    return chunks, embeddings, model


def retrieve_chunks(
    query: str,
    model,
    chunks: List[Dict],
    embeddings: "np.ndarray",
    top_k: int = 10,
) -> List[Dict]:
    """Retrieve top-k most similar chunks via cosine similarity."""
    query_embedding = model.encode(query)
    scores = np.dot(embeddings, query_embedding) / (
        np.linalg.norm(embeddings, axis=1) * np.linalg.norm(query_embedding) + 1e-10
    )
    top_indices = np.argsort(scores)[::-1][:top_k]
    results = []
    for idx in top_indices:
        chunk = chunks[idx].copy()
        chunk["score"] = float(scores[idx])
        results.append(chunk)
    return results


def generate_answer(query: str, retrieved_chunks: List[Dict], llm) -> str:
    """Generate an answer from retrieved chunks using the LLM."""
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser

    if not retrieved_chunks:
        return "Insufficient context to answer this question."

    parts = []
    for i, chunk in enumerate(retrieved_chunks, 1):
        parts.append(f"[Passage {i}] (score: {chunk.get('score', 0):.3f})\n{chunk['text']}")

    prompt = ChatPromptTemplate.from_template(
        "You are a legal reasoning assistant. Answer the question using ONLY "
        "the provided context passages retrieved from legal documents.\n\n"
        "**Question:**\n{query}\n\n"
        "**Retrieved Passages:**\n{context}\n\n"
        "**Instructions:**\n"
        "1. Answer the question directly using information from the passages.\n"
        "2. Cite specific details, dates, names, and legal provisions from the text.\n"
        "3. If the passages do not contain enough information, state what is missing.\n"
        "4. Structure your answer with clear reasoning.\n\n"
        "**Answer:**"
    )
    chain = prompt | llm | StrOutputParser()

    try:
        return chain.invoke({"query": query, "context": "\n\n".join(parts)})
    except Exception as e:
        print(f"      ⚠ Normal RAG LLM error: {e}")
        return f"Error generating answer: {e}"


# =========================================================================
# Context preparation (reused from Graph RAG eval)
# =========================================================================

def _prepare_contexts_for_judge(contexts: List[str], max_chunks: int = _MAX_JUDGE_CONTEXTS) -> List[str]:
    """Deduplicate and limit contexts for LLM-as-judge evaluation."""
    if not contexts:
        return ["No context available."]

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

    unique.sort(key=len, reverse=True)
    selected = unique[:max_chunks]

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
    """Select the most relevant contexts via TF-IDF similarity."""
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
        return [contexts[i] for i in sorted(ranked_indices)]
    except Exception:
        return sorted(contexts, key=len, reverse=True)[:max_chunks]


# =========================================================================
# RAGAS Faithfulness (same customization as Graph RAG eval)
# =========================================================================

def _customize_ragas_prompts(faithfulness_metric):
    """Customize RAGAS prompts for legal domain evaluation."""
    prompts = faithfulness_metric.get_prompts()

    nli_prompt = prompts["n_l_i_statement_prompt"]
    nli_prompt.instruction = (
        "You are evaluating the faithfulness of statements from a legal analysis answer "
        "against retrieved source context from legal documents. "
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
    """Run RAGAS faithfulness on normal RAG data."""
    if not _HAS_RAGAS:
        print("  ⚠ RAGAS not installed.")
        return [None] * len(data)

    print(f"\n  Running RAGAS faithfulness (normal RAG baseline)...")

    evaluator_llm = LangchainLLMWrapper(
        ChatOpenAI(model="gpt-4o-mini", temperature=0)
    )
    faithfulness_metric = Faithfulness(llm=evaluator_llm)
    _customize_ragas_prompts(faithfulness_metric)
    print("    ✓ Legal-domain prompts applied")

    scores = []
    for i, d in enumerate(data):
        raw_contexts = d.get("contexts", [])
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
    """Run DeepEval faithfulness on normal RAG data."""
    if not _HAS_DEEPEVAL:
        print("  ⚠ DeepEval not installed.")
        return [None] * len(data)

    print("\n  Running DeepEval faithfulness (normal RAG baseline)...")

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
# Load existing Graph RAG results for comparison
# =========================================================================

def load_graph_rag_results(results_path: str) -> Dict[str, Dict]:
    """Load existing Graph RAG LLM judge results for comparison."""
    if not os.path.exists(results_path):
        print(f"  ⚠ Graph RAG results not found at {results_path}")
        return {}
    with open(results_path) as f:
        data = json.load(f)
    return {d["qid"]: d for d in data}


# =========================================================================
# Comparison & Visualization
# =========================================================================

def print_comparison_table(
    normal_data: List[Dict],
    normal_ragas: List,
    normal_deepeval: List,
    graph_results: Dict[str, Dict],
):
    """Print side-by-side comparison of Normal RAG vs Graph RAG faithfulness."""
    print(f"\n{'='*100}")
    print("FAITHFULNESS COMPARISON: NORMAL RAG vs GRAPH RAG")
    print(f"{'='*100}")

    header = (
        f"  {'QID':<6} {'Strategy Group':<18} "
        f"{'NormRAG RAGAS':>14} {'NormRAG Deep':>14} "
        f"{'GraphRAG RAGAS':>15} {'GraphRAG Deep':>14}"
    )
    print(header)
    print(f"  {'-'*82}")

    for i, d in enumerate(normal_data):
        nr = normal_ragas[i] if normal_ragas[i] is not None else float("nan")
        nd = normal_deepeval[i] if normal_deepeval[i] is not None else float("nan")

        gr_data = graph_results.get(d["qid"], {})
        gr = gr_data.get("ragas_faithfulness")
        gd = gr_data.get("deepeval_faithfulness")
        gr = gr if gr is not None else float("nan")
        gd = gd if gd is not None else float("nan")

        nr_str = f"{nr:.4f}" if not np.isnan(nr) else "N/A"
        nd_str = f"{nd:.4f}" if not np.isnan(nd) else "N/A"
        gr_str = f"{gr:.4f}" if not np.isnan(gr) else "N/A"
        gd_str = f"{gd:.4f}" if not np.isnan(gd) else "N/A"

        strat = d.get("strategy_group", "unknown")
        print(
            f"  {d['qid']:<6} {STRATEGY_LABELS.get(strat, strat):<18} "
            f"{nr_str:>14} {nd_str:>14} "
            f"{gr_str:>15} {gd_str:>14}"
        )

    # Per-strategy averages
    print(f"\n  {'─'*82}")
    print(f"  PER-STRATEGY GROUP AVERAGES:")
    print(
        f"  {'Strategy':<18} "
        f"{'NormRAG RAGAS':>14} {'NormRAG Deep':>14} "
        f"{'GraphRAG RAGAS':>15} {'GraphRAG Deep':>14}"
    )
    print(f"  {'-'*76}")

    strat_data = defaultdict(lambda: {"nr": [], "nd": [], "gr": [], "gd": []})
    for i, d in enumerate(normal_data):
        s = d.get("strategy_group", "unknown")
        if normal_ragas[i] is not None:
            strat_data[s]["nr"].append(normal_ragas[i])
        if normal_deepeval[i] is not None:
            strat_data[s]["nd"].append(normal_deepeval[i])
        gr_data = graph_results.get(d["qid"], {})
        if gr_data.get("ragas_faithfulness") is not None:
            strat_data[s]["gr"].append(gr_data["ragas_faithfulness"])
        if gr_data.get("deepeval_faithfulness") is not None:
            strat_data[s]["gd"].append(gr_data["deepeval_faithfulness"])

    for sname in STRATEGY_ORDER:
        sd = strat_data.get(sname)
        if not sd:
            continue
        nr_avg = np.mean(sd["nr"]) if sd["nr"] else float("nan")
        nd_avg = np.mean(sd["nd"]) if sd["nd"] else float("nan")
        gr_avg = np.mean(sd["gr"]) if sd["gr"] else float("nan")
        gd_avg = np.mean(sd["gd"]) if sd["gd"] else float("nan")

        print(
            f"  {STRATEGY_LABELS.get(sname, sname):<18} "
            f"{nr_avg:>14.4f} {nd_avg:>14.4f} "
            f"{gr_avg:>15.4f} {gd_avg:>14.4f}"
        )

    # Overall
    all_nr = [s for s in normal_ragas if s is not None]
    all_nd = [s for s in normal_deepeval if s is not None]
    all_gr = [gr_data.get("ragas_faithfulness") for gr_data in graph_results.values()
              if gr_data.get("ragas_faithfulness") is not None]
    all_gd = [gr_data.get("deepeval_faithfulness") for gr_data in graph_results.values()
              if gr_data.get("deepeval_faithfulness") is not None]

    print(f"\n  {'─'*76}")
    parts = [f"  {'OVERALL':<18}"]
    parts.append(f"{np.mean(all_nr):>14.4f}" if all_nr else f"{'N/A':>14}")
    parts.append(f"{np.mean(all_nd):>14.4f}" if all_nd else f"{'N/A':>14}")
    parts.append(f"{np.mean(all_gr):>15.4f}" if all_gr else f"{'N/A':>15}")
    parts.append(f"{np.mean(all_gd):>14.4f}" if all_gd else f"{'N/A':>14}")
    print("".join(parts))


def plot_comparison(
    normal_data: List[Dict],
    normal_ragas: List,
    normal_deepeval: List,
    graph_results: Dict[str, Dict],
    output_dir: str,
):
    """Generate comparison visualizations: Normal RAG vs Graph RAG."""
    os.makedirs(output_dir, exist_ok=True)

    # ── Chart 1: Per-strategy average comparison (grouped bar) ───────────
    strat_data = defaultdict(lambda: {"nr": [], "nd": [], "gr": [], "gd": []})
    for i, d in enumerate(normal_data):
        s = d.get("strategy_group", "unknown")
        if normal_ragas[i] is not None:
            strat_data[s]["nr"].append(normal_ragas[i])
        if normal_deepeval[i] is not None:
            strat_data[s]["nd"].append(normal_deepeval[i])
        gr_data = graph_results.get(d["qid"], {})
        if gr_data.get("ragas_faithfulness") is not None:
            strat_data[s]["gr"].append(gr_data["ragas_faithfulness"])
        if gr_data.get("deepeval_faithfulness") is not None:
            strat_data[s]["gd"].append(gr_data["deepeval_faithfulness"])

    strat_names = [s for s in STRATEGY_ORDER if s in strat_data]
    if strat_names:
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))

        # RAGAS comparison
        ax = axes[0]
        x = np.arange(len(strat_names))
        width = 0.35
        nr_avgs = [np.mean(strat_data[s]["nr"]) * 100 if strat_data[s]["nr"] else 0 for s in strat_names]
        gr_avgs = [np.mean(strat_data[s]["gr"]) * 100 if strat_data[s]["gr"] else 0 for s in strat_names]
        bars1 = ax.bar(x - width/2, nr_avgs, width, label="Normal RAG", color="#e74c3c", alpha=0.85)
        bars2 = ax.bar(x + width/2, gr_avgs, width, label="Graph RAG", color="#2ecc71", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels([STRATEGY_LABELS.get(s, s) for s in strat_names], fontsize=8, rotation=20, ha="right")
        ax.set_ylabel("RAGAS Faithfulness (%)", fontsize=11)
        ax.set_ylim(0, 110)
        ax.set_title("RAGAS Faithfulness\nNormal RAG vs Graph RAG", fontsize=12, fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        # Add value labels
        for bar in bars1:
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width()/2., h + 1, f'{h:.0f}', ha='center', va='bottom', fontsize=7)
        for bar in bars2:
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width()/2., h + 1, f'{h:.0f}', ha='center', va='bottom', fontsize=7)

        # DeepEval comparison
        ax = axes[1]
        nd_avgs = [np.mean(strat_data[s]["nd"]) * 100 if strat_data[s]["nd"] else 0 for s in strat_names]
        gd_avgs = [np.mean(strat_data[s]["gd"]) * 100 if strat_data[s]["gd"] else 0 for s in strat_names]
        bars1 = ax.bar(x - width/2, nd_avgs, width, label="Normal RAG", color="#e74c3c", alpha=0.85)
        bars2 = ax.bar(x + width/2, gd_avgs, width, label="Graph RAG", color="#2ecc71", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels([STRATEGY_LABELS.get(s, s) for s in strat_names], fontsize=8, rotation=20, ha="right")
        ax.set_ylabel("DeepEval Faithfulness (%)", fontsize=11)
        ax.set_ylim(0, 110)
        ax.set_title("DeepEval Faithfulness\nNormal RAG vs Graph RAG", fontsize=12, fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        for bar in bars1:
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width()/2., h + 1, f'{h:.0f}', ha='center', va='bottom', fontsize=7)
        for bar in bars2:
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width()/2., h + 1, f'{h:.0f}', ha='center', va='bottom', fontsize=7)

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "baseline_vs_graphrag_by_strategy.png"),
                    dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  📊 Saved: baseline_vs_graphrag_by_strategy.png")

    # ── Chart 2: Overall average comparison (simple bar) ─────────────────
    all_nr = [s for s in normal_ragas if s is not None]
    all_nd = [s for s in normal_deepeval if s is not None]
    all_gr = [graph_results[qid]["ragas_faithfulness"]
              for qid in graph_results
              if graph_results[qid].get("ragas_faithfulness") is not None]
    all_gd = [graph_results[qid]["deepeval_faithfulness"]
              for qid in graph_results
              if graph_results[qid].get("deepeval_faithfulness") is not None]

    fig, ax = plt.subplots(figsize=(8, 6))
    labels = ["RAGAS", "DeepEval"]
    normal_avgs = [
        np.mean(all_nr) * 100 if all_nr else 0,
        np.mean(all_nd) * 100 if all_nd else 0,
    ]
    graph_avgs = [
        np.mean(all_gr) * 100 if all_gr else 0,
        np.mean(all_gd) * 100 if all_gd else 0,
    ]

    x = np.arange(len(labels))
    width = 0.3
    bars1 = ax.bar(x - width/2, normal_avgs, width, label="Normal RAG", color="#e74c3c", alpha=0.85)
    bars2 = ax.bar(x + width/2, graph_avgs, width, label="Graph RAG", color="#2ecc71", alpha=0.85)

    for bar in bars1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., h + 1, f'{h:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    for bar in bars2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., h + 1, f'{h:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylabel("Average Faithfulness (%)", fontsize=12)
    ax.set_ylim(0, 115)
    ax.set_title("Overall Faithfulness: Normal RAG vs Graph RAG",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "baseline_vs_graphrag_overall.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📊 Saved: baseline_vs_graphrag_overall.png")

    # ── Chart 3: Per-question scatter (Normal RAG vs Graph RAG) ──────────
    paired_ragas = []
    paired_deepeval = []
    for i, d in enumerate(normal_data):
        gr_data = graph_results.get(d["qid"], {})
        if normal_ragas[i] is not None and gr_data.get("ragas_faithfulness") is not None:
            paired_ragas.append((normal_ragas[i], gr_data["ragas_faithfulness"], d["qid"]))
        if normal_deepeval[i] is not None and gr_data.get("deepeval_faithfulness") is not None:
            paired_deepeval.append((normal_deepeval[i], gr_data["deepeval_faithfulness"], d["qid"]))

    if paired_ragas or paired_deepeval:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        for ax, pairs, title in [
            (axes[0], paired_ragas, "RAGAS Faithfulness"),
            (axes[1], paired_deepeval, "DeepEval Faithfulness"),
        ]:
            if pairs:
                nx, gx, qids = zip(*pairs)
                ax.scatter(nx, gx, c="#3498db", s=60, alpha=0.7, edgecolors="white")
                ax.plot([0, 1], [0, 1], "k--", alpha=0.3, label="y=x (equal)")
                for xi, yi, qid in zip(nx, gx, qids):
                    ax.annotate(qid, (xi, yi), fontsize=6, alpha=0.7,
                                xytext=(3, 3), textcoords="offset points")
            ax.set_xlabel("Normal RAG", fontsize=11)
            ax.set_ylabel("Graph RAG", fontsize=11)
            ax.set_title(title, fontsize=12, fontweight="bold")
            ax.set_xlim(-0.05, 1.05)
            ax.set_ylim(-0.05, 1.05)
            ax.legend(fontsize=9)
            ax.grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "baseline_vs_graphrag_scatter.png"),
                    dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  📊 Saved: baseline_vs_graphrag_scatter.png")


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
        description="Normal RAG Baseline — RAGAS & DeepEval Faithfulness Evaluation"
    )
    parser.add_argument("--k", type=int, default=1,
                        help="Number of questions per strategy group (default=1)")
    parser.add_argument("--top-k", type=int, default=10,
                        help="Number of chunks to retrieve (default=10)")
    parser.add_argument("--ragas-only", action="store_true",
                        help="Only run RAGAS (skip DeepEval)")
    parser.add_argument("--deepeval-only", action="store_true",
                        help="Only run DeepEval (skip RAGAS)")
    parser.add_argument("--force-reindex", action="store_true",
                        help="Force re-indexing of PDFs (ignore cache)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory for charts and results")
    args = parser.parse_args()

    k = max(1, min(5, args.k))
    top_k_chunks = args.top_k
    run_ragas = not args.deepeval_only
    run_deepeval = not args.ragas_only

    output_dir = args.output_dir or os.path.join(_SCRIPT_DIR, "analysis_output", "normal_rag_baseline")
    os.makedirs(output_dir, exist_ok=True)

    # Check library availability
    if run_ragas and not _HAS_RAGAS:
        print("⚠ RAGAS not installed. Install with: pip install ragas datasets langchain-openai")
        run_ragas = False
    if run_deepeval and not _HAS_DEEPEVAL:
        print("⚠ DeepEval not installed. Install with: pip install deepeval")
        run_deepeval = False
    if not run_ragas and not run_deepeval:
        print("✗ Neither RAGAS nor DeepEval is available.")
        return

    # ── Load existing Graph RAG results for comparison ───────────────────
    graph_results_path = os.path.join(
        _SCRIPT_DIR, "analysis_output", "llm_judge", "llm_judge_results.json"
    )
    graph_results = load_graph_rag_results(graph_results_path)
    if graph_results:
        print(f"  ✓ Loaded {len(graph_results)} Graph RAG results for comparison")

    # ── Build normal RAG index ───────────────────────────────────────────
    print(f"\n{'='*70}")
    print("NORMAL RAG BASELINE — FAITHFULNESS EVALUATION")
    print(f"{'='*70}")
    print(f"  k = {k} questions per strategy group")
    print(f"  top_k = {top_k_chunks} chunks per query")
    print(f"  RAGAS: {'✓' if run_ragas else '✗'}")
    print(f"  DeepEval: {'✓' if run_deepeval else '✗'}")
    print(f"  Output: {output_dir}")

    print(f"\n  Building Normal RAG index...")
    chunks, embeddings, embed_model = build_index(
        PDF_PATHS, cache_path=INDEX_CACHE_PATH, force=args.force_reindex
    )

    # ── Initialize LLM ──────────────────────────────────────────────────
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    # ── Select questions (same as Graph RAG eval) ────────────────────────
    selected = []
    for sname in STRATEGY_ORDER:
        qids = STRATEGY_QUESTIONS.get(sname, [])[:k]
        for qid in qids:
            q = _get_question_by_id(qid)
            if q:
                selected.append((q, sname))

    # ── Run normal RAG queries ───────────────────────────────────────────
    print(f"\n  Running {len(selected)} normal RAG queries...")
    data = []
    for i, (q, strategy_group) in enumerate(selected, 1):
        print(f"  [{i}/{len(selected)}] {q['id']}: {q['question'][:80]}...")
        t0 = time.time()
        retrieved = retrieve_chunks(q["question"], embed_model, chunks, embeddings, top_k=top_k_chunks)
        answer = generate_answer(q["question"], retrieved, llm)
        elapsed = time.time() - t0

        contexts = [c["text"] for c in retrieved]
        data.append({
            "qid": q["id"],
            "question": q["question"],
            "strategy_group": strategy_group,
            "answer": answer,
            "contexts": contexts,
            "elapsed_s": round(elapsed, 2),
            "num_chunks": len(retrieved),
        })
        print(f"    → {len(answer)} chars, {len(retrieved)} chunks, {elapsed:.1f}s")

    if not data:
        print("✗ No data to evaluate.")
        return

    # ── Run LLM-as-Judge evaluations ─────────────────────────────────────
    ragas_scores = [None] * len(data)
    deepeval_scores = [None] * len(data)

    if run_ragas:
        ragas_scores = run_ragas_faithfulness(data)
    if run_deepeval:
        deepeval_scores = run_deepeval_faithfulness(data)

    # ── Print comparison ─────────────────────────────────────────────────
    print_comparison_table(data, ragas_scores, deepeval_scores, graph_results)

    # ── Generate charts ──────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("GENERATING VISUALIZATIONS")
    print(f"{'='*70}")
    plot_comparison(data, ragas_scores, deepeval_scores, graph_results, output_dir)

    # ── Save detailed results ────────────────────────────────────────────
    output_data = []
    for i, d in enumerate(data):
        output_data.append({
            "qid": d["qid"],
            "question": d["question"],
            "strategy_group": d["strategy_group"],
            "answer_preview": d["answer"][:500] if d.get("answer") else "",
            "num_chunks": d["num_chunks"],
            "elapsed_s": d["elapsed_s"],
            "ragas_faithfulness": ragas_scores[i],
            "deepeval_faithfulness": deepeval_scores[i],
        })

    json_out = os.path.join(output_dir, "normal_rag_baseline_results.json")
    with open(json_out, "w") as f:
        json.dump(output_data, f, indent=2, default=str)
    print(f"\n📄 Results saved to {json_out}")

    # ── Quick summary ────────────────────────────────────────────────────
    valid_r = [s for s in ragas_scores if s is not None]
    valid_d = [s for s in deepeval_scores if s is not None]
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    if valid_r:
        print(f"  Normal RAG RAGAS avg:    {np.mean(valid_r):.4f}")
    if valid_d:
        print(f"  Normal RAG DeepEval avg: {np.mean(valid_d):.4f}")
    if graph_results:
        gr_ragas = [v["ragas_faithfulness"] for v in graph_results.values() if v.get("ragas_faithfulness") is not None]
        gr_deep = [v["deepeval_faithfulness"] for v in graph_results.values() if v.get("deepeval_faithfulness") is not None]
        if gr_ragas:
            print(f"  Graph RAG RAGAS avg:     {np.mean(gr_ragas):.4f}")
        if gr_deep:
            print(f"  Graph RAG DeepEval avg:  {np.mean(gr_deep):.4f}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
