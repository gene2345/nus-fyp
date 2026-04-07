#!/usr/bin/env python3
"""
CLI runner for GraphRAG strategies.

Usage examples:
    # Run with defaults (issue_hub strategy, top_paths=1)
    python run_query.py "What is the right to erasure under GDPR?"

    # Pick a strategy
    python run_query.py "Compare cases on data breach notification" --strategy find_similar_cases

    # Control how many paths / entry nodes
    python run_query.py "Article 17 right to be forgotten" --strategy law_tree_explorer --top-paths 3

    # List available strategies
    python run_query.py --list-strategies

Available strategies:
    basic, find_best_path, issue_hub, reasoning_chain,
    find_similar_cases, find_from_law, law_tree_explorer
"""

import os
import sys
import argparse
import json
from dotenv import load_dotenv

# Load .env from project root
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
load_dotenv(os.path.join(_PROJECT_ROOT, ".env"))

from graph_rag import LegalGraphRAG
from models import SearchStrategy


def _build_rag() -> LegalGraphRAG:
    """Instantiate LegalGraphRAG from environment variables (same logic as platform/app.py)."""
    neo4j_uri = os.getenv("NEO4J_URI", "neo4j://localhost:7687")
    neo4j_user = os.getenv("NEO4J_USER", "neo4j")
    neo4j_password = os.getenv("NEO4J_PASSWORD", "")
    law_lancedb_path = os.getenv("LAW_LANCEDB_PATH", "db/law_nodes")
    law_lancedb_table = os.getenv("LAW_LANCEDB_TABLE", "law_nodes_gdpr")
    case_lancedb_path = os.getenv("CASE_LANCEDB_PATH", "db/case_nodes")

    case_tables = {
        "facts": os.getenv("CASE_LANCEDB_TABLE_FACTS", "case_nodes_facts"),
        "rules": os.getenv("CASE_LANCEDB_TABLE_RULES", "case_nodes_rules"),
        "issues": os.getenv("CASE_LANCEDB_TABLE_ISSUES", "case_nodes_issues"),
        "interpretations": os.getenv("CASE_LANCEDB_TABLE_INTERPRETATIONS", "case_nodes_interpretations"),
        "applications": os.getenv("CASE_LANCEDB_TABLE_APPLICATIONS", "case_nodes_applications"),
        "conclusions": os.getenv("CASE_LANCEDB_TABLE_CONCLUSIONS", "case_nodes_conclusions"),
        "masters": os.getenv("CASE_LANCEDB_TABLE_MASTERS", "case_nodes_masters"),
    }

    # Resolve relative paths from project root
    if not os.path.isabs(law_lancedb_path):
        law_lancedb_path = os.path.normpath(os.path.join(_PROJECT_ROOT, law_lancedb_path))
    if not os.path.isabs(case_lancedb_path):
        case_lancedb_path = os.path.normpath(os.path.join(_PROJECT_ROOT, case_lancedb_path))

    print(f"[init] Neo4j       : {neo4j_uri}")
    print(f"[init] Law LanceDB : {law_lancedb_path}")
    print(f"[init] Case LanceDB: {case_lancedb_path}")
    print()

    return LegalGraphRAG(
        neo4j_uri=neo4j_uri,
        neo4j_user=neo4j_user,
        neo4j_password=neo4j_password,
        law_lancedb_path=law_lancedb_path,
        law_lancedb_table=law_lancedb_table,
        case_lancedb_path=case_lancedb_path,
        case_lancedb_tables=case_tables,
        openai_api_key=os.getenv("OPENAI_API_KEY"),
    )


def main():
    strategy_names = [s.value for s in SearchStrategy]

    parser = argparse.ArgumentParser(
        description="Run a GraphRAG strategy query from the terminal.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("query", nargs="?", help="Natural-language legal query")
    parser.add_argument(
        "-s", "--strategy",
        choices=strategy_names,
        default="issue_hub",
        help=f"Search strategy (default: issue_hub). Choices: {', '.join(strategy_names)}",
    )
    parser.add_argument(
        "-p", "--top-paths",
        type=int,
        default=1,
        help="Number of starting / entry nodes or output paths (default: 1)",
    )
    parser.add_argument(
        "-k", "--top-k",
        type=int,
        default=5,
        help="Number of seed nodes for vector search (default: 5, used by BASIC strategy)",
    )
    parser.add_argument(
        "--list-strategies",
        action="store_true",
        help="List available strategies and exit",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Skip the LLM answer step (useful for testing graph traversal only)",
    )
    parser.add_argument(
        "-o", "--output",
        type=str,
        default=None,
        help="Save full result as JSON to this file path",
    )

    args = parser.parse_args()

    # --list-strategies
    if args.list_strategies:
        print("Available strategies:")
        for s in SearchStrategy:
            print(f"  {s.value:25s}")
        return

    if not args.query:
        parser.error("Please provide a query, or use --list-strategies.")

    # Confirm config before running (same pattern as law/case insertion)
    strategy_enum = SearchStrategy(args.strategy)
    print("=" * 60)
    print("GraphRAG CLI Query")
    print("=" * 60)
    print(f"  Query      : {args.query}")
    print(f"  Strategy   : {strategy_enum.value}")
    print(f"  Top paths  : {args.top_paths}")
    print(f"  Top K      : {args.top_k}")
    print(f"  Skip LLM   : {args.no_llm}")
    print(f"  Neo4j URI  : {os.getenv('NEO4J_URI', 'neo4j://localhost:7687')}")
    print(f"  Law DB     : {os.getenv('LAW_LANCEDB_PATH', 'db/law_nodes')}")
    print(f"  Case DB    : {os.getenv('CASE_LANCEDB_PATH', 'db/case_nodes')}")
    print("=" * 60)

    confirm = input("\nProceed? [Y/n] ").strip().lower()
    if confirm not in ("", "y", "yes"):
        print("Aborted.")
        return

    # Build RAG instance
    rag = _build_rag()

    # Run query
    result = rag.query(
        user_query=args.query,
        top_k=args.top_k,
        strategy=strategy_enum,
        top_paths=args.top_paths,
    )

    # Print results
    print("\n" + "=" * 60)
    print("LLM RESPONSE")
    print("=" * 60)
    print(result.llm_response)

    print("\n" + "=" * 60)
    print("EXPLORATION STATS")
    print("=" * 60)
    # Filter out large nested structures for cleaner terminal output
    for k, v in result.exploration_stats.items():
        if k == "exploration_graph":
            print(f"  {k}: [{len(v)} nodes]")
        else:
            print(f"  {k}: {v}")

    print(f"\n  Relevant nodes returned: {len(result.relevant_nodes)}")
    print(f"  Graph paths returned   : {len(result.graph_paths)}")

    # Save JSON if requested
    if args.output:
        out = {
            "query": result.query,
            "strategy": result.strategy_used,
            "llm_response": result.llm_response,
            "exploration_stats": {
                k: v for k, v in result.exploration_stats.items()
                if k != "exploration_graph"
            },
            "exploration_path": result.exploration_path,
            "relevant_nodes": [n.dict() for n in result.relevant_nodes],
            "raw_paths": result.raw_paths,
        }
        with open(args.output, "w") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print(f"\n✅ Full result saved to {args.output}")

    # Cleanup
    rag.driver.close()
    print("\nDone.")


if __name__ == "__main__":
    main()
