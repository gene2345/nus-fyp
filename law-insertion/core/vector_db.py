"""
Vector Database (LanceDB) Operations for Law Insertion System.

Handles embedding generation, vector search, node insertion, and duplicate
detection via title + content similarity.

Classes:
    LawNodeRetriever  — vector search for parent candidates, filtered by hierarchy
    DuplicateDetector — prevents redundant graph construction via similarity check
"""

from typing import List, Optional

import numpy as np
import lancedb
from sentence_transformers import SentenceTransformer

from core.models import HIERARCHY_DICT


# ============================================================================
# Helper Functions — Embeddings
# ============================================================================

_sbert_model: Optional[SentenceTransformer] = None


def _get_model() -> SentenceTransformer:
    """Return (and lazily load) the shared SentenceTransformer model."""
    global _sbert_model
    if _sbert_model is None:
        _sbert_model = SentenceTransformer("all-mpnet-base-v2", device="cpu")
    return _sbert_model


def get_embedding(text: str) -> np.ndarray:
    """Generate an embedding vector for the given text."""
    return _get_model().encode(text or "", batch_size=16)


# ============================================================================
# Helper Functions — LanceDB Operations
# ============================================================================

def query_lancedb(
    db: lancedb.DBConnection,
    table_name: str,
    query_text: str,
    top_k: int = 5,
    node_type: Optional[str] = None,
) -> List[dict]:
    """
    Search LanceDB for the most similar nodes, optionally filtered by
    the hierarchy-allowed parent types.

    Args:
        db: Open LanceDB connection.
        table_name: Name of the LanceDB table.
        query_text: Text to embed and search for.
        top_k: Number of results to return.
        node_type: If provided, restrict results to types that are valid
                   parents of this type according to HIERARCHY_DICT.

    Returns:
        List of dicts with ``uuid`` and ``title`` keys.
    """
    table = db.open_table(table_name)
    query_embedding = get_embedding(query_text)

    allowed_types = HIERARCHY_DICT.get(node_type, []) if node_type else []

    if allowed_types:
        types_str = ", ".join(f"'{t}'" for t in allowed_types)
        where_clause = f"type IN ({types_str})"
        print(f"Filtering by: {where_clause}")
        results = (
            table.search(query_embedding, vector_column_name="embedding")
            .metric("cosine")
            .where(where_clause)
            .limit(top_k)
        )
    else:
        results = (
            table.search(query_embedding, vector_column_name="embedding")
            .metric("cosine")
            .limit(top_k)
        )

    results_df = results.to_pandas()
    return [{"uuid": row["uuid"], "title": row["title"]} for _, row in results_df.iterrows()]


def insert_nodes_with_embeddings(
    db: lancedb.DBConnection, table_name: str, nodes: List[dict]
) -> None:
    """
    Append nodes (with pre-computed embeddings) to a LanceDB table.

    Args:
        db: Open LanceDB connection.
        table_name: Target table name.
        nodes: List of node dicts, each containing ``uuid``, ``title``,
               ``content``, ``type``, and ``embedding``.
    """
    table = db.open_table(table_name)
    data = [
        {
            "uuid": n["uuid"],
            "title": n["title"],
            "content": n["content"],
            "type": n["type"],
            "embedding": [np.float32(x) for x in n["embedding"]],
        }
        for n in nodes
    ]
    table.add(data)
    print(f"Inserted {len(nodes)} nodes into RAG db {table_name}")


def is_database_empty(db: lancedb.DBConnection, table_name: str) -> bool:
    """Return True if the table does not exist or has zero rows."""
    try:
        table = db.open_table(table_name)
        return len(table.to_pandas()) == 0
    except Exception:
        return True


# ============================================================================
# LawNodeRetriever — Vector Search for Parent Candidates
# ============================================================================

class LawNodeRetriever:
    """
    Retrieves candidate parent nodes from LanceDB using vector similarity
    search, constrained by the hierarchy schema (HIERARCHY_DICT).

    Performs vector similarity search over the vector database to retrieve
    the top-k candidate parent nodes, constrained by the hierarchy schema.
    """

    def __init__(self, db: lancedb.DBConnection, table_name: str, top_k: int = 5):
        self._db = db
        self._table_name = table_name
        self._top_k = top_k

    def retrieve(self, query_text: str, node_type: Optional[str] = None) -> List[dict]:
        """
        Search for the most similar nodes, filtered by allowed parent types.

        Args:
            query_text: Text to embed and search for.
            node_type: If provided, restrict results to types that are valid
                       parents of this type according to HIERARCHY_DICT.

        Returns:
            List of dicts with ``uuid`` and ``title`` keys.
        """
        return query_lancedb(self._db, self._table_name, query_text, self._top_k, node_type)


# ============================================================================
# DuplicateDetector — Duplicate Detection
# ============================================================================

class DuplicateDetector:
    """
    Detects duplicate nodes before insertion by comparing new nodes against
    existing nodes using title + content similarity.

    Prevents redundant graph construction by performing vector similarity
    search and checking if a highly similar node already exists.
    """

    DEFAULT_SIMILARITY_THRESHOLD = 0.95

    def __init__(
        self,
        db: lancedb.DBConnection,
        table_name: str,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    ):
        self._db = db
        self._table_name = table_name
        self._threshold = similarity_threshold

    def is_duplicate(self, node: dict) -> bool:
        """
        Check whether a node is a duplicate of an existing node.

        A node is considered duplicate if:
          1. The top-1 match has cosine similarity >= threshold, AND
          2. The top-1 match has the same node type.

        Args:
            node: Dict with ``title``, ``content``, and ``type`` keys.

        Returns:
            True if the node is a duplicate and should be skipped.
        """
        try:
            table = self._db.open_table(self._table_name)
        except Exception:
            return False

        query_text = (node.get("title", "") + " " + node.get("content", "")).strip()
        if not query_text:
            return False

        query_embedding = get_embedding(query_text)

        try:
            results = (
                table.search(query_embedding, vector_column_name="embedding")
                .metric("cosine")
                .limit(1)
                .to_pandas()
            )
        except Exception:
            return False

        if results.empty:
            return False

        top_row = results.iloc[0]
        cosine_distance = top_row.get("_distance", 2.0)
        similarity = 1.0 - cosine_distance

        same_type = top_row.get("type", "") == node.get("type", "")
        is_dup = similarity >= self._threshold and same_type

        if is_dup:
            print(
                f"   ⚠ DUPLICATE DETECTED: '{node.get('title', '')[:50]}' "
                f"(similarity={similarity:.3f}, type={node.get('type', '')})"
                f" — matches existing '{top_row.get('title', '')[:50]}'"
            )

        return is_dup

    def filter_duplicates(self, nodes: List[dict]) -> List[dict]:
        """
        Filter out duplicate nodes from a list.

        Args:
            nodes: List of node dicts to check.

        Returns:
            List of non-duplicate nodes.
        """
        unique_nodes = []
        for node in nodes:
            if not self.is_duplicate(node):
                unique_nodes.append(node)
        skipped = len(nodes) - len(unique_nodes)
        if skipped > 0:
            print(f"   Duplicate detection: skipped {skipped}/{len(nodes)} duplicate nodes")
        return unique_nodes
