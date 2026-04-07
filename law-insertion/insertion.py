"""
Law Insertion Pipeline — Main Workflow.

Provides the LawNodeInserter class that orchestrates the end-to-end process of:
  1. Extracting and chunking a legal PDF (via pdf_parser)
  2. Classifying chunks into hierarchical law nodes via LegalStructureParser
  3. Detecting duplicates via DuplicateDetector
  4. Finding parent nodes using LawNodeRetriever + Neo4jNeighborhoodFetcher + ParentChildDecider
  5. Inserting the resulting tree into Neo4j and LanceDB

Usage:
    python insertion.py                       # Run with config.py defaults
    python insertion.py --pdf path/to/law.pdf # Override PDF path
"""

import uuid
from typing import List, Optional

import numpy as np
import lancedb
from neo4j import GraphDatabase

# Internal modules live in core/ — see core/__init__.py for the full public API.
# If you need to add a new component, put it in core/ and re-export from core/__init__.py.
from core.pdf_parser import extract_text_and_chunk
from core.llm_chains import LegalStructureParser, ParentChildDecider
from core.vector_db import (
    get_embedding, insert_nodes_with_embeddings,
    is_database_empty, LawNodeRetriever, DuplicateDetector,
)
from core.graph_db import (
    insert_lawnode, insert_tree_parent, Neo4jNeighborhoodFetcher,
)


# ============================================================================
# Helper Functions — Node Utilities
# ============================================================================

def assign_uuids(node: dict) -> dict:
    """Recursively assign UUIDs to a node and all its children."""
    node["uuid"] = str(uuid.uuid4())
    for child in node.get("children", []):
        assign_uuids(child)
    return node


def flatten_nodes(nodes: List[dict]) -> List[dict]:
    """Flatten a hierarchical node list into a single flat list."""
    flat: List[dict] = []
    for node in nodes:
        flat.append(node)
        flat.extend(flatten_nodes(node.get("children", [])))
    return flat


def print_lawnode_dict(node: dict, depth: int = 0) -> None:
    """Pretty-print a single node tree."""
    indent = "  " * depth
    title = node.get("title", "<no title>")
    content = (node.get("content") or "").strip().replace("\n", " ")
    snippet = (content[:100] + "...") if len(content) > 100 else content
    print(f"{indent}- {title} (depth {depth}) (type {node.get('type', '')})")
    print(f"{indent}  ↳ {snippet}")
    for child in node.get("children", []):
        print_lawnode_dict(child, depth + 1)


def print_lawnode(result: list) -> None:
    """Print a list of law nodes."""
    for item in result:
        print_lawnode_dict(item)


# ============================================================================
# Main Workflow — LawNodeInserter
# ============================================================================

class LawNodeInserter:
    """
    Orchestrates the full law insertion pipeline: parsing, duplicate detection,
    parent matching, and dual-database insertion.

    Internally composes:
      - LegalStructureParser  — LLM-based hierarchy identification
      - LawNodeRetriever      — vector search for parent candidates
      - Neo4jNeighborhoodFetcher — 1-hop structural context from Neo4j
      - ParentChildDecider    — LLM-based parent selection
      - DuplicateDetector     — title+content similarity deduplication
    """

    def __init__(
        self,
        openai_api_key: str,
        lancedb_path: str,
        lancedb_table: str,
        neo4j_uri: str,
        neo4j_user: str,
        neo4j_password: str,
        top_k: int = 5,
        duplicate_threshold: float = 0.92,
    ):
        self._openai_api_key = openai_api_key
        self._lancedb_path = lancedb_path
        self._lancedb_table = lancedb_table
        self._neo4j_uri = neo4j_uri
        self._neo4j_user = neo4j_user
        self._neo4j_password = neo4j_password
        self._top_k = top_k
        self._duplicate_threshold = duplicate_threshold

        # Initialize LLM components
        self._parser = LegalStructureParser(openai_api_key)
        self._parent_decider = ParentChildDecider(openai_api_key)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process_chunks(
        self,
        chunks: List[str],
        document_name: str = "DOCUMENT",
    ) -> None:
        """
        End-to-end pipeline: classify every chunk and insert into the graph.
        On the first run (empty database) a synthetic root node is created first.

        Args:
            chunks: List of text chunks (from pdf_parser.extract_text_and_chunk).
            document_name: Name of the document (used for the root node title).
        """
        if not chunks:
            print("No chunks to process")
            return

        db = lancedb.connect(self._lancedb_path)
        if is_database_empty(db, self._lancedb_table):
            print("\nFIRST RUN DETECTED — Creating fake root node")
            self._create_root_node(document_name)

        print(f"\nPROCESSING {len(chunks)} CHUNKS")

        for chunk_idx, chunk in enumerate(chunks):
            print(f"\n{'#' * 70}")
            print(f"# CHUNK {chunk_idx + 1}/{len(chunks)}")
            print(f"{'#' * 70}")

            # Step 1: LegalStructureParser — parse chunk into hierarchy
            result = self._parser.parse(chunk)
            print(f"Parsed into {len(result)} top-level nodes")
            print_lawnode(result)

            # Step 2-5: Insert with parent matching + duplicate detection
            self._process_nodes(result)

        print("\n" + "=" * 70)
        print("ALL CHUNKS PROCESSED SUCCESSFULLY")
        print("=" * 70)

    # ------------------------------------------------------------------
    # Internal Pipeline Steps
    # ------------------------------------------------------------------

    def _create_root_node(self, document_name: str = "DOCUMENT") -> str:
        """
        Create a synthetic root "Act" node so that every subsequent chunk
        can find at least one parent candidate.

        Returns:
            UUID of the created root node.
        """
        print("\n" + "=" * 70)
        print("CREATING FAKE ROOT PARENT NODE")
        print("=" * 70)

        db = lancedb.connect(self._lancedb_path)
        driver = GraphDatabase.driver(self._neo4j_uri, auth=(self._neo4j_user, self._neo4j_password))

        try:
            root_uuid = str(uuid.uuid4())
            root_node = {
                "uuid": root_uuid,
                "title": f"{document_name.upper()} ACT",
                "content": f"Root node for {document_name} document. This is the highest level in the hierarchy.",
                "type": "Act",
                "children": [],
            }

            print(f"\n📌 Creating root parent node: '{root_node['title']}'")
            print(f"   UUID: {root_uuid}")

            root_node["embedding"] = get_embedding(root_node["title"] + " " + root_node["content"])

            try:
                db.open_table(self._lancedb_table)
                insert_nodes_with_embeddings(db, self._lancedb_table, [root_node])
            except Exception:
                print(f"Creating new LanceDB table: {self._lancedb_table}")
                db.create_table(
                    self._lancedb_table,
                    [
                        {
                            "uuid": root_node["uuid"],
                            "title": root_node["title"],
                            "content": root_node["content"],
                            "type": root_node["type"],
                            "embedding": [np.float32(x) for x in root_node["embedding"]],
                        }
                    ],
                )

            with driver.session() as session:
                session.execute_write(insert_lawnode, root_node, parent_uuid=None)
            print(f"✓ Root node inserted into Neo4j")

            return root_uuid
        finally:
            driver.close()

    def _process_nodes(self, nodes: List[dict]) -> None:
        """
        For each top-level node:
          1. Run duplicate detection (DuplicateDetector)
          2. Vector-search for parent candidates (LawNodeRetriever)
          3. Retrieve 1-hop neighbourhoods (Neo4jNeighborhoodFetcher)
          4. Ask the LLM to pick the best parent (ParentChildDecider)
          5. Insert the entire subtree into both databases
        """
        print("\n" + "=" * 70)
        print("PROCESSING NODES (Duplicate detection + Parent matching)")
        print("=" * 70)

        db = lancedb.connect(self._lancedb_path)
        driver = GraphDatabase.driver(self._neo4j_uri, auth=(self._neo4j_user, self._neo4j_password))

        # Initialize component classes for this batch
        retriever = LawNodeRetriever(db, self._lancedb_table, self._top_k)
        neighborhood_fetcher = Neo4jNeighborhoodFetcher(driver)
        duplicate_detector = DuplicateDetector(db, self._lancedb_table, self._duplicate_threshold)

        try:
            for idx, item in enumerate(nodes):
                print(f"\n{'-' * 60}")
                print(f"Processing candidate node {idx + 1}/{len(nodes)}")
                print(f"Title: {item['title'][:50]}...")
                print(f"Type: {item['type']}")

                # Step 1: Duplicate detection
                print(f"\n1. Running duplicate detection...")
                if duplicate_detector.is_duplicate(item):
                    print(f"   ✗ Skipping duplicate node: '{item['title'][:50]}'")
                    continue
                print(f"   ✓ Node is unique — proceeding with insertion")

                content = item["title"] + " " + item["content"]
                node_type = item["type"]

                # Step 2: LawNodeRetriever — vector search for potential parents
                print(f"\n2. Searching for potential parent nodes (type: {node_type})...")
                top_matches = retriever.retrieve(content, node_type)

                if not top_matches:
                    print("   No potential parents found — inserting as root node")
                    parent_uuid = None
                else:
                    print(f"   Found {len(top_matches)} potential parent candidates")

                    # Step 3: Neo4jNeighborhoodFetcher — retrieve 1-hop context
                    print("\n3. Retrieving neighbourhood context from Neo4j...")
                    kb_dicts = neighborhood_fetcher.fetch(top_matches)

                    # Step 4: ParentChildDecider — LLM decides best parent
                    print("\n4. Using LLM to determine best parent match...")
                    raw = self._parent_decider.decide(
                        current_node_title=item["title"],
                        current_node_type=node_type,
                        current_node_content=content,
                        neighborhoods=kb_dicts,
                    )
                    parent_uuid = raw["parent_uuid"] if raw["decision"] == "child" else None

                    if parent_uuid:
                        print(f"   ✓ Matched to parent: {raw.get('parent_title', 'Unknown')}")
                    else:
                        print("   ✗ No suitable parent found — inserting as root node")

                # Step 5: Assign UUIDs, generate embeddings, and insert
                print("\n5. Assigning UUIDs and generating embeddings...")
                assign_uuids(item)
                all_nodes = flatten_nodes([item])

                for n in all_nodes:
                    n["embedding"] = get_embedding(n.get("content") or n.get("title", ""))
                print(f"   Generated embeddings for {len(all_nodes)} nodes")

                # Insert into databases
                print("\n6. Inserting into databases...")
                if all_nodes:
                    insert_nodes_with_embeddings(db, self._lancedb_table, all_nodes)
                insert_tree_parent(item, parent_uuid, driver)
                print(f"   ✓ Inserted subgraph with {len(all_nodes)} nodes")

        finally:
            driver.close()


# ============================================================================
# Backward-compatible Free Function (used by app.py)
# ============================================================================
# IMPORTANT: The web platform (app.py) calls this free function, NOT the class directly.
# If you change the signature here, you must also update app.py's _run_law_insertion().

def process_chunks(
    chunks: List[str],
    openai_api_key: str,
    lancedb_path: str,
    lancedb_table: str,
    neo4j_uri: str,
    neo4j_user: str,
    neo4j_password: str,
    document_name: str = "DOCUMENT",
) -> None:
    """
    Backward-compatible wrapper around LawNodeInserter.process_chunks().
    Allows existing callers (e.g. app.py) to continue using the same
    function signature without modification.
    """
    inserter = LawNodeInserter(
        openai_api_key=openai_api_key,
        lancedb_path=lancedb_path,
        lancedb_table=lancedb_table,
        neo4j_uri=neo4j_uri,
        neo4j_user=neo4j_user,
        neo4j_password=neo4j_password,
    )
    inserter.process_chunks(chunks, document_name=document_name)


# ============================================================================
# Entry Point
# ============================================================================

if __name__ == "__main__":
    from config import (
        OPENAI_API_KEY, LANCEDB_PATH, LANCEDB_TABLE,
        NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD,
        PDF_FILE_PATH, START_PAGE, END_PAGE, MIN_CHUNK_SIZE,
        OPENAI_MODEL, EMBEDDING_MODEL, TOP_K_MATCHES, DUPLICATE_THRESHOLD,
    )

    # ---- Confirm config before running ----
    print("=" * 70)
    print("LAW INSERTION — Configuration Review")
    print("=" * 70)
    print(f"\n  PDF Settings:")
    print(f"    PDF file path:    {PDF_FILE_PATH}")
    print(f"    Start page:       {START_PAGE}")
    print(f"    End page:         {END_PAGE}")
    print(f"    Min chunk size:   {MIN_CHUNK_SIZE}")
    print(f"\n  Database — LanceDB:")
    print(f"    LanceDB path:     {LANCEDB_PATH}")
    print(f"    LanceDB table:    {LANCEDB_TABLE}")
    print(f"\n  Database — Neo4j:")
    print(f"    Neo4j URI:        {NEO4J_URI}")
    print(f"    Neo4j user:       {NEO4J_USER}")
    print(f"    Neo4j password:   {'*' * len(NEO4J_PASSWORD) if NEO4J_PASSWORD else '(empty)'}")
    print(f"\n  Model Settings:")
    print(f"    OpenAI model:     {OPENAI_MODEL}")
    print(f"    Embedding model:  {EMBEDDING_MODEL}")
    print(f"    OpenAI API key:   {'✓ set' if OPENAI_API_KEY else '✗ NOT SET'}")
    print(f"\n  Search Settings:")
    print(f"    Top-K matches:    {TOP_K_MATCHES}")
    print(f"    Duplicate thresh: {DUPLICATE_THRESHOLD}")
    print(f"\n" + "=" * 70)

    import sys
    confirm = input("\n⚠ Please confirm the above config is correct (y/n): ").strip().lower()
    if confirm != "y":
        print("Aborted. Please update config.py or .env and try again.")
        sys.exit(0)

    chunks = extract_text_and_chunk(
        PDF_FILE_PATH,
        start_page=START_PAGE,
        end_page=END_PAGE,
        min_chunk_size=MIN_CHUNK_SIZE,
    )
    print(f"Number of chunks: {len(chunks)}")

    inserter = LawNodeInserter(
        openai_api_key=OPENAI_API_KEY,
        lancedb_path=LANCEDB_PATH,
        lancedb_table=LANCEDB_TABLE,
        neo4j_uri=NEO4J_URI,
        neo4j_user=NEO4J_USER,
        neo4j_password=NEO4J_PASSWORD,
    )
    inserter.process_chunks(chunks, document_name="GDPR")
