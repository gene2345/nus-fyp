"""
Core modules for the Law Insertion System.

Internal implementation details — import from the top-level
``insertion`` module or ``config`` module instead.
"""

# Models & hierarchy schema
from core.models import LawNode, NodeParentDecision, HIERARCHY_DICT

# PDF parsing
from core.pdf_parser import extract_text_and_chunk

# Vector DB (LanceDB)
from core.vector_db import (
    get_embedding,
    query_lancedb,
    insert_nodes_with_embeddings,
    is_database_empty,
    LawNodeRetriever,
    DuplicateDetector,
)

# Graph DB (Neo4j)
from core.graph_db import (
    fetch_1hop,
    node_to_dict,
    get_neighborhood_dicts,
    format_kb_dicts_to_string,
    insert_lawnode,
    insert_tree_parent,
    Neo4jNeighborhoodFetcher,
)

# LLM chains
from core.llm_chains import (
    LegalStructureParser,
    ParentChildDecider,
    create_classification_chain,
    create_parent_decision_chain,
)
