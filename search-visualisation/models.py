"""
Data models for the GraphRAG system.

Contains Pydantic models for graph nodes, paths, query results,
and the SearchStrategy enum.
"""

from typing import List, Dict
from pydantic import BaseModel, Field
from enum import Enum


# ============================================================================
# Search Strategies
# ============================================================================

class SearchStrategy(str, Enum):
    """Available search strategies for graph traversal"""
    BASIC = "basic"  # Original multi-hop traversal
    FIND_BEST_PATH = "find_best_path"  # Multi-source multi-target shortest path finding
    ISSUE_HUB = "issue_hub"  # Issue-centric: find Issue node → expand all connected IRAC nodes
    REASONING_CHAIN = "reasoning_chain"  # Application-centric IRAC chain walking
    FIND_SIMILAR_CASES = "find_similar_cases"  # Cross-case comparison via shared LawNodes
    FIND_FROM_LAW = "find_from_law"  # LawNode-centric: find law → discover citing cases
    LAW_TREE_EXPLORER = "law_tree_explorer"  # Hierarchical LawNode traversal: walk UP/DOWN HAS_CHILD + show citing Issues


# ============================================================================
# Data Models
# ============================================================================

class GraphNode(BaseModel):
    """Unified node representation"""
    uuid: str
    title: str
    content: str
    node_type: str  # LawNode types or CaseNode types (fact, rule, issue, interpretation)
    label: str  # "LawNode" or "CaseNode"


class GraphPath(BaseModel):
    """Represents a path through the graph"""
    nodes: List[GraphNode]
    relationships: List[str]  # e.g., ["REFERENCES", "HAS_CHILD", "RAISES_RULE"]


class QueryResult(BaseModel):
    """Complete query result with graph context"""
    query: str
    relevant_nodes: List[GraphNode]
    graph_paths: List[GraphPath]
    llm_response: str
    strategy_used: str = "basic"
    exploration_stats: Dict = Field(default_factory=dict)  # Stats about the search
    exploration_path: str = ""  # Visual representation of nodes explored
    exploration_log: List[str] = Field(default_factory=list)  # List of nodes for visualization
    raw_paths: List[Dict] = Field(default_factory=list)  # Raw path dicts with path_details for expanded view
