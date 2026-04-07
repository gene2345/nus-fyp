"""
Data Models for Law Insertion System.

Defines Pydantic models for hierarchical law nodes and parent-child decisions,
plus the hierarchy dictionary governing allowed parent-child type relationships.
"""

from typing import List, Literal, Optional
from pydantic import BaseModel, Field


# ============================================================================
# Pydantic Models
# ============================================================================

class LawNode(BaseModel):
    """Hierarchical law node with recursive children."""
    title: str = Field(..., description="Title or citation e.g., 'Section 300 – Murder'")
    content: str = Field(..., description="Explanation or text of provision")
    type: Literal[
        "Act", "Chapter", "Section", "Article",
        "Explanations", "Illustrations", "Exceptions", "Paragraph"
    ] = Field(
        default="section",
        description="Node type: Act, Chapter, Section, Article, Explanations, Illustrations, Exceptions, Paragraph"
    )
    children: List["LawNode"] = Field(
        default_factory=list, description="Recursive subpoints under this node"
    )

LawNode.model_rebuild()


class NodeParentDecision(BaseModel):
    """Decision model for determining parent-child relationships."""
    current_node_title: str = Field(..., description="Title of the current node")
    parent_uuid: Optional[str] = Field(
        None, description="UUID of the parent node if found, else None"
    )
    parent_title: Optional[str] = Field(
        None, description="Title of the parent node if found, else None"
    )
    decision: Literal["child", "Not Applicable"] = Field(
        ..., description="Whether it is a child or not"
    )


# ============================================================================
# Hierarchy Schema
# ============================================================================

# Maps child_type -> list of allowed parent types.
# Used by LawNodeRetriever to filter vector search results and by
# evaluation scripts to validate structural integrity.
HIERARCHY_DICT = {
    "Act": [],
    "Chapter": ["Act"],
    "Section": ["Chapter"],
    "Article": ["Section", "Chapter"],
    "Explanations": ["Section", "Article", "Paragraph"],
    "Illustrations": ["Section", "Article", "Paragraph"],
    "Exceptions": ["Section", "Article", "Paragraph"],
    "Paragraph": ["Section", "Article"],
}
