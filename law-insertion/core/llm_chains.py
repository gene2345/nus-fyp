"""
LLM Chains for Law Insertion System.

Provides LangChain-based classes for:
    LegalStructureParser — classifies legal text into hierarchical LawNode structures
    ParentChildDecider   — decides parent-child relationships between nodes
"""

from typing import List

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

from core.models import LawNode, NodeParentDecision


# ============================================================================
# Prompts
# ============================================================================

_CLASSIFICATION_PROMPT = ChatPromptTemplate.from_template("""
You are a legal knowledge parser.

Break the following legal text into a hierarchical outline with recursive subpoints.
    
Rules:
- Identify pieces of information that are classified as (Act, Chapter, Section, Article, Explanations, Exceptions, Illustrations, Paragraph).
- Paragraph should only be used when the text cannot be more precisely classified.
- Preserve recursive structure faithfully (e.g., Section → Explanations → Illustrations) where needed.
- Recursively split into nested children if necessary.
- Do NOT summarize or paraphrase, only restructure faithfully. Every node's content must be taken exactly from the text.
- Do NOT invent nodes. Only classify what exists in the text.
- Do NOT forcefully include an Act or Chapter. If there isn't one explicitly present, there is no need to create one. 
- Output valid JSON strictly matching the schema.
- Ignore invalid texts, do not include irrelevant text as a node.
- If there is no title, name it the Node type with a short 5-10 word summary

**IMPORTANT**: 
- A single chunk of text may contain MULTIPLE top-level nodes (e.g., multiple Chapters, multiple Sections, etc.)
- You MUST extract ALL top-level nodes present in the text, not just the first one
- Return a JSON ARRAY containing all top-level nodes found
- Each top-level node should be a separate object in the array

Example with MULTIPLE top-level nodes:
[
  {{
    "title": "Chapter II - Principles",
    "content": "The processing of personal data should be designed to serve mankind...",
    "type": "Chapter",
    "children": [
      {{
        "title": "Article 5 - Principles relating to processing",
        "content": "Personal data shall be processed lawfully, fairly and transparently...",
        "type": "Article",
        "children": []
      }}
    ]
  }},
  {{
    "title": "Chapter III - Rights of the data subject",
    "content": "The data subject should have the right of access to personal data...",
    "type": "Chapter",
    "children": [
      {{
        "title": "Section 1 - Transparency and modalities",
        "content": "The controller shall take appropriate measures...",
        "type": "Section",
        "children": []
      }}
    ]
  }}
]

Example with SINGLE top-level node:
[
  {{
    "title": "Section 499 - Defamation",
    "content": "Whoever, by words either spoken or intended to be read...",
    "type": "Section",
    "children": [
      {{
        "title": "Explanation 1",
        "content": "It may amount to defamation to impute anything to a deceased person...",
        "type": "Explanations",
        "children": []
      }},
      {{
        "title": "Illustration (a)",
        "content": "A says, 'Z is an honest man; he never stole B's watch'...",
        "type": "Illustrations",
        "children": []
      }}
    ]
  }}
]

Legal text to process:
{law}
""")


_PARENT_DECISION_PROMPT = ChatPromptTemplate.from_template("""
You are a legal knowledge hierarchy assistant.

You are given:
1. The current legal node:
Title: {current_node_title}
Type: {current_node_type}
Content: {current_node_content}

2. The neighborhood nodes (existing knowledge base):
{neighborhoods}

Task:
- Determine if the current node belongs as a child under any of the neighborhood nodes.
- If it does, output the UUID and title of the parent node and set decision to "child".
- If it does not belong under any neighborhood, set parent_uuid and parent_title to null and decision to "Not Applicable".
- Output strictly in JSON matching the NodeParentDecision schema.

Example output:
{{
    "current_node_title": "Section 499 - Defamation",
    "parent_uuid": "6743f0aa-2303-4a44-b87b-a318253a1b88",
    "parent_title": "CHAPTER I General provisions",
    "decision": "child"
}}
""")


# ============================================================================
# LegalStructureParser — Hierarchy Identification
# ============================================================================

class LegalStructureParser:
    """
    Agentic hierarchy identification using an LLM-driven classification chain.

    Parses raw legal text chunks into hierarchical LawNode structures by
    identifying node types (Act, Chapter, Section, Article, etc.) and their
    parent-child relationships within each chunk.
    """

    def __init__(self, openai_api_key: str, model_name: str = "gpt-4o", temperature: float = 0):
        self._llm = ChatOpenAI(
            model_name=model_name,
            temperature=temperature,
            openai_api_key=openai_api_key,
        )
        self._parser = JsonOutputParser(pydantic_object=LawNode)
        self._chain = _CLASSIFICATION_PROMPT | self._llm | self._parser

    def parse(self, legal_text: str) -> List[dict]:
        """
        Parse a chunk of legal text into a list of hierarchical LawNode dicts.

        Args:
            legal_text: Raw legal text (typically one chapter-level chunk).

        Returns:
            List of top-level node dicts, each with recursive ``children``.
        """
        raw_result = self._chain.invoke({"law": legal_text})
        if isinstance(raw_result, dict):
            return [raw_result]
        if isinstance(raw_result, list):
            return raw_result
        raise ValueError(f"Unexpected LLM output type: {type(raw_result)}")


# ============================================================================
# ParentChildDecider — Parent Matching via LLM
# ============================================================================

class ParentChildDecider:
    """
    LLM-powered parent-child relationship decider.

    Given a candidate node and a set of neighbourhood contexts (existing nodes
    with their 1-hop children/parents), the decider evaluates semantic similarity,
    structural compatibility, and hierarchy constraints to select the most
    suitable parent node.
    """

    def __init__(self, openai_api_key: str, model_name: str = "gpt-4o", temperature: float = 0):
        self._llm = ChatOpenAI(
            model_name=model_name,
            temperature=temperature,
            openai_api_key=openai_api_key,
        )
        self._parser = JsonOutputParser(pydantic_object=NodeParentDecision)
        self._chain = _PARENT_DECISION_PROMPT | self._llm | self._parser

    def decide(
        self,
        current_node_title: str,
        current_node_type: str,
        current_node_content: str,
        neighborhoods: List[dict],
    ) -> dict:
        """
        Decide the best parent for a candidate node.

        Args:
            current_node_title: Title of the node to place.
            current_node_type: Type of the node (e.g. "Article").
            current_node_content: Full text content of the node.
            neighborhoods: List of neighbourhood dicts (from Neo4jNeighborhoodFetcher).

        Returns:
            Dict with keys ``parent_uuid``, ``parent_title``, ``decision``.
            ``decision`` is "child" if a parent was found, else "Not Applicable".
        """
        return self._chain.invoke({
            "current_node_title": current_node_title,
            "current_node_type": current_node_type,
            "current_node_content": current_node_content,
            "neighborhoods": neighborhoods,
        })


# ============================================================================
# Backward-compatible Factory Functions
# ============================================================================

def create_classification_chain(openai_api_key: str):
    """Return the internal LangChain from a LegalStructureParser instance."""
    return LegalStructureParser(openai_api_key)._chain


def create_parent_decision_chain(openai_api_key: str):
    """Return the internal LangChain from a ParentChildDecider instance."""
    return ParentChildDecider(openai_api_key)._chain
