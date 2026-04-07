"""
Graph Database (Neo4j) Operations for Law Insertion System.

Handles node insertion, parent-child linking, neighbourhood retrieval,
and formatting for LLM prompts.

Classes:
    Neo4jNeighborhoodFetcher — retrieves 1-hop neighbourhood context for
                               candidate parent nodes.
"""

from typing import Optional, List

from neo4j import GraphDatabase


# ============================================================================
# Helper Functions — Read Operations
# ============================================================================

def fetch_1hop(tx, node_uuid: str) -> Optional[dict]:
    """
    Fetch a node by UUID together with its 1-hop children and parents.

    Args:
        tx: Neo4j transaction.
        node_uuid: Target node UUID.

    Returns:
        Dict with keys ``uuid``, ``title``, ``content``, ``type``,
        ``children``, ``parents``; or None if not found.
    """
    query = """
    MATCH (n {uuid: $uuid})
    OPTIONAL MATCH (n)-[:HAS_CHILD]->(child)
    OPTIONAL MATCH (parent)-[:HAS_CHILD]->(n)
    RETURN n, collect(DISTINCT child) as children, collect(DISTINCT parent) as parents
    """
    result = tx.run(query, uuid=node_uuid).single()
    if not result:
        return None

    n = result["n"]
    return {
        "uuid": n["uuid"],
        "title": n.get("title"),
        "content": n.get("content", ""),
        "type": n.get("type", ""),
        "children": [
            {"uuid": c["uuid"], "title": c.get("title"), "content": c.get("content", ""), "type": c.get("type", "")}
            for c in result["children"] if c
        ],
        "parents": [
            {"uuid": p["uuid"], "title": p.get("title"), "content": p.get("content", ""), "type": p.get("type", "")}
            for p in result["parents"] if p
        ],
    }


def _flatten_text(node: dict) -> str:
    """Recursively flatten a node dict into a readable text block."""
    text = f"{node.get('title', '')} ({node.get('type', '')})\n"
    content = (node.get("content") or "").strip().replace("\n", " ")
    if content:
        text += (content[:150] + "..." if len(content) > 150 else content) + "\n"
    for child in node.get("children", []):
        text += _flatten_text(child)
    for parent in node.get("parents", []):
        text += _flatten_text(parent)
    return text


def node_to_dict(node: dict) -> dict:
    """Convert a neighbourhood node into a flat dict for LLM consumption."""
    return {
        "uuid": node.get("uuid", ""),
        "nodeTitle": node.get("title", ""),
        "nodeContent": _flatten_text(node),
        "nodeType": node.get("type", ""),
    }


def get_neighborhood_dicts(neighborhoods: List[dict], driver) -> List[dict]:
    """
    Retrieve 1-hop neighbourhood info for a list of candidate nodes.

    Args:
        neighborhoods: List of dicts with ``uuid`` and ``title``.
        driver: Neo4j driver instance.

    Returns:
        List of neighbourhood dicts ready for LLM formatting.
    """
    output = []
    with driver.session() as session:
        for node in neighborhoods:
            nb = session.execute_read(fetch_1hop, node["uuid"])
            if nb:
                output.append(node_to_dict(nb))
            else:
                output.append({
                    "uuid": node["uuid"],
                    "nodeTitle": node["title"],
                    "nodeContent": "",
                    "nodeType": "",
                })
    return output


def format_kb_dicts_to_string(kb_dicts: List[dict]) -> str:
    """Format neighbourhood dicts into a single string for an LLM prompt."""
    lines: List[str] = []
    for i, d in enumerate(kb_dicts):
        lines.append(f"--- Neighborhood {i + 1} ---")
        lines.append(f"UUID: {d.get('uuid', '<no uuid>')}")
        lines.append(f"Title: {d.get('nodeTitle', '<no title>')}")
        lines.append(f"Content:\n{d.get('nodeContent', '')}")
        lines.append(f"Type: {d.get('nodeType', '<no type>')}")
        lines.append("")
    return "\n".join(lines)


# ============================================================================
# Helper Functions — Write Operations
# ============================================================================

def insert_lawnode(tx, node: dict, parent_uuid: str = None) -> None:
    """
    Recursively insert a law node (and its children) into Neo4j.

    Args:
        tx: Neo4j write transaction.
        node: Node dict with ``uuid``, ``title``, ``content``, ``type``,
              and optional ``children``.
        parent_uuid: If provided, create a HAS_CHILD edge from this parent.
    """
    tx.run(
        """
        MERGE (n:LawNode {uuid: $uuid})
        SET n.title = $title,
            n.content = $content,
            n.type = $type,
            n.references = $references
        """,
        uuid=node["uuid"],
        title=node.get("title"),
        content=node.get("content", ""),
        type=node.get("type", "provision"),
        references=node.get("references", []),
    )

    if parent_uuid:
        tx.run(
            """
            MATCH (parent:LawNode {uuid: $parent_uuid}),
                  (child:LawNode {uuid: $child_uuid})
            MERGE (parent)-[:HAS_CHILD]->(child)
            """,
            parent_uuid=parent_uuid,
            child_uuid=node["uuid"],
        )

    for child in node.get("children", []):
        insert_lawnode(tx, child, parent_uuid=node["uuid"])


def insert_tree_parent(root_node: dict, parent_uuid: Optional[str], driver) -> None:
    """
    Insert a root node (and its entire subtree) and optionally attach it
    to an existing parent node.

    Args:
        root_node: Root node dict.
        parent_uuid: UUID of the parent to attach to (may be None).
        driver: Neo4j driver instance.
    """
    with driver.session() as session:
        session.execute_write(insert_lawnode, root_node, parent_uuid=parent_uuid)
    print(
        f"Root node {root_node['uuid']} inserted and attached to parent "
        f"{parent_uuid if parent_uuid else 'None'}"
    )


# ============================================================================
# Neo4jNeighborhoodFetcher — 1-hop Context Retrieval
# ============================================================================

class Neo4jNeighborhoodFetcher:
    """
    Retrieves the 1-hop neighbourhood (children and parents) of candidate
    parent nodes from Neo4j to provide structural context for the
    ParentChildDecider.
    """

    def __init__(self, driver):
        self._driver = driver

    def fetch(self, candidate_nodes: List[dict]) -> List[dict]:
        """
        Retrieve 1-hop neighbourhood info for a list of candidate parent nodes.

        Args:
            candidate_nodes: List of dicts with ``uuid`` and ``title`` keys
                (typically from LawNodeRetriever).

        Returns:
            List of neighbourhood dicts ready for LLM consumption, each with
            keys ``uuid``, ``nodeTitle``, ``nodeContent``, ``nodeType``.
        """
        return get_neighborhood_dicts(candidate_nodes, self._driver)
