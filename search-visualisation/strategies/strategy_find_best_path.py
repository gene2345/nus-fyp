"""Strategy: Find Best Path (Multi-Source Multi-Target Shortest Paths)

Adapted for the 6-node type graph (Facts, Rules, Issues, Interpretations,
Applications, Conclusions).

1. Uses vector search across all 6 node type tables for entry points
2. Finds IRAC-only shortest paths between them (no HAS_NODE, HAS_CHILD)
3. Falls back to schema-aware pattern matching when shortest paths fail
4. Scores and selects the best paths via heuristic scoring
"""
from typing import List, Dict, Tuple, Set
import re

# The meaningful relationship types in the current 6-node graph
IRAC_REL_TYPES = [
    "RAISES_FACT",   # issue → fact
    "RAISES_RULE",   # issue → rule
    "INTERPRETS",    # interpretation → rule
    "REFERENCES",    # rule → law_node (Article)
    "APPLIES_RULE",  # application → rule
    "USES_FACT",     # application → fact
    "BASED_ON",      # conclusion → application
]


def strategy_find_best_path(
    tx,
    seed_nodes: List[Dict],
    user_query: str,
    llm,
    vector_search_fn,
    max_path_length: int = 6,
        top_k_paths: int = 1,
    top_k_start: int = 5,
    top_k_end: int = 5
) -> Tuple[List[Dict], Dict, List[Dict]]:
    """
    FIND_BEST_PATH Strategy — precision-focused pathfinding for 6-node IRAC graph.

    START = Facts (what happened — beginning of IRAC)
    END   = Conclusions (the outcome — end of IRAC)
    Path  = Fact → Issue → Rule → Interpretation → Application → Conclusion

    Philosophy: **Be selective, not exhaustive.**
    - Vector search only Facts (start) and Conclusions (end)
    - Find shortest IRAC-only paths between them through the graph
    - Score and select the best paths
    - Expand via targeted IRAC pattern matching

    Args:
        tx: Neo4j transaction
        seed_nodes: Initial nodes from vector search
        user_query: User's question
        llm: LangChain LLM instance
        vector_search_fn: Function to search LanceDB
        max_path_length: Maximum path length for pathfinding
        top_k_paths: Number of top-scoring output paths to select (controlled by top_paths UI slider)
        top_k_start: Number of Fact start nodes from vector search
        top_k_end: Number of Conclusion end nodes from vector search

    Returns:
        Tuple of (all_nodes, stats, paths_found)
    """
    print(f"   Using Find-Best-Path Strategy (Fact→Conclusion pathfinding)...")

    all_nodes = []
    visited_uuids: Set[str] = set()
    paths_found = []
    stats = {
        "start_nodes_identified": 0,
        "end_nodes_identified": 0,
        "total_paths_found": 0,
        "paths_returned": 0,
        "total_nodes": 0,
        "pattern_match_nodes": 0,
        "expansion_nodes": 0,
    }

    # ----------------------------------------------------------------
    # Step 1: Targeted vector search (small top_k per type)
    # ----------------------------------------------------------------
    print("\n   Step 1: Searching tables for entry points (targeted)...")

    # Only search Facts (START) and Conclusions (END) — we pathfind between them
    fact_results = vector_search_fn(query=user_query, top_k=5, search_scope="facts")
    conc_results = vector_search_fn(query=user_query, top_k=5, search_scope="conclusions")

    type_groups = {
        "fact": [],
        "rule": [],
        "issue": [],
        "interpretation": [],
        "application": [],
        "conclusion": [],
    }

    all_search_results = [
        ("fact", fact_results),
        ("conclusion", conc_results),
    ]

    for expected_type, results in all_search_results:
        for node in results:
            resolved = _resolve_to_neo4j_case(tx, node)
            if resolved:
                actual_type = resolved["type"]
                if actual_type in type_groups:
                    if resolved["uuid"] not in {n["uuid"] for n in type_groups[actual_type]}:
                        type_groups[actual_type].append(resolved)

    for t, nodes in type_groups.items():
        if nodes:
            print(f"      {t}: {len(nodes)} nodes ({', '.join(n['title'] for n in nodes[:3])})")

    # ----------------------------------------------------------------
    # Step 2: Define START and END node pools
    # START = Facts (the beginning of IRAC — what happened)
    # END   = Conclusions (the end of IRAC — the outcome)
    # ----------------------------------------------------------------
    print("\n   Step 2: Defining START (Facts) / END (Conclusions) pools...")

    start_nodes = type_groups["fact"][:5]
    end_nodes = type_groups["conclusion"][:5]

    stats["start_nodes_identified"] = len(start_nodes)
    stats["end_nodes_identified"] = len(end_nodes)

    print(f"      START pool: {len(start_nodes)} nodes")
    print(f"      END pool: {len(end_nodes)} nodes")

    # ----------------------------------------------------------------
    # Step 3: Find IRAC-only paths (exclude HAS_NODE / HAS_CHILD)
    # ----------------------------------------------------------------
    print(f"\n   Step 3: Finding IRAC-only paths...")

    raw_paths = []

    for s_node in start_nodes[:top_k_start]:
        for e_node in end_nodes[:top_k_end]:
            if s_node["uuid"] == e_node["uuid"]:
                continue
            pair_paths = _find_irac_paths(tx, s_node, e_node, max_path_length)
            raw_paths.extend(pair_paths)

    print(f"      Found {len(raw_paths)} IRAC-only paths (Fact→Conclusion)")

    # ----------------------------------------------------------------
    # Step 4: Score, deduplicate, and select top paths
    # ----------------------------------------------------------------
    if raw_paths:
        print(f"\n   Step 4: Scoring {len(raw_paths)} paths...")

        for path in raw_paths:
            path["score"] = _score_path(path, user_query)

        raw_paths.sort(key=lambda p: p["score"], reverse=True)

        unique_paths = []
        seen_path_strings = set()
        for path in raw_paths:
            key = path["path_string"]
            if key not in seen_path_strings:
                seen_path_strings.add(key)
                unique_paths.append(path)

        stats["total_paths_found"] = len(unique_paths)
        selected_paths = unique_paths[:top_k_paths]
        stats["paths_returned"] = len(selected_paths)

        print(f"      Selected top {len(selected_paths)} paths:")
        for i, p in enumerate(selected_paths, 1):
            print(f"         Path {i} (score={p['score']:.2f}, len={p['length']}): {p['path_string'][:120]}")

        # Collect nodes ONLY from selected paths
        for path in selected_paths:
            for detail in path.get("path_nodes_data", []):
                node_uuid = detail["uuid"]
                if node_uuid not in visited_uuids:
                    visited_uuids.add(node_uuid)
                    all_nodes.append(detail)
            paths_found.append(path)
    else:
        print(f"\n   Step 4: No IRAC paths found")

    # ----------------------------------------------------------------
    # Step 5: Targeted IRAC pattern expansion (only from path nodes)
    # ----------------------------------------------------------------
    print(f"\n   Step 5: Targeted IRAC pattern expansion...")

    if all_nodes:
        # Build mini type_groups from ONLY path nodes
        path_type_groups = {"fact": [], "rule": [], "issue": [], "interpretation": []}
        for n in all_nodes:
            ntype = n.get("type", "")
            if ntype in path_type_groups:
                path_type_groups[ntype].append(n)
        # Limit expansion proportional to top_k_paths (precision-focused)
        expand_limit = max(3, top_k_paths * 2)
        pattern_nodes = _irac_pattern_expand(tx, path_type_groups, visited_uuids, limit_per_pattern=expand_limit)
    else:
        # Fallback: limited expansion from top-2 per type
        limited_groups = {}
        for t, nodes in type_groups.items():
            limited_groups[t] = nodes[:2]
        pattern_nodes = _irac_pattern_expand(tx, limited_groups, visited_uuids, limit_per_pattern=3)

    stats["pattern_match_nodes"] = len(pattern_nodes)

    if pattern_nodes:
        print(f"      Found {len(pattern_nodes)} nodes via IRAC patterns")
        for pn in pattern_nodes:
            if pn["uuid"] not in visited_uuids:
                visited_uuids.add(pn["uuid"])
                all_nodes.append(pn)

    # ----------------------------------------------------------------
    # Step 6: Add top vector-search nodes that aren't already included
    # Only top-1 from each type as bonus (avoid flooding)
    # ----------------------------------------------------------------
    bonus_added = 0
    for group in type_groups.values():
        for node in group[:1]:
            if node["uuid"] not in visited_uuids:
                visited_uuids.add(node["uuid"])
                all_nodes.append(node)
                bonus_added += 1

    stats["total_nodes"] = len(all_nodes)
    stats["bonus_nodes"] = bonus_added
    stats["expansion_nodes"] = 0

    print(f"\n   ✅ Total: {len(all_nodes)} nodes ({len(paths_found)} paths, "
          f"{stats['pattern_match_nodes']} pattern, {bonus_added} bonus)")

    return all_nodes, stats, paths_found


# ============================================================================
# Helper Functions
# ============================================================================


def _resolve_to_neo4j_case(tx, vector_node: Dict) -> Dict:
    """Resolve a vector search result to a Neo4j CaseNode"""
    uuid_val = vector_node.get("uuid", "")
    title = vector_node.get("title", "")

    if uuid_val:
        result = tx.run(
            """
            MATCH (n:CaseNode {uuid: $uuid})
            RETURN n.uuid as uuid, COALESCE(n.node_id, n.name) as title,
                   n.content as content, n.type as type
            """,
            uuid=uuid_val
        ).single()

        if result:
            return {
                "uuid": result["uuid"],
                "title": result["title"] or "",
                "content": result["content"] or "",
                "type": result["type"] or "",
                "label": "CaseNode",
            }

    if title:
        result = tx.run(
            """
            MATCH (n:CaseNode {node_id: $node_id})
            RETURN n.uuid as uuid, n.node_id as title, n.content as content,
                   n.type as type
            """,
            node_id=title
        ).single()

        if result:
            return {
                "uuid": result["uuid"],
                "title": result["title"] or "",
                "content": result["content"] or "",
                "type": result["type"] or "",
                "label": "CaseNode",
            }

    return None


# Map of (source_type, target_type) → relationship type for inference
_TYPE_PAIR_TO_REL = {
    ("issue", "fact"): "RAISES_FACT",
    ("issue", "rule"): "RAISES_RULE",
    ("interpretation", "rule"): "INTERPRETS",
    ("application", "rule"): "APPLIES_RULE",
    ("application", "fact"): "USES_FACT",
    ("conclusion", "application"): "BASED_ON",
}


def _infer_relationship_type(src_type: str, tgt_type: str, tgt_label: str) -> str:
    """
    Infer the IRAC relationship type from source and target node types.
    Used as a fallback when the Neo4j relationship object is unavailable.
    """
    if tgt_label == "LawNode":
        return "REFERENCES"
    pair = (src_type.lower(), tgt_type.lower())
    rel = _TYPE_PAIR_TO_REL.get(pair)
    if rel:
        return rel
    # Try reversed pair (edge might be traversed backwards)
    rev_pair = (tgt_type.lower(), src_type.lower())
    rel = _TYPE_PAIR_TO_REL.get(rev_pair)
    if rel:
        return rel
    return "RELATED"


def _find_irac_paths(tx, start_node: Dict, end_node: Dict,
                      max_length: int) -> List[Dict]:
    """
    Find shortest paths between two nodes using ONLY IRAC relationship types.
    Excludes HAS_NODE, HAS_CHILD, and case_master.
    """
    rel_filter = "|".join(IRAC_REL_TYPES)
    path_query = f"""
    MATCH path = allShortestPaths(
        (start:CaseNode {{uuid: $start_uuid}})-[:{rel_filter}*1..{max_length}]-(end:CaseNode {{uuid: $end_uuid}})
    )
    WHERE start <> end
      AND NONE(n IN nodes(path) WHERE n.type = 'case_master')
    WITH path, nodes(path) as path_nodes, relationships(path) as path_rels,
         length(path) as path_length
    RETURN path_nodes, path_rels, path_length
    ORDER BY path_length ASC
    LIMIT 3
    """

    try:
        result = tx.run(
            path_query,
            start_uuid=start_node["uuid"],
            end_uuid=end_node["uuid"]
        )
    except Exception:
        return []

    paths = []
    for record in result:
        path_nodes = record["path_nodes"]
        path_rels = record["path_rels"]
        path_length = record["path_length"]

        path_repr = []
        path_nodes_data = []
        node_types_in_path = set()

        for i, node in enumerate(path_nodes):
            node_uuid = node["uuid"]
            node_type = node.get("type", "Unknown")
            node_label = "LawNode" if "LawNode" in node.labels else "CaseNode"

            if node_label == "LawNode":
                node_title = node.get("title", "Unknown")
            else:
                node_title = node.get("node_id") or node.get("content", "Unknown")[:50]

            node_types_in_path.add(node_type)
            path_repr.append(f"{node_title} ({node_type})")
            path_nodes_data.append({
                "uuid": node_uuid,
                "title": node_title,
                "content": node.get("content", ""),
                "type": node_type,
                "label": node_label,
            })

        path_details = []
        for i in range(len(path_nodes) - 1):
            node = path_nodes[i]
            next_node = path_nodes[i + 1]
            rel = path_rels[i] if i < len(path_rels) else None

            # Determine the TRUE direction of the relationship using
            # rel.start_node / rel.end_node (Neo4j stores the real direction
            # even when allShortestPaths traverses the edge backwards).
            if rel is not None:
                real_src = rel.start_node
                real_tgt = rel.end_node
                rel_type = rel.type
            else:
                real_src = node
                real_tgt = next_node
                # Infer relationship type from source/target node types
                rel_type = _infer_relationship_type(
                    real_src.get("type", ""),
                    real_tgt.get("type", ""),
                    "LawNode" if "LawNode" in real_tgt.labels else "CaseNode",
                )

            src_label = "LawNode" if "LawNode" in real_src.labels else "CaseNode"
            if src_label == "LawNode":
                src_title = real_src.get("title", "Unknown")
            else:
                src_title = real_src.get("node_id") or real_src.get("content", "Unknown")[:50]

            tgt_label = "LawNode" if "LawNode" in real_tgt.labels else "CaseNode"
            if tgt_label == "LawNode":
                tgt_title = real_tgt.get("title", "Unknown")
            else:
                tgt_title = real_tgt.get("node_id") or real_tgt.get("content", "Unknown")[:50]

            path_details.append({
                "from_node": src_title,
                "from_uuid": real_src.get("uuid", ""),
                "from_type": real_src.get("type", "Unknown"),
                "relationship": rel_type,
                "explanation": rel.get("explanation", "") if rel else "",
                "category": rel.get("category", "") if rel else "",
                "to_node": tgt_title,
                "to_uuid": real_tgt.get("uuid", ""),
                "to_type": real_tgt.get("type", "Unknown"),
            })

        paths.append({
            "path_string": " → ".join(path_repr),
            "path_details": path_details,
            "path_nodes_data": path_nodes_data,
            "start_node": path_repr[0] if path_repr else "",
            "end_node": path_repr[-1] if path_repr else "",
            "length": path_length,
            "node_types": node_types_in_path,
            "score": 0.0,
        })

    return paths


def _irac_pattern_expand(tx, type_groups: Dict, visited_uuids: Set[str], limit_per_pattern: int = 5) -> List[Dict]:
    """
    Use schema-aware IRAC pattern queries to find connected nodes
    that shortest-path might miss.

    Patterns for the 6-node graph:
    1. issue → RAISES_FACT → fact
    2. issue → RAISES_RULE → rule
    3. interpretation → INTERPRETS → rule
    4. rule ← RAISES_RULE ← issue (reverse: find issues for our rules)
    5. rule ← INTERPRETS ← interpretation (reverse: find interpretations for our rules)
    6. fact ← RAISES_FACT ← issue (reverse: find issues for our facts)
    7. rule ← APPLIES_RULE ← application (find applications for our rules)
    8. application ← BASED_ON ← conclusion (find conclusions for our applications)
    9. fact ← USES_FACT ← application (find applications that use our facts)

    Each pattern query is LIMITed to avoid flooding results.
    """
    found_nodes = []
    found_uuids = set()

    def _add_node(record_node):
        """Helper to add a node to results if not already seen"""
        uuid = record_node["uuid"]
        if uuid not in visited_uuids and uuid not in found_uuids:
            found_uuids.add(uuid)
            found_nodes.append({
                "uuid": uuid,
                "title": record_node.get("title") or record_node.get("node_id") or "",
                "content": record_node.get("content") or "",
                "type": record_node.get("type") or "",
                "label": "CaseNode",
            })

    # Pattern 1: For each issue → find facts it raises
    issue_uuids = [n["uuid"] for n in type_groups.get("issue", [])]
    if issue_uuids:
        result = tx.run("""
            MATCH (is:CaseNode)-[:RAISES_FACT]->(f:CaseNode {type: 'fact'})
            WHERE is.uuid IN $uuids
            RETURN DISTINCT f.uuid as uuid, f.node_id as title, f.content as content, f.type as type
            LIMIT $lim
        """, uuids=issue_uuids, lim=limit_per_pattern)
        for r in result:
            _add_node(r)

        # Pattern 2: For each issue → find rules it raises
        result = tx.run("""
            MATCH (is:CaseNode)-[:RAISES_RULE]->(r:CaseNode {type: 'rule'})
            WHERE is.uuid IN $uuids
            RETURN DISTINCT r.uuid as uuid, r.node_id as title, r.content as content, r.type as type
            LIMIT $lim
        """, uuids=issue_uuids, lim=limit_per_pattern)
        for r in result:
            _add_node(r)

    # Pattern 3: For each fact → find issues that raise it
    fact_uuids = [n["uuid"] for n in type_groups.get("fact", [])]
    if fact_uuids:
        result = tx.run("""
            MATCH (is:CaseNode {type: 'issue'})-[:RAISES_FACT]->(f:CaseNode)
            WHERE f.uuid IN $uuids
            RETURN DISTINCT is.uuid as uuid, is.node_id as title, is.content as content, is.type as type
            LIMIT $lim
        """, uuids=fact_uuids, lim=limit_per_pattern)
        for r in result:
            _add_node(r)

    # Pattern 4: For each rule → find issues that raise it
    rule_uuids = [n["uuid"] for n in type_groups.get("rule", [])]
    if rule_uuids:
        result = tx.run("""
            MATCH (is:CaseNode {type: 'issue'})-[:RAISES_RULE]->(r:CaseNode)
            WHERE r.uuid IN $uuids
            RETURN DISTINCT is.uuid as uuid, is.node_id as title, is.content as content, is.type as type
            LIMIT $lim
        """, uuids=rule_uuids, lim=limit_per_pattern)
        for r in result:
            _add_node(r)

    # Pattern 5: For each rule → find interpretations
    all_rule_uuids = rule_uuids + [n["uuid"] for n in found_nodes if n["type"] == "rule"]
    if all_rule_uuids:
        result = tx.run("""
            MATCH (interp:CaseNode {type: 'interpretation'})-[:INTERPRETS]->(r:CaseNode)
            WHERE r.uuid IN $uuids
            RETURN DISTINCT interp.uuid as uuid, interp.node_id as title, interp.content as content, interp.type as type
            LIMIT $lim
        """, uuids=all_rule_uuids, lim=limit_per_pattern)
        for r in result:
            _add_node(r)

    # Pattern 6: For each interpretation → find rules it interprets
    interp_uuids = [n["uuid"] for n in type_groups.get("interpretation", [])]
    if interp_uuids:
        result = tx.run("""
            MATCH (interp:CaseNode)-[:INTERPRETS]->(r:CaseNode {type: 'rule'})
            WHERE interp.uuid IN $uuids
            RETURN DISTINCT r.uuid as uuid, r.node_id as title, r.content as content, r.type as type
            LIMIT $lim
        """, uuids=interp_uuids, lim=limit_per_pattern)
        for r in result:
            _add_node(r)

    # Pattern 7: For each rule → find applications that apply it
    all_rule_uuids_expanded = rule_uuids + [n["uuid"] for n in found_nodes if n["type"] == "rule"]
    if all_rule_uuids_expanded:
        result = tx.run("""
            MATCH (app:CaseNode {type: 'application'})-[:APPLIES_RULE]->(r:CaseNode)
            WHERE r.uuid IN $uuids
            RETURN DISTINCT app.uuid as uuid, app.node_id as title, app.content as content, app.type as type
            LIMIT $lim
        """, uuids=all_rule_uuids_expanded, lim=limit_per_pattern)
        for r in result:
            _add_node(r)

    # Pattern 8: For each application → find conclusions based on it
    app_uuids = [n["uuid"] for n in type_groups.get("application", [])] + \
                [n["uuid"] for n in found_nodes if n["type"] == "application"]
    if app_uuids:
        result = tx.run("""
            MATCH (conc:CaseNode {type: 'conclusion'})-[:BASED_ON]->(app:CaseNode)
            WHERE app.uuid IN $uuids
            RETURN DISTINCT conc.uuid as uuid, conc.node_id as title, conc.content as content, conc.type as type
            LIMIT $lim
        """, uuids=app_uuids, lim=limit_per_pattern)
        for r in result:
            _add_node(r)

    # Pattern 9: For each fact → find applications that use it
    all_fact_uuids = fact_uuids + [n["uuid"] for n in found_nodes if n["type"] == "fact"]
    if all_fact_uuids:
        result = tx.run("""
            MATCH (app:CaseNode {type: 'application'})-[:USES_FACT]->(f:CaseNode)
            WHERE f.uuid IN $uuids
            RETURN DISTINCT app.uuid as uuid, app.node_id as title, app.content as content, app.type as type
            LIMIT $lim
        """, uuids=all_fact_uuids, lim=limit_per_pattern)
        for r in result:
            _add_node(r)

    return found_nodes


def _score_path(path: Dict, user_query: str = "") -> float:
    """
    Score a path based on quality metrics.

    Scoring for the 6-node graph (Fact, Rule, Issue, Interpretation, Application, Conclusion):
    - Length: prefer 2-5 (typical chain depth in this graph)
    - Coverage: how many of the 6 node types appear
    - Key type bonuses: paths through issues/applications score higher
    """
    length = path["length"]
    node_types = path.get("node_types", set())

    # Length score: prefer paths of length 2-5 (longer chains with RA/RC)
    if length <= 1:
        length_score = 0.3
    elif length == 2:
        length_score = 0.85
    elif length <= 5:
        length_score = 1.0
    elif length <= 7:
        length_score = 0.6
    else:
        length_score = 0.3

    # Coverage score (6 node types now)
    irac_types = {"fact", "rule", "issue", "interpretation", "application", "conclusion"}
    coverage = len(node_types & irac_types)
    coverage_score = coverage / 6.0

    # Bonus for key types
    bonus = 0.0
    if "issue" in node_types:
        bonus += 0.15  # Issues are central hubs
    if "interpretation" in node_types:
        bonus += 0.10
    if "application" in node_types:
        bonus += 0.15  # Applications bridge facts to rules
    if "conclusion" in node_types:
        bonus += 0.10  # Conclusions complete the reasoning
    if "fact" in node_types and "rule" in node_types:
        bonus += 0.10  # Having both fact and rule is good

    return (length_score * 0.3) + (coverage_score * 0.4) + bonus
