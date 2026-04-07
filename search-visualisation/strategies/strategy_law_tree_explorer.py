"""
Strategy: Law Tree Explorer (Hierarchical LawNode traversal)

Given a user query about a legal provision, this strategy:
1. Finds the target LawNode (Article, Section, etc.) using text + vector search + LLM reranking
2. Walks UP the HAS_CHILD hierarchy to get parent context (Chapter → Act)
3. Walks DOWN the HAS_CHILD hierarchy to get all children (Paragraphs, Explanations, etc.)
4. For each LawNode in the tree, finds CaseNode Rules that REFERENCE it
5. From each Rule, finds only the Issue that raises it (clean — no intermediate IRAC nodes)
6. Builds a tree visualization: LawNode hierarchy annotated with citing Issues per level

Flow:
  LawNode (target) → walk UP (parents) + walk DOWN (children)
  → for each LawNode: find Rules → find Issues
  → show: Law Tree + Issues per node

This strategy uniquely exploits the HAS_CHILD hierarchical structure among LawNodes.
"""

import re
import json
from typing import List, Dict, Tuple, Set
from collections import defaultdict


def strategy_law_tree_explorer(
    tx,
    seed_nodes: List[Dict],
    user_query: str,
    vector_search_fn,
    top_k_laws: int = 1,
    llm=None
) -> Tuple[List[Dict], Dict, List[Dict]]:
    """
    LAW_TREE_EXPLORER Strategy: Hierarchical LawNode traversal with case Issue annotation.

    Finds a target LawNode, walks the HAS_CHILD hierarchy up and down,
    and for each node in the tree shows which Issues cite it.

    Args:
        tx: Neo4j transaction
        seed_nodes: Initial nodes from vector search (unused — strategy does its own)
        user_query: User's question
        vector_search_fn: Function to search LanceDB
        top_k_laws: Number of LawNode starting nodes to use as tree roots (controlled by top_paths UI slider)
        llm: LangChain LLM instance for reranking (optional but recommended)

    Returns:
        Tuple of (all_nodes, stats, paths_found)
    """
    print(f"   Using Law-Tree-Explorer Strategy (top_k_laws={top_k_laws})...")

    all_nodes = []
    visited_uuids: Set[str] = set()
    paths_found = []
    stats = {
        "target_law_nodes": 0,
        "tree_nodes_total": 0,
        "ancestor_nodes": 0,
        "descendant_nodes": 0,
        "rules_found": 0,
        "issues_found": 0,
        "cases_found": [],
        "case_count": 0,
        "total_nodes": 0,
        "total_paths": 0,
    }

    # ----------------------------------------------------------------
    # Step 1: Find target LawNodes (reuse proven search from find_from_law)
    # ----------------------------------------------------------------
    print("\n   Step 1: Searching for target LawNodes...")

    law_keywords = _extract_law_keywords(user_query)
    print(f"      Extracted law keywords: '{law_keywords}' (from: '{user_query}')")

    all_candidates: List[Dict] = []
    seen_law_uuids: Set[str] = set()

    # --- 1a. PRIMARY: Direct Neo4j text search ---
    print("      1a. Neo4j text search (primary)...")
    neo4j_laws = _search_law_nodes_by_text(tx, user_query)
    if law_keywords and law_keywords != user_query:
        neo4j_laws += _search_law_nodes_by_text(tx, law_keywords)

    for law in neo4j_laws:
        if law["uuid"] not in seen_law_uuids:
            seen_law_uuids.add(law["uuid"])
            law["_source"] = "neo4j_text"
            all_candidates.append(law)
    print(f"         Found {len(all_candidates)} LawNodes from Neo4j text search")

    # --- 1b. SECONDARY: Vector search ---
    # For descriptive queries (no article number), vector search is the PRIMARY method
    # so fetch more candidates to give the LLM reranker better options
    is_descriptive = not law_keywords
    vector_query = law_keywords if law_keywords else user_query
    vector_top_k = top_k_laws * 5 if is_descriptive else top_k_laws * 3
    print(f"      1b. Vector search ({'primary — descriptive query' if is_descriptive else 'secondary'}), query: '{vector_query}'...")
    law_results = vector_search_fn(query=vector_query, top_k=vector_top_k, search_scope="law")

    for node in law_results:
        resolved = _resolve_law_node(tx, node)
        if resolved and resolved["uuid"] not in seen_law_uuids:
            seen_law_uuids.add(resolved["uuid"])
            resolved["_source"] = "vector"
            all_candidates.append(resolved)
    print(f"         Total candidates after vector search: {len(all_candidates)}")

    if not all_candidates:
        print("   ⚠️  No LawNodes found. Cannot explore law tree.")
        stats["total_nodes"] = 0
        return all_nodes, stats, paths_found

    # --- 1c. LLM RERANKING ---
    if llm and len(all_candidates) > top_k_laws:
        print(f"      1c. LLM reranking {len(all_candidates)} candidates → top {top_k_laws}...")
        target_laws = _llm_rerank_law_nodes(llm, user_query, all_candidates, top_k_laws)
        print(f"         LLM selected {len(target_laws)} LawNodes")
    else:
        all_candidates.sort(key=lambda x: 0 if x.get("_source") == "neo4j_text" else 1)
        target_laws = all_candidates[:top_k_laws]
        if not llm:
            print(f"      1c. No LLM — using top {len(target_laws)} candidates")

    # Clean up internal _source field
    for law in target_laws:
        law.pop("_source", None)

    stats["target_law_nodes"] = len(target_laws)

    print(f"      🎯 Target LawNodes ({len(target_laws)}):")
    for law in target_laws:
        print(f"         📖 {law['title'][:80]} ({law['type']})")

    if not target_laws:
        print("   ⚠️  No target LawNodes after filtering.")
        stats["total_nodes"] = 0
        return all_nodes, stats, paths_found

    # ----------------------------------------------------------------
    # Step 2: Walk UP the HAS_CHILD hierarchy (ancestors)
    # ----------------------------------------------------------------
    print(f"\n   Step 2: Walking UP the hierarchy (ancestors)...")

    # For each target, walk up to find parents, grandparents, etc.
    # tree_nodes: all LawNodes in the tree (targets + ancestors + descendants)
    tree_nodes: Dict[str, Dict] = {}  # uuid → node dict
    # Track parent-child edges for path building
    tree_edges: List[Tuple[str, str]] = []  # (parent_uuid, child_uuid)

    for law in target_laws:
        if law["uuid"] not in tree_nodes:
            tree_nodes[law["uuid"]] = law

        # Walk up
        ancestors = _walk_ancestors(tx, law["uuid"])
        for anc in ancestors:
            if anc["uuid"] not in tree_nodes:
                tree_nodes[anc["uuid"]] = anc

        # Collect parent-child edges from ancestors
        ancestor_edges = _get_ancestor_edges(tx, law["uuid"])
        for parent_uuid, child_uuid in ancestor_edges:
            if (parent_uuid, child_uuid) not in tree_edges:
                tree_edges.append((parent_uuid, child_uuid))

    ancestor_count = len(tree_nodes) - len(target_laws)
    stats["ancestor_nodes"] = ancestor_count
    print(f"      Found {ancestor_count} ancestor nodes")

    # ----------------------------------------------------------------
    # Step 2.5: Find SIBLINGS (cousins) — other children of the same parent
    # ----------------------------------------------------------------
    print(f"\n   Step 2.5: Finding siblings (same-parent cousins)...")

    sibling_count_before = len(tree_nodes)
    for law in target_laws:
        siblings = _walk_siblings(tx, law["uuid"])
        for sib in siblings:
            if sib["uuid"] not in tree_nodes:
                tree_nodes[sib["uuid"]] = sib

        # Collect parent→sibling edges
        sibling_edges = _get_sibling_edges(tx, law["uuid"])
        for parent_uuid, child_uuid in sibling_edges:
            if (parent_uuid, child_uuid) not in tree_edges:
                tree_edges.append((parent_uuid, child_uuid))

    sibling_count = len(tree_nodes) - sibling_count_before
    stats["sibling_nodes"] = sibling_count
    print(f"      Found {sibling_count} sibling nodes")

    # ----------------------------------------------------------------
    # Step 3: Walk DOWN the HAS_CHILD hierarchy (descendants)
    # ----------------------------------------------------------------
    print(f"\n   Step 3: Walking DOWN the hierarchy (descendants)...")

    pre_descendant_count = len(tree_nodes)
    for law in target_laws:
        descendants = _walk_descendants(tx, law["uuid"])
        for desc in descendants:
            if desc["uuid"] not in tree_nodes:
                tree_nodes[desc["uuid"]] = desc

        # Collect parent-child edges from descendants
        descendant_edges = _get_descendant_edges(tx, law["uuid"])
        for parent_uuid, child_uuid in descendant_edges:
            if (parent_uuid, child_uuid) not in tree_edges:
                tree_edges.append((parent_uuid, child_uuid))

    descendant_count = len(tree_nodes) - pre_descendant_count
    stats["descendant_nodes"] = descendant_count
    stats["tree_nodes_total"] = len(tree_nodes)
    print(f"      Found {descendant_count} descendant nodes")
    print(f"      Total law tree: {len(tree_nodes)} nodes")

    # Add all tree nodes to results
    for uuid_val, node in tree_nodes.items():
        if uuid_val not in visited_uuids:
            visited_uuids.add(uuid_val)
            all_nodes.append(node)

    # ----------------------------------------------------------------
    # Step 4: For each LawNode in tree, find Rules that REFERENCE it
    #         then find the Issue that RAISES_RULE to that Rule
    # ----------------------------------------------------------------
    print(f"\n   Step 4: Finding Issues that cite each LawNode...")

    law_uuids = list(tree_nodes.keys())
    # law_uuid → list of {rule, issues, case_master}
    law_citations: Dict[str, List[Dict]] = defaultdict(list)
    all_case_names: Set[str] = set()
    total_rules = 0
    total_issues = 0

    # Batch query: find all Rules referencing any LawNode in the tree
    rules_by_law = _get_rules_for_law_tree(tx, law_uuids)
    total_rules = sum(len(rules) for rules in rules_by_law.values())
    stats["rules_found"] = total_rules
    print(f"      Found {total_rules} Rules referencing law tree nodes")

    # For each rule, find its Issue(s) and case_master
    for law_uuid, rules in rules_by_law.items():
        for rule in rules:
            # Add rule to visited (but we won't add it to all_nodes — keep it clean)
            rule_uuid = rule["uuid"]

            # Find case_master for this rule
            master = _get_case_master_for_node(tx, rule_uuid)
            if not master:
                continue

            case_name = master["name"]
            all_case_names.add(case_name)

            # Find Issues that RAISES_RULE to this Rule
            issues = _get_issues_for_rule(tx, rule_uuid)

            for issue in issues:
                if issue["uuid"] not in visited_uuids:
                    visited_uuids.add(issue["uuid"])
                    all_nodes.append(issue)
                    total_issues += 1

                law_citations[law_uuid].append({
                    "rule_uuid": rule_uuid,
                    "rule_title": rule.get("title", ""),
                    "issue": issue,
                    "case_name": case_name,
                    "case_master_uuid": master["uuid"],
                })

    stats["issues_found"] = total_issues
    stats["cases_found"] = list(all_case_names)
    stats["case_count"] = len(all_case_names)

    print(f"      Found {total_issues} Issues across {len(all_case_names)} case(s)")
    for case_name in all_case_names:
        print(f"         📋 {case_name}")

    # ----------------------------------------------------------------
    # Step 5: Collect edges and build path representations
    # ----------------------------------------------------------------
    print(f"\n   Step 5: Building tree paths and collecting edges...")

    # Collect all edges between nodes we have
    _all_uuids = list(visited_uuids)
    collected_edges = []

    # HAS_CHILD edges (law tree structure)
    for parent_uuid, child_uuid in tree_edges:
        if parent_uuid in visited_uuids and child_uuid in visited_uuids:
            collected_edges.append({
                "src": parent_uuid,
                "tgt": child_uuid,
                "rel": "HAS_CHILD",
            })

    # REFERENCES edges (Rule → LawNode) — we need to add Rules to make the bridge visible
    # But user wants clean output: only Issues. So we add a virtual edge: Issue → LawNode
    # Actually, let's add the Rules too but keep them minimal
    rules_added: Set[str] = set()
    for law_uuid, citations in law_citations.items():
        for cit in citations:
            rule_uuid = cit["rule_uuid"]
            issue = cit["issue"]

            # Add the Rule node (minimal, for graph connectivity)
            if rule_uuid not in visited_uuids:
                visited_uuids.add(rule_uuid)
                rules_added.add(rule_uuid)
                # Fetch rule details
                rule_node = _get_node_by_uuid(tx, rule_uuid)
                if rule_node:
                    all_nodes.append(rule_node)

            # Edge: Rule → REFERENCES → LawNode
            collected_edges.append({
                "src": rule_uuid,
                "tgt": law_uuid,
                "rel": "REFERENCES",
            })

            # Edge: Issue → RAISES_RULE → Rule
            collected_edges.append({
                "src": issue["uuid"],
                "tgt": rule_uuid,
                "rel": "RAISES_RULE",
            })

    print(f"      Collected {len(collected_edges)} edges")
    print(f"      Added {len(rules_added)} Rule nodes for connectivity")

    # Build path representations
    # One path per target LawNode showing its tree context + citing issues
    uuid_to_node = {n["uuid"]: n for n in all_nodes}

    for law in target_laws:
        law_uuid = law["uuid"]
        law_title = law["title"][:60] if len(law["title"]) > 60 else law["title"]

        # Count ancestors, siblings, and descendants for this target
        ancestors = _walk_ancestors(tx, law_uuid)
        siblings = _walk_siblings(tx, law_uuid)
        descendants = _walk_descendants(tx, law_uuid)
        citations = law_citations.get(law_uuid, [])

        # Also count citations from descendants
        desc_citations = []
        for desc in descendants:
            desc_citations.extend(law_citations.get(desc["uuid"], []))

        # Also count citations from siblings
        sib_citations = []
        for sib in siblings:
            sib_citations.extend(law_citations.get(sib["uuid"], []))

        total_citing_issues = len(citations) + len(desc_citations) + len(sib_citations)
        unique_cases = set()
        for c in citations + desc_citations + sib_citations:
            unique_cases.add(c["case_name"])

        # Build path string
        parts = []
        if ancestors:
            top_ancestor = ancestors[-1]  # highest level
            parts.append(f"🏛️ {top_ancestor['title'][:40]}")
            if len(ancestors) > 1:
                parts.append(f"[{len(ancestors) - 1} intermediate]")

        parts.append(f"📖 {law_title}")

        if siblings:
            parts.append(f"[{len(siblings)} siblings]")

        if descendants:
            parts.append(f"[{len(descendants)} children]")

        if total_citing_issues > 0:
            parts.append(f"⚖️ {total_citing_issues} issue(s) from {len(unique_cases)} case(s)")
        else:
            parts.append("(no cases cite this)")

        # Build path_details
        path_details = []

        # Add tree structure edges
        for parent_uuid, child_uuid in tree_edges:
            parent_node = uuid_to_node.get(parent_uuid)
            child_node = uuid_to_node.get(child_uuid)
            if parent_node and child_node:
                path_details.append({
                    "from_node": parent_node.get("title", ""),
                    "from_uuid": parent_uuid,
                    "from_type": parent_node.get("type", ""),
                    "relationship": "HAS_CHILD",
                    "explanation": "",
                    "category": "law_hierarchy",
                    "to_node": child_node.get("title", ""),
                    "to_uuid": child_uuid,
                    "to_type": child_node.get("type", ""),
                })

        # Add citation edges for this target, its siblings, and its descendants
        relevant_law_uuids = {law_uuid} | {d["uuid"] for d in descendants} | {s["uuid"] for s in siblings}
        for l_uuid in relevant_law_uuids:
            for cit in law_citations.get(l_uuid, []):
                issue = cit["issue"]
                # Issue → RAISES_RULE → Rule → REFERENCES → LawNode
                path_details.append({
                    "from_node": issue.get("title", ""),
                    "from_uuid": issue["uuid"],
                    "from_type": "issue",
                    "relationship": "RAISES_RULE",
                    "explanation": f"Case: {cit['case_name']}",
                    "category": "case_citation",
                    "to_node": cit["rule_title"],
                    "to_uuid": cit["rule_uuid"],
                    "to_type": "rule",
                })
                law_node = uuid_to_node.get(l_uuid)
                if law_node:
                    path_details.append({
                        "from_node": cit["rule_title"],
                        "from_uuid": cit["rule_uuid"],
                        "from_type": "rule",
                        "relationship": "REFERENCES",
                        "explanation": "",
                        "category": "law_bridge",
                        "to_node": law_node.get("title", ""),
                        "to_uuid": l_uuid,
                        "to_type": law_node.get("type", ""),
                    })

        paths_found.append({
            "path_string": " → ".join(parts),
            "path_details": path_details,
            "start_node": ancestors[-1]["title"] if ancestors else law_title,
            "end_node": f"{total_citing_issues} issues",
            "length": len(path_details),
            "score": total_citing_issues,
        })

        print(f"      Path: {' → '.join(parts)}")

    stats["total_paths"] = len(paths_found)
    stats["total_nodes"] = len(all_nodes)

    print(f"\n   ✅ Total: {stats['total_nodes']} nodes, {stats['total_paths']} path(s)")
    print(f"      Law tree: {stats['tree_nodes_total']} nodes "
          f"({stats['ancestor_nodes']} ancestors, {stats['target_law_nodes']} targets, "
          f"{stats.get('sibling_nodes', 0)} siblings, "
          f"{stats['descendant_nodes']} descendants)")
    print(f"      Issues: {stats['issues_found']}, Cases: {stats['case_count']}")

    return all_nodes, stats, paths_found


# ============================================================================
# Helper Functions
# ============================================================================


def _walk_ancestors(tx, node_uuid: str, max_depth: int = 2) -> List[Dict]:
    """
    Walk UP the HAS_CHILD hierarchy from a node.
    Returns list of ancestor nodes ordered from immediate parent to root.
    """
    result = tx.run(
        "MATCH path = (ancestor:LawNode)-[:HAS_CHILD*1..2]->(target:LawNode {uuid: $uuid}) "
        "WITH ancestor, length(path) AS dist "
        "ORDER BY dist ASC "
        "RETURN DISTINCT ancestor.uuid AS uuid, ancestor.title AS title, "
        "       ancestor.content AS content, ancestor.type AS type, dist",
        uuid=node_uuid
    )

    ancestors = []
    seen = set()
    for record in result:
        if record["uuid"] not in seen:
            seen.add(record["uuid"])
            ancestors.append({
                "uuid": record["uuid"],
                "title": record["title"] or "",
                "content": record["content"] or "",
                "type": record["type"] or "",
                "label": "LawNode",
            })
    return ancestors


def _get_ancestor_edges(tx, node_uuid: str, max_depth: int = 2) -> List[Tuple[str, str]]:
    """Get all parent→child edges in the ancestor chain."""
    result = tx.run(
        "MATCH path = (ancestor:LawNode)-[:HAS_CHILD*1..2]->(target:LawNode {uuid: $uuid}) "
        "WITH relationships(path) AS rels "
        "UNWIND rels AS r "
        "WITH startNode(r) AS parent, endNode(r) AS child "
        "RETURN DISTINCT parent.uuid AS parent_uuid, child.uuid AS child_uuid",
        uuid=node_uuid
    )

    edges = []
    for record in result:
        edges.append((record["parent_uuid"], record["child_uuid"]))
    return edges


def _walk_descendants(tx, node_uuid: str, max_depth: int = 2) -> List[Dict]:
    """
    Walk DOWN the HAS_CHILD hierarchy from a node.
    Returns list of descendant nodes.
    """
    result = tx.run(
        "MATCH path = (target:LawNode {uuid: $uuid})-[:HAS_CHILD*1..2]->(descendant:LawNode) "
        "WITH descendant, length(path) AS dist "
        "ORDER BY dist ASC "
        "RETURN DISTINCT descendant.uuid AS uuid, descendant.title AS title, "
        "       descendant.content AS content, descendant.type AS type, dist",
        uuid=node_uuid
    )

    descendants = []
    seen = set()
    for record in result:
        if record["uuid"] not in seen:
            seen.add(record["uuid"])
            descendants.append({
                "uuid": record["uuid"],
                "title": record["title"] or "",
                "content": record["content"] or "",
                "type": record["type"] or "",
                "label": "LawNode",
            })
    return descendants


def _get_descendant_edges(tx, node_uuid: str, max_depth: int = 2) -> List[Tuple[str, str]]:
    """Get all parent→child edges in the descendant tree."""
    result = tx.run(
        "MATCH path = (target:LawNode {uuid: $uuid})-[:HAS_CHILD*1..2]->(descendant:LawNode) "
        "WITH relationships(path) AS rels "
        "UNWIND rels AS r "
        "WITH startNode(r) AS parent, endNode(r) AS child "
        "RETURN DISTINCT parent.uuid AS parent_uuid, child.uuid AS child_uuid",
        uuid=node_uuid
    )
    edges = []
    for record in result:
        edges.append((record["parent_uuid"], record["child_uuid"]))
    return edges


def _walk_siblings(tx, node_uuid: str) -> List[Dict]:
    """
    Find all siblings of a node — other children of the same parent.
    Returns list of sibling nodes (excluding the node itself).
    """
    result = tx.run(
        "MATCH (parent:LawNode)-[:HAS_CHILD]->(target:LawNode {uuid: $uuid}) "
        "MATCH (parent)-[:HAS_CHILD]->(sibling:LawNode) "
        "WHERE sibling.uuid <> $uuid "
        "RETURN DISTINCT sibling.uuid AS uuid, sibling.title AS title, "
        "       sibling.content AS content, sibling.type AS type",
        uuid=node_uuid
    )

    siblings = []
    seen = set()
    for record in result:
        if record["uuid"] not in seen:
            seen.add(record["uuid"])
            siblings.append({
                "uuid": record["uuid"],
                "title": record["title"] or "",
                "content": record["content"] or "",
                "type": record["type"] or "",
                "label": "LawNode",
            })
    return siblings


def _get_sibling_edges(tx, node_uuid: str) -> List[Tuple[str, str]]:
    """
    Get parent→sibling edges for all siblings of the given node.
    Also includes the parent→target edge itself.
    """
    result = tx.run(
        "MATCH (parent:LawNode)-[:HAS_CHILD]->(target:LawNode {uuid: $uuid}) "
        "MATCH (parent)-[:HAS_CHILD]->(sibling:LawNode) "
        "RETURN DISTINCT parent.uuid AS parent_uuid, sibling.uuid AS child_uuid",
        uuid=node_uuid
    )
    edges = []
    for record in result:
        edges.append((record["parent_uuid"], record["child_uuid"]))
    return edges


def _get_rules_for_law_tree(tx, law_uuids: List[str]) -> Dict[str, List[Dict]]:
    """
    Get all Rules that REFERENCE any LawNode in the tree.
    Returns dict: law_uuid → list of rule dicts.
    """
    result = tx.run("""
        MATCH (rule:CaseNode {type: 'rule'})-[:REFERENCES]->(law:LawNode)
        WHERE law.uuid IN $uuids
        RETURN law.uuid AS law_uuid,
               rule.uuid AS rule_uuid,
               COALESCE(rule.node_id, rule.name) AS rule_title,
               rule.content AS rule_content,
               rule.type AS rule_type
    """, uuids=law_uuids)

    rules_by_law: Dict[str, List[Dict]] = defaultdict(list)
    seen_rules: Set[str] = set()
    for record in result:
        rule_uuid = record["rule_uuid"]
        law_uuid = record["law_uuid"]
        if rule_uuid not in seen_rules:
            seen_rules.add(rule_uuid)
            rules_by_law[law_uuid].append({
                "uuid": rule_uuid,
                "title": record["rule_title"] or "",
                "content": record["rule_content"] or "",
                "type": record["rule_type"] or "rule",
                "label": "CaseNode",
            })
        elif rule_uuid in seen_rules:
            # Rule already seen but might reference a different law node
            # Check if it's already in this law's list
            existing = [r for r in rules_by_law[law_uuid] if r["uuid"] == rule_uuid]
            if not existing:
                rules_by_law[law_uuid].append({
                    "uuid": rule_uuid,
                    "title": record["rule_title"] or "",
                    "content": record["rule_content"] or "",
                    "type": record["rule_type"] or "rule",
                    "label": "CaseNode",
                })

    return rules_by_law


def _get_issues_for_rule(tx, rule_uuid: str) -> List[Dict]:
    """Get Issues that RAISES_RULE to a given Rule."""
    result = tx.run("""
        MATCH (issue:CaseNode)-[:RAISES_RULE]->(rule:CaseNode {uuid: $uuid})
        RETURN issue.uuid AS uuid, COALESCE(issue.node_id, issue.name) AS title,
               issue.content AS content, issue.type AS type
    """, uuid=rule_uuid)

    issues = []
    for record in result:
        issues.append({
            "uuid": record["uuid"],
            "title": record["title"] or "",
            "content": record["content"] or "",
            "type": record["type"] or "issue",
            "label": "CaseNode",
        })
    return issues


def _get_case_master_for_node(tx, node_uuid: str) -> Dict:
    """Find the case_master for a given CaseNode via HAS_NODE relationship."""
    result = tx.run("""
        MATCH (master:CaseNode {type: 'case_master'})-[:HAS_NODE]->(n:CaseNode {uuid: $uuid})
        RETURN master.uuid AS uuid, master.name AS name, master.content AS content
    """, uuid=node_uuid).single()

    if result:
        return {
            "uuid": result["uuid"],
            "name": result["name"] or "",
            "content": result["content"] or "",
        }
    return None


def _get_node_by_uuid(tx, node_uuid: str) -> Dict:
    """Fetch a CaseNode by UUID."""
    result = tx.run("""
        MATCH (n:CaseNode {uuid: $uuid})
        RETURN n.uuid AS uuid, COALESCE(n.node_id, n.name) AS title,
               n.content AS content, n.type AS type
    """, uuid=node_uuid).single()

    if result:
        return {
            "uuid": result["uuid"],
            "title": result["title"] or "",
            "content": result["content"] or "",
            "type": result["type"] or "",
            "label": "CaseNode",
        }
    return None


# ============================================================================
# LawNode Search Helpers (reused from find_from_law)
# ============================================================================


def _llm_rerank_law_nodes(llm, user_query: str, candidates: List[Dict], top_k: int) -> List[Dict]:
    """Use LLM to rerank/filter LawNode candidates and pick the most relevant ones."""
    candidate_lines = []
    for i, c in enumerate(candidates):
        title = c.get("title", "")
        content_snippet = (c.get("content", "") or "")[:200].replace("\n", " ")
        node_type = c.get("type", "")
        source = c.get("_source", "unknown")
        candidate_lines.append(
            f"  [{i}] ({node_type}, source={source}) {title}\n"
            f"       Content: {content_snippet}..."
        )

    candidates_text = "\n".join(candidate_lines)

    prompt = f"""You are a legal knowledge graph assistant. The user is searching for specific legal provisions (Articles, Sections, etc.) in a law database.

User query: "{user_query}"

Below are {len(candidates)} candidate LawNodes found from the database. Select the {top_k} MOST RELEVANT ones that the user is actually looking for.

IMPORTANT RULES:
- If the user mentions a specific article number (e.g., "Article 9"), prioritize LawNodes whose TITLE contains that exact article number.
- If the user describes a TOPIC or CONCEPT without mentioning a specific article (e.g., "penalties for data breaches", "consent requirements", "data transfer rules"), select the LawNodes whose CONTENT best matches the described topic.
- Prefer nodes of type "Article" or "Section" over "Chapter" or "Act" (unless the user specifically asks for a chapter/act).
- If a node's title says "Article 9 - ..." and the user asks about "Article 9", that is a STRONG match.
- For descriptive/topical queries, carefully read each candidate's content snippet and pick the ones most semantically relevant to the user's question.
- Do NOT pick unrelated articles just because their content is semantically similar.

Candidates:
{candidates_text}

Return a JSON array of the selected indices (0-based), ordered by relevance (most relevant first).
Example: [3, 0, 7]

Return ONLY the JSON array, nothing else."""

    try:
        response = llm.invoke(prompt)
        response_text = response.content if hasattr(response, "content") else str(response)
        response_text = response_text.strip()

        if "```" in response_text:
            match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', response_text, re.DOTALL)
            if match:
                response_text = match.group(1).strip()

        selected_indices = json.loads(response_text)

        if not isinstance(selected_indices, list):
            print(f"      ⚠️  LLM returned non-list: {response_text}")
            return candidates[:top_k]

        seen = set()
        result = []
        for idx in selected_indices:
            if isinstance(idx, int) and 0 <= idx < len(candidates) and idx not in seen:
                seen.add(idx)
                result.append(candidates[idx])
                if len(result) >= top_k:
                    break

        if result:
            print(f"      ✅ LLM selected indices: {selected_indices[:top_k]}")
            for r in result:
                print(f"         → {r['title'][:70]} ({r.get('type', '')})")
            return result
        else:
            print(f"      ⚠️  LLM returned no valid indices: {response_text}")
            return candidates[:top_k]

    except Exception as e:
        print(f"      ⚠️  LLM reranking failed: {e}")
        candidates.sort(key=lambda x: 0 if x.get("_source") == "neo4j_text" else 1)
        return candidates[:top_k]


def _extract_law_keywords(user_query: str) -> str:
    """Extract law-specific references from a user query."""
    patterns = [
        r'(?:Article|Art\.?)\s*\d+(?:\(\d+\))*(?:\([a-z]\))*(?:\s+(?:of\s+)?(?:the\s+)?(?:GDPR|Regulation|Directive|CTMR|Convention|Act)[^,;.]*)?',
        r'(?:Regulation|Directive)\s*(?:\(EU\)\s*)?\d+[/\d]*',
        r'(?:Section|s\.)\s*\d+(?:\(\d+\))*',
        r'\bGDPR\b',
    ]

    matches = []
    for pattern in patterns:
        found = re.findall(pattern, user_query, re.IGNORECASE)
        matches.extend(found)

    if matches:
        seen = set()
        unique = []
        for m in matches:
            m_stripped = m.strip()
            m_lower = m_stripped.lower()
            if m_lower not in seen:
                is_substring = any(m_lower in existing.lower() for existing in unique)
                if not is_substring:
                    seen.add(m_lower)
                    unique.append(m_stripped)
        return " ".join(unique)

    return ""


def _search_law_nodes_by_text(tx, query: str) -> List[Dict]:
    """Search LawNodes in Neo4j using text matching."""
    results = []
    seen_uuids = set()

    article_patterns = [
        r'(?:Article|Art\.?)\s*(\d+(?:\(\d+\))*(?:\([a-z]\))*)',
        r'(?:Section|s\.)\s*(\d+(?:\(\d+\))*)',
    ]

    search_terms = []
    for pattern in article_patterns:
        found = re.findall(pattern, query, re.IGNORECASE)
        for num in found:
            search_terms.append(f"Article {num}")

    # --- Pass 0: Descriptive/keyword search (when no article number is found) ---
    # This handles queries like "penalties for data breaches" or "consent requirements"
    if not search_terms:
        _stop_words = {
            'a', 'an', 'the', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
            'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
            'should', 'may', 'might', 'shall', 'can', 'need', 'must',
            'i', 'me', 'my', 'we', 'our', 'you', 'your', 'he', 'she', 'it',
            'they', 'them', 'their', 'this', 'that', 'these', 'those',
            'what', 'which', 'who', 'whom', 'how', 'when', 'where', 'why',
            'and', 'or', 'but', 'if', 'of', 'at', 'by', 'for', 'with',
            'about', 'to', 'from', 'in', 'on', 'into', 'not', 'no', 'so',
            'find', 'show', 'tell', 'give', 'get', 'cases', 'case', 'law',
            'laws', 'legal', 'provision', 'provisions', 'article', 'articles',
            'related', 'regarding', 'concerning', 'about', 'under', 'gdpr',
        }
        words = re.findall(r'\b[a-zA-Z]{3,}\b', query.lower())
        keywords = [w for w in words if w not in _stop_words]

        if keywords:
            print(f"      Pass 0: Descriptive keyword search (keywords: {keywords})")
            for kw in keywords[:4]:
                try:
                    result = tx.run(
                        """
                        MATCH (n:LawNode)
                        WHERE toLower(n.title) CONTAINS $kw
                           OR toLower(n.content) CONTAINS $kw
                        RETURN n.uuid as uuid, n.title as title, n.content as content, n.type as type
                        LIMIT 10
                        """,
                        kw=kw
                    )
                    for record in result:
                        if record["uuid"] not in seen_uuids:
                            seen_uuids.add(record["uuid"])
                            results.append({
                                "uuid": record["uuid"],
                                "title": record["title"] or "",
                                "content": record["content"] or "",
                                "type": record["type"] or "",
                                "label": "LawNode",
                            })
                except Exception as e:
                    print(f"      ⚠️  Neo4j keyword search error for '{kw}': {e}")
            print(f"         Found {len(results)} LawNodes from keyword search")

        return results

    # --- Pass 1: Title-only search (highest precision) ---
    for term in search_terms:
        try:
            result = tx.run(
                """
                MATCH (n:LawNode)
                WHERE n.title STARTS WITH $term_dash
                   OR n.title STARTS WITH $term_paren
                   OR n.title = $term
                   OR n.title CONTAINS $term_dash
                RETURN n.uuid as uuid, n.title as title, n.content as content, n.type as type
                LIMIT 20
                """,
                term=term,
                term_dash=f"{term} -",
                term_paren=f"{term}(",
            )
            for record in result:
                if record["uuid"] not in seen_uuids:
                    seen_uuids.add(record["uuid"])
                    results.append({
                        "uuid": record["uuid"],
                        "title": record["title"] or "",
                        "content": record["content"] or "",
                        "type": record["type"] or "",
                        "label": "LawNode",
                    })
        except Exception as e:
            print(f"      ⚠️  Neo4j title search error for '{term}': {e}")

    # --- Pass 2: Broader title CONTAINS search ---
    if not results:
        for term in search_terms:
            try:
                result = tx.run(
                    """
                    MATCH (n:LawNode)
                    WHERE n.title CONTAINS $term
                    RETURN n.uuid as uuid, n.title as title, n.content as content, n.type as type
                    LIMIT 20
                    """,
                    term=term
                )
                for record in result:
                    if record["uuid"] not in seen_uuids:
                        seen_uuids.add(record["uuid"])
                        results.append({
                            "uuid": record["uuid"],
                            "title": record["title"] or "",
                            "content": record["content"] or "",
                            "type": record["type"] or "",
                            "label": "LawNode",
                        })
            except Exception as e:
                print(f"      ⚠️  Neo4j broad title search error for '{term}': {e}")

    # --- Pass 3: Content search as last resort ---
    if not results:
        for term in search_terms:
            try:
                result = tx.run(
                    """
                    MATCH (n:LawNode)
                    WHERE n.content CONTAINS $term
                    RETURN n.uuid as uuid, n.title as title, n.content as content, n.type as type
                    LIMIT 10
                    """,
                    term=term
                )
                for record in result:
                    if record["uuid"] not in seen_uuids:
                        seen_uuids.add(record["uuid"])
                        results.append({
                            "uuid": record["uuid"],
                            "title": record["title"] or "",
                            "content": record["content"] or "",
                            "type": record["type"] or "",
                            "label": "LawNode",
                        })
            except Exception as e:
                print(f"      ⚠️  Neo4j content search error for '{term}': {e}")

    return results


def _resolve_law_node(tx, vector_node: Dict) -> Dict:
    """Resolve a vector search result to a Neo4j LawNode."""
    uuid_val = vector_node.get("uuid", "")
    title = vector_node.get("title", "")

    if uuid_val:
        result = tx.run(
            """
            MATCH (n:LawNode {uuid: $uuid})
            RETURN n.uuid as uuid, n.title as title, n.content as content, n.type as type
            """,
            uuid=uuid_val
        ).single()

        if result:
            return {
                "uuid": result["uuid"],
                "title": result["title"] or "",
                "content": result["content"] or "",
                "type": result["type"] or "",
                "label": "LawNode",
            }

    if title:
        result = tx.run(
            """
            MATCH (n:LawNode {title: $title})
            RETURN n.uuid as uuid, n.title as title, n.content as content, n.type as type
            """,
            title=title
        ).single()

        if result:
            return {
                "uuid": result["uuid"],
                "title": result["title"] or "",
                "content": result["content"] or "",
                "type": result["type"] or "",
                "label": "LawNode",
            }

    return None
