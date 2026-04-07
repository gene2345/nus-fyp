"""Strategy: Issue Hub (Issue-Centric Retrieval)

Issue nodes are designed as "hubs" that connect Facts to Rules.
This strategy uses them as the natural entry point for legal queries.

Hub expansion (full IRAC):

1. Vector search on issues table to find most relevant Issue node(s)
2. From the Issue hub, traverse ALL connected edges:
   - RAISES_FACT → Facts
   - RAISES_RULE → Rules
   - From Rules: ← INTERPRETS (Interpretations)
   - From Rules: ← APPLIES_RULE (Applications)
   - From Applications: ← BASED_ON (Conclusions)
   - From Rules: REFERENCES → LawNodes
3. Assemble the complete context from the Issue hub outward
"""
from typing import List, Dict, Tuple, Set


def strategy_issue_hub(
    tx,
    seed_nodes: List[Dict],
    user_query: str,
    vector_search_fn,
    top_k_issues: int = 1
) -> Tuple[List[Dict], Dict, List[Dict]]:
    """
    ISSUE_HUB Strategy: Issue-Centric Retrieval

    Issue nodes act as "hubs" connecting facts to rules. This strategy
    finds the most relevant Issue node(s) and expands outward to build
    a complete legal reasoning context.

    Args:
        tx: Neo4j transaction
        seed_nodes: Initial nodes from vector search (may contain issues)
        user_query: User's question
        vector_search_fn: Function to search LanceDB
        top_k_issues: Number of Issue starting nodes to retrieve from vector search (controlled by top_paths UI slider)

    Returns:
        Tuple of (all_nodes, stats, paths_found)
    """
    print(f"   Using Issue-Hub Strategy (top_k_issues={top_k_issues})...")

    all_nodes = []
    visited_uuids: Set[str] = set()
    paths_found = []
    stats = {
        "issues_matched": 0,
        "facts_found": 0,
        "rules_found": 0,
        "interpretations_found": 0,
        "applications_found": 0,
        "conclusions_found": 0,
        "law_nodes_found": 0,
        "total_paths": 0,
        "total_nodes": 0,
    }

    # Step 1: Find the most relevant Issue node(s) via vector search
    print("\n   Step 1: Searching for relevant Issue nodes...")

    issue_results = vector_search_fn(
        query=user_query,
        top_k=top_k_issues,
        search_scope="issues"
    )

    # Also check seed_nodes for any issues
    issue_uuids_from_seed = set()
    for node in seed_nodes:
        if node.get("type") == "issue":
            issue_uuids_from_seed.add(node.get("uuid", ""))

    # Resolve issue nodes to Neo4j
    issue_nodes = []
    for node in issue_results:
        uuid_val = node.get("uuid", "")
        title = node.get("title", "")

        # Try by uuid first, then by node_id
        result = tx.run(
            """
            MATCH (n:CaseNode {uuid: $uuid})
            WHERE n.type = 'issue'
            RETURN n.uuid as uuid, n.node_id as node_id, n.content as content,
                   n.type as type
            """,
            uuid=uuid_val
        ).single()

        if not result and title:
            result = tx.run(
                """
                MATCH (n:CaseNode {node_id: $node_id})
                WHERE n.type = 'issue'
                RETURN n.uuid as uuid, n.node_id as node_id, n.content as content,
                       n.type as type
                """,
                node_id=title
            ).single()

        if result:
            issue_nodes.append({
                "uuid": result["uuid"],
                "title": result["node_id"],
                "content": result["content"] or "",
                "type": "issue",
                "label": "CaseNode",
            })

    # Deduplicate issue nodes by uuid (same issue can appear multiple times
    # in vector search results due to multiple embeddings/chunks)
    seen_uuids = set()
    unique_issue_nodes = []
    for node in issue_nodes:
        if node["uuid"] not in seen_uuids:
            seen_uuids.add(node["uuid"])
            unique_issue_nodes.append(node)
    issue_nodes = unique_issue_nodes

    stats["issues_matched"] = len(issue_nodes)
    print(f"      Found {len(issue_nodes)} Issue nodes (deduplicated)")

    if not issue_nodes:
        print("   ⚠️  No Issue nodes found. Falling back to seed nodes.")
        stats["total_nodes"] = 0
        return all_nodes, stats, paths_found

    for i, issue in enumerate(issue_nodes, 1):
        print(f"      Issue {i}: {issue['title']} — {issue['content'][:80]}...")

    # Step 2: For each Issue node, expand the hub
    print(f"\n   Step 2: Expanding Issue hubs...")

    for issue_idx, issue_node in enumerate(issue_nodes):
        issue_uuid = issue_node["uuid"]
        issue_title = issue_node["title"]
        print(f"\n   🔵 Issue Hub {issue_idx + 1}: {issue_title}")

        # Add the issue node itself
        if issue_uuid not in visited_uuids:
            visited_uuids.add(issue_uuid)
            all_nodes.append(issue_node)

        # ---- Expand: RAISES_FACT → Facts ----
        facts = _get_connected(tx, issue_uuid, "RAISES_FACT", "outgoing")
        for f in facts:
            if f["uuid"] not in visited_uuids:
                visited_uuids.add(f["uuid"])
                all_nodes.append(f)
                stats["facts_found"] += 1

        print(f"      📄 Facts: {len(facts)} ({', '.join(f['title'] for f in facts[:5])}{'...' if len(facts) > 5 else ''})")

        # ---- Expand: RAISES_RULE → Rules ----
        rules = _get_connected(tx, issue_uuid, "RAISES_RULE", "outgoing")
        for r in rules:
            if r["uuid"] not in visited_uuids:
                visited_uuids.add(r["uuid"])
                all_nodes.append(r)
                stats["rules_found"] += 1

        print(f"      📜 Rules: {len(rules)} ({', '.join(r['title'] for r in rules[:5])}{'...' if len(rules) > 5 else ''})")

        # ---- For each Rule: find Interpretations (INTERPRETS → Rule) ----
        interpretations = []
        interp_to_rule = {}  # interp_uuid → rule that it interprets
        for rule in rules:
            interps = _get_connected(tx, rule["uuid"], "INTERPRETS", "incoming")
            for interp in interps:
                if interp["uuid"] not in visited_uuids:
                    visited_uuids.add(interp["uuid"])
                    all_nodes.append(interp)
                    interpretations.append(interp)
                    interp_to_rule[interp["uuid"]] = rule
                    stats["interpretations_found"] += 1

        if interpretations:
            print(f"      🔍 Interpretations: {len(interpretations)} ({', '.join(i['title'] for i in interpretations[:3])})")

        # ---- For each Rule: find Applications (APPLIES_RULE → Rule) ----
        applications = []
        app_to_rule = {}  # app_uuid → rule that it applies
        for rule in rules:
            apps = _get_connected(tx, rule["uuid"], "APPLIES_RULE", "incoming")
            for app in apps:
                if app["uuid"] not in visited_uuids:
                    visited_uuids.add(app["uuid"])
                    all_nodes.append(app)
                    applications.append(app)
                    app_to_rule[app["uuid"]] = rule
                    stats["applications_found"] += 1

        if applications:
            print(f"      ⚙️ Applications: {len(applications)} ({', '.join(a['title'] for a in applications[:3])})")

        # ---- For each Application: find Conclusions (BASED_ON → Application) ----
        conclusions = []
        conc_to_app = {}  # conc_uuid → application that it's based on
        for app in applications:
            concs = _get_connected(tx, app["uuid"], "BASED_ON", "incoming")
            for conc in concs:
                if conc["uuid"] not in visited_uuids:
                    visited_uuids.add(conc["uuid"])
                    all_nodes.append(conc)
                    conclusions.append(conc)
                    conc_to_app[conc["uuid"]] = app
                    stats["conclusions_found"] += 1

        if conclusions:
            print(f"      ✅ Conclusions: {len(conclusions)} ({', '.join(c['title'] for c in conclusions[:3])})")

        # ---- For each Rule: find linked Law nodes (REFERENCES → LawNode) ----
        law_nodes = []
        law_to_rule = {}  # law_uuid → rule that references it
        for rule in rules:
            laws = _get_referenced_laws(tx, rule["uuid"])
            for law in laws:
                if law["uuid"] not in visited_uuids:
                    visited_uuids.add(law["uuid"])
                    all_nodes.append(law)
                    law_nodes.append(law)
                    law_to_rule[law["uuid"]] = rule
                    stats["law_nodes_found"] += 1

        if law_nodes:
            print(f"      📖 Law Nodes: {len(law_nodes)} ({', '.join(l['title'][:40] for l in law_nodes[:3])})")

        # ---- Build path representation ----
        path_parts = [f"{issue_title} (issue)"]
        if facts:
            path_parts.append(f"[{len(facts)} facts]")
        if rules:
            path_parts.append(f"[{len(rules)} rules]")
        if interpretations:
            path_parts.append(f"[{len(interpretations)} interpretations]")
        if applications:
            path_parts.append(f"[{len(applications)} applications]")
        if conclusions:
            path_parts.append(f"[{len(conclusions)} conclusions]")
        if law_nodes:
            path_parts.append(f"[{len(law_nodes)} law nodes]")

        path_details = []

        # Build edge-level details for the path
        for f in facts:
            path_details.append({
                "from_node": issue_title,
                "from_uuid": issue_uuid,
                "from_type": "issue",
                "relationship": "RAISES_FACT",
                "explanation": "",
                "category": "",
                "to_node": f["title"],
                "to_uuid": f["uuid"],
                "to_type": f["type"],
            })

        for r in rules:
            path_details.append({
                "from_node": issue_title,
                "from_uuid": issue_uuid,
                "from_type": "issue",
                "relationship": "RAISES_RULE",
                "explanation": "",
                "category": "",
                "to_node": r["title"],
                "to_uuid": r["uuid"],
                "to_type": r["type"],
            })

        for interp in interpretations:
            target_rule = interp_to_rule.get(interp["uuid"])
            path_details.append({
                "from_node": interp["title"],
                "from_uuid": interp["uuid"],
                "from_type": "interpretation",
                "relationship": "INTERPRETS",
                "explanation": "",
                "category": "",
                "to_node": target_rule["title"] if target_rule else "rule",
                "to_uuid": target_rule["uuid"] if target_rule else "",
                "to_type": "rule",
            })

        for app in applications:
            target_rule = app_to_rule.get(app["uuid"])
            path_details.append({
                "from_node": app["title"],
                "from_uuid": app["uuid"],
                "from_type": "application",
                "relationship": "APPLIES_RULE",
                "explanation": "",
                "category": "",
                "to_node": target_rule["title"] if target_rule else "rule",
                "to_uuid": target_rule["uuid"] if target_rule else "",
                "to_type": "rule",
            })

        for conc in conclusions:
            target_app = conc_to_app.get(conc["uuid"])
            path_details.append({
                "from_node": conc["title"],
                "from_uuid": conc["uuid"],
                "from_type": "conclusion",
                "relationship": "BASED_ON",
                "explanation": "",
                "category": "",
                "to_node": target_app["title"] if target_app else "application",
                "to_uuid": target_app["uuid"] if target_app else "",
                "to_type": "application",
            })

        for law in law_nodes:
            source_rule = law_to_rule.get(law["uuid"])
            path_details.append({
                "from_node": source_rule["title"] if source_rule else "rule",
                "from_uuid": source_rule["uuid"] if source_rule else "",
                "from_type": "rule",
                "relationship": "REFERENCES",
                "explanation": "",
                "category": "",
                "to_node": law["title"],
                "to_uuid": law["uuid"],
                "to_type": law["type"],
            })

        paths_found.append({
            "path_string": " → ".join(path_parts),
            "path_details": path_details,
            "start_node": issue_title,
            "end_node": law_nodes[-1]["title"] if law_nodes else (rules[-1]["title"] if rules else "N/A"),
            "length": len(path_parts),
            "score": 1.0,
        })

    stats["total_paths"] = len(paths_found)
    stats["total_nodes"] = len(all_nodes)

    print(f"\n   ✅ Total: {stats['total_nodes']} nodes across {stats['total_paths']} issue hub(s)")
    print(f"      Facts={stats['facts_found']}, Rules={stats['rules_found']}, "
          f"Interp={stats['interpretations_found']}, Apps={stats['applications_found']}, "
          f"Conc={stats['conclusions_found']}, Law={stats['law_nodes_found']}")

    return all_nodes, stats, paths_found


# ============================================================================
# Helper Functions
# ============================================================================


def _get_connected(tx, node_uuid: str, rel_type: str,
                   direction: str = "outgoing") -> List[Dict]:
    """
    Get nodes connected via a specific relationship type.

    Args:
        tx: Neo4j transaction
        node_uuid: Source node UUID
        rel_type: Relationship type (e.g., RAISES_FACT)
        direction: "outgoing" (source→target) or "incoming" (target→source)
    """
    if direction == "outgoing":
        query = f"""
        MATCH (source:CaseNode {{uuid: $uuid}})-[:{rel_type}]->(target:CaseNode)
        RETURN target.uuid as uuid, COALESCE(target.node_id, target.name) as title,
               target.content as content, target.type as type
        """
    else:
        query = f"""
        MATCH (source:CaseNode)-[:{rel_type}]->(target:CaseNode {{uuid: $uuid}})
        RETURN source.uuid as uuid, COALESCE(source.node_id, source.name) as title,
               source.content as content, source.type as type
        """

    result = tx.run(query, uuid=node_uuid)
    nodes = []
    for record in result:
        nodes.append({
            "uuid": record["uuid"],
            "title": record["title"] or "",
            "content": record["content"] or "",
            "type": record["type"] or "",
            "label": "CaseNode",
        })
    return nodes


def _get_referenced_laws(tx, rule_uuid: str) -> List[Dict]:
    """Get LawNodes referenced by a Rule CaseNode"""
    query = """
    MATCH (rule:CaseNode {uuid: $uuid})-[:REFERENCES]->(law:LawNode)
    RETURN law.uuid as uuid, law.title as title, law.content as content,
           law.type as type
    """
    result = tx.run(query, uuid=rule_uuid)
    nodes = []
    for record in result:
        nodes.append({
            "uuid": record["uuid"],
            "title": record["title"] or "",
            "content": record["content"] or "",
            "type": record["type"] or "",
            "label": "LawNode",
        })
    return nodes
