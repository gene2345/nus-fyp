"""Strategy: Reasoning Chain (Application-Centric Chain Walking)

This strategy builds complete IRAC reasoning chains starting from
Application nodes as the ONLY entry point (the reasoning hub).

Application is the natural center of IRAC — it bridges Rules + Facts to Conclusions.
It has 3 direct edge types (APPLIES_RULE→Rule, USES_FACT→Fact, BASED_ON←Conclusion),
making it the most connected node type and requiring only 2 hops to reach all 6 types.

1. Vector search ONLY on the applications table to find chain seeds
2. From each matched Application node, walk the graph:
   - APPLIES_RULE → Rule
   - USES_FACT → Fact
   - BASED_ON ← Conclusion
   - Rule ← RAISES_RULE ← Issue
   - Rule ← INTERPRETS ← Interpretation
   - Issue → RAISES_FACT → Facts (additional)
3. Assemble complete chains: Fact → Issue → Rule → Interpretation + Application → Conclusion

Unlike Issue Hub (which starts from issues) or Find Best Path (which pathfinds),
this strategy is application-first: the legal reasoning application is the seed,
and we walk outward to discover the full IRAC context.
"""
from typing import List, Dict, Tuple, Set


def strategy_reasoning_chain(
    tx,
    seed_nodes: List[Dict],
    user_query: str,
    vector_search_fn,
    top_k_apps: int = 1
) -> Tuple[List[Dict], Dict, List[Dict]]:
    """
    REASONING_CHAIN Strategy: Build reasoning chains from Application nodes.

    This strategy uses Applications as the ONLY vector search entry point.
    Application is the IRAC hub — it connects directly to Rules (APPLIES_RULE),
    Facts (USES_FACT), and Conclusions (BASED_ON). From Rules, we discover
    Issues and Interpretations. This gives us all 6 IRAC node types within
    2 hops, making Application the most efficient seed.

    Args:
        tx: Neo4j transaction
        seed_nodes: Initial nodes from vector search
        user_query: User's question
        vector_search_fn: Function to search LanceDB
        top_k_apps: Number of Application starting nodes to retrieve from vector search (controlled by top_paths UI slider)

    Returns:
        Tuple of (all_nodes, stats, paths_found)
    """
    print(f"   Using Reasoning-Chain Strategy (top_k={top_k_apps})...")

    all_nodes = []
    visited_uuids: Set[str] = set()
    paths_found = []
    stats = {
        "applications_matched": 0,
        "facts_found": 0,
        "rules_found": 0,
        "issues_found": 0,
        "interpretations_found": 0,
        "conclusions_found": 0,
        "chains_built": 0,
        "total_nodes": 0,
    }

    # Step 1: Vector search ONLY on applications (the chain seeds / IRAC hub)
    print("\n   Step 1: Searching for Application nodes (chain seeds / IRAC hub)...")

    app_results = vector_search_fn(
        query=user_query,
        top_k=top_k_apps,
        search_scope="applications"
    )

    # Resolve to Neo4j and deduplicate by uuid
    seen_uuids: Set[str] = set()

    application_nodes = []
    for node in app_results:
        resolved = _resolve_case_node(tx, node)
        if resolved and resolved["type"] == "application" and resolved["uuid"] not in seen_uuids:
            seen_uuids.add(resolved["uuid"])
            application_nodes.append(resolved)
            stats["applications_matched"] += 1

    print(f"      Found {stats['applications_matched']} application seeds (deduplicated)")

    # Step 2: Build chains from application nodes
    print(f"\n   Step 2: Building reasoning chains from applications...")

    for chain_idx, app_node in enumerate(application_nodes):
        a_uuid = app_node["uuid"]
        a_title = app_node["title"]

        print(f"\n   🔗 Chain {chain_idx + 1}: {a_title} (application)")

        # Add the application node itself
        if a_uuid not in visited_uuids:
            visited_uuids.add(a_uuid)
            all_nodes.append(app_node)

        # Walk: APPLIES_RULE → Rule
        rules = _get_outgoing(tx, a_uuid, "APPLIES_RULE")
        for r in rules:
            if r["uuid"] not in visited_uuids:
                visited_uuids.add(r["uuid"])
                all_nodes.append(r)
                stats["rules_found"] += 1

        if rules:
            print(f"      Applies rules: {[r['title'] for r in rules]}")

        # Walk: USES_FACT → Fact (direct facts used by this application)
        direct_facts = _get_outgoing(tx, a_uuid, "USES_FACT")
        facts = []
        for f in direct_facts:
            if f["uuid"] not in visited_uuids:
                visited_uuids.add(f["uuid"])
                all_nodes.append(f)
                facts.append(f)
                stats["facts_found"] += 1

        if facts:
            print(f"      Uses facts: {[f['title'] for f in facts[:5]]}{'...' if len(facts) > 5 else ''}")

        # Walk: BASED_ON ← Conclusion (conclusions based on this application)
        concs = _get_incoming(tx, a_uuid, "BASED_ON")
        for conc in concs:
            if conc["uuid"] not in visited_uuids:
                visited_uuids.add(conc["uuid"])
                all_nodes.append(conc)
                stats["conclusions_found"] += 1

        if concs:
            print(f"      Conclusions: {[c['title'] for c in concs[:3]]}")

        # For each Rule: find Issues that raise it
        issues = []
        for rule in rules:
            rule_issues = _get_incoming(tx, rule["uuid"], "RAISES_RULE")
            for issue in rule_issues:
                if issue["uuid"] not in visited_uuids:
                    visited_uuids.add(issue["uuid"])
                    all_nodes.append(issue)
                    issues.append(issue)
                    stats["issues_found"] += 1

        if issues:
            print(f"      Issues: {[i['title'] for i in issues]}")

        # For each Rule: find Interpretations
        interps = []
        for rule in rules:
            rule_interps = _get_incoming(tx, rule["uuid"], "INTERPRETS")
            for interp in rule_interps:
                if interp["uuid"] not in visited_uuids:
                    visited_uuids.add(interp["uuid"])
                    all_nodes.append(interp)
                    interps.append(interp)
                    stats["interpretations_found"] += 1

        if interps:
            print(f"      Interpretations: {[i['title'] for i in interps[:3]]}")

        # For each Issue: find additional Facts (RAISES_FACT)
        for issue in issues:
            issue_facts = _get_outgoing(tx, issue["uuid"], "RAISES_FACT")
            for f in issue_facts:
                if f["uuid"] not in visited_uuids:
                    visited_uuids.add(f["uuid"])
                    all_nodes.append(f)
                    stats["facts_found"] += 1

        # Build path representation (IRAC order: Fact → Issue → Rule → Interpretation + Application → Conclusion)
        chain_parts = []
        all_facts_in_chain = [f for f in all_nodes if f.get("type") == "fact" and f["uuid"] in visited_uuids]
        if facts:
            chain_parts.append(f"Facts({', '.join(f['title'] for f in facts[:3])}{'...' if len(facts) > 3 else ''})")
        if issues:
            chain_parts.append(f"Issues({', '.join(i['title'] for i in issues)})")
        if rules:
            chain_parts.append(f"Rules({', '.join(r['title'] for r in rules)})")
        if interps:
            chain_parts.append(f"Interp({', '.join(i['title'] for i in interps[:3])}{'...' if len(interps) > 3 else ''})")
        chain_parts.append(f"{a_title} (application)")
        if concs:
            chain_parts.append(f"Conc({', '.join(c['title'] for c in concs[:3])}{'...' if len(concs) > 3 else ''})")

        path_details = []
        # Application → Rule edges
        for rule in rules:
            path_details.append({
                "from_node": a_title,
                "from_uuid": a_uuid,
                "from_type": "application",
                "relationship": "APPLIES_RULE",
                "explanation": "",
                "category": "",
                "to_node": rule["title"],
                "to_uuid": rule["uuid"],
                "to_type": "rule",
            })

        # Application → Fact edges
        for f in facts:
            path_details.append({
                "from_node": a_title,
                "from_uuid": a_uuid,
                "from_type": "application",
                "relationship": "USES_FACT",
                "explanation": "",
                "category": "",
                "to_node": f["title"],
                "to_uuid": f["uuid"],
                "to_type": "fact",
            })

        # Conclusion → Application edges
        for conc in concs:
            path_details.append({
                "from_node": conc["title"],
                "from_uuid": conc["uuid"],
                "from_type": "conclusion",
                "relationship": "BASED_ON",
                "explanation": "",
                "category": "",
                "to_node": a_title,
                "to_uuid": a_uuid,
                "to_type": "application",
            })

        # Issue → Rule edges
        for issue in issues:
            for rule in rules:
                path_details.append({
                    "from_node": issue["title"],
                    "from_uuid": issue["uuid"],
                    "from_type": "issue",
                    "relationship": "RAISES_RULE",
                    "explanation": "",
                    "category": "",
                    "to_node": rule["title"],
                    "to_uuid": rule["uuid"],
                    "to_type": "rule",
                })

        # Interpretation → Rule edges
        for interp in interps:
            for rule in rules:
                path_details.append({
                    "from_node": interp["title"],
                    "from_uuid": interp["uuid"],
                    "from_type": "interpretation",
                    "relationship": "INTERPRETS",
                    "explanation": "",
                    "category": "",
                    "to_node": rule["title"],
                    "to_uuid": rule["uuid"],
                    "to_type": "rule",
                })

        paths_found.append({
            "path_string": " → ".join(chain_parts),
            "path_details": path_details,
            "start_node": chain_parts[0] if chain_parts else "",
            "end_node": chain_parts[-1] if chain_parts else "",
            "length": len(chain_parts),
            "score": 1.0,
        })

        stats["chains_built"] += 1

    # (No additional vector searches: Reasoning Chain discovers all context
    #  purely by walking edges from Application seeds — the IRAC hub.)

    stats["total_nodes"] = len(all_nodes)

    print(f"\n   ✅ Built {stats['chains_built']} chains, {stats['total_nodes']} total nodes")
    print(f"      Facts={stats['facts_found']}, Rules={stats['rules_found']}, "
          f"Issues={stats['issues_found']}, Interp={stats['interpretations_found']}, "
          f"Apps={stats['applications_matched']}, Conc={stats['conclusions_found']}")

    return all_nodes, stats, paths_found


# ============================================================================
# Helper Functions
# ============================================================================


def _resolve_case_node(tx, vector_node: Dict) -> Dict:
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


def _get_outgoing(tx, node_uuid: str, rel_type: str) -> List[Dict]:
    """Get nodes via outgoing relationship: (node)-[rel]->(target)"""
    query = f"""
    MATCH (source:CaseNode {{uuid: $uuid}})-[:{rel_type}]->(target:CaseNode)
    RETURN target.uuid as uuid, COALESCE(target.node_id, target.name) as title,
           target.content as content, target.type as type
    """
    result = tx.run(query, uuid=node_uuid)
    return [
        {
            "uuid": r["uuid"],
            "title": r["title"] or "",
            "content": r["content"] or "",
            "type": r["type"] or "",
            "label": "CaseNode",
        }
        for r in result
    ]


def _get_incoming(tx, node_uuid: str, rel_type: str) -> List[Dict]:
    """Get nodes via incoming relationship: (source)-[rel]->(node)"""
    query = f"""
    MATCH (source:CaseNode)-[:{rel_type}]->(target:CaseNode {{uuid: $uuid}})
    RETURN source.uuid as uuid, COALESCE(source.node_id, source.name) as title,
           source.content as content, source.type as type
    """
    result = tx.run(query, uuid=node_uuid)
    return [
        {
            "uuid": r["uuid"],
            "title": r["title"] or "",
            "content": r["content"] or "",
            "type": r["type"] or "",
            "label": "CaseNode",
        }
        for r in result
    ]
