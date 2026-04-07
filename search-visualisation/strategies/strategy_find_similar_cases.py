"""
Strategy: Find Similar Cases (Case-Master Frequency + LawNode Bridge)

This strategy identifies the most relevant SOURCE case(s) by ranking
case_masters by how many vector-search seed nodes belong to them.
Then it selectively expands only the relevant IRAC subgraph from those
seeds, finds shared LawNodes, and bridges to TARGET cases that cite
the same laws — expanding only the bridging Rules' IRAC chains.

Flow:
1. Vector search for relevant nodes (rules, issues, facts, interpretations)
2. For each seed, find its case_master (via HAS_NODE)
3. Rank case_masters by frequency → pick top_paths as SOURCE cases
4. For each SOURCE case:
   a. Get only the seed nodes belonging to this case
   b. Walk their IRAC chain (seeds → connected rules → interps/apps/conclusions)
   c. From Rules found, get REFERENCES → LawNodes
5. From those LawNodes, find OTHER Rules that also REFERENCE them
6. From those other Rules, find their case_masters → TARGET cases
7. For each TARGET case: expand only the bridging Rules' IRAC chain
8. Build paths: SourceCase → [shared LawNodes] → TargetCase
"""

from typing import List, Dict, Tuple, Set
from collections import Counter


def strategy_find_similar_cases(
    tx,
    seed_nodes: List[Dict],
    user_query: str,
    vector_search_fn,
    top_k_seeds: int = 1
) -> Tuple[List[Dict], Dict, List[Dict]]:
    """
    FIND_SIMILAR_CASES Strategy: Case-master frequency ranking + LawNode bridge.

    Identifies the most relevant source case(s) by ranking case_masters
    by how many vector-search seeds belong to them, then selectively
    expands the relevant IRAC subgraph and bridges to target cases
    via shared LawNodes.

    Args:
        tx: Neo4j transaction
        seed_nodes: Initial nodes from vector search (unused — strategy does its own)
        user_query: User's question
        vector_search_fn: Function to search LanceDB
        top_k_seeds: Number of source case_masters to select as starting points (controlled by top_paths UI slider)

    Returns:
        Tuple of (all_nodes, stats, paths_found)
    """
    print(f"   Using Find-Similar-Cases Strategy (top_k_seeds={top_k_seeds})...")

    all_nodes = []
    visited_uuids: Set[str] = set()
    paths_found = []
    stats = {
        "seed_nodes_found": 0,
        "source_cases": 0,
        "source_irac_nodes": 0,
        "law_nodes_found": 0,
        "target_cases": 0,
        "target_irac_nodes": 0,
        "cases_found": [],
        "total_paths": 0,
        "total_nodes": 0,
    }

    # ----------------------------------------------------------------
    # Step 1: Vector search for relevant nodes from the query
    # ----------------------------------------------------------------
    print("\n   Step 1: Searching for relevant nodes from query...")

    rule_results = vector_search_fn(query=user_query, top_k=5, search_scope="rules")
    issue_results = vector_search_fn(query=user_query, top_k=5, search_scope="issues")
    fact_results = vector_search_fn(query=user_query, top_k=3, search_scope="facts")
    interp_results = vector_search_fn(query=user_query, top_k=3, search_scope="interpretations")

    # Resolve and deduplicate
    resolved_seeds = []
    seen_seed_uuids: Set[str] = set()

    for results_list in [rule_results, issue_results, fact_results, interp_results]:
        for node in results_list:
            resolved = _resolve_case_node(tx, node)
            if resolved and resolved["uuid"] not in seen_seed_uuids:
                seen_seed_uuids.add(resolved["uuid"])
                resolved_seeds.append(resolved)

    stats["seed_nodes_found"] = len(resolved_seeds)
    print(f"      Found {len(resolved_seeds)} seed nodes (deduplicated)")

    for n in resolved_seeds[:8]:
        print(f"      · {n['title']} ({n['type']})")

    if not resolved_seeds:
        print("   ⚠️  No seed nodes found. Cannot find similar cases.")
        stats["total_nodes"] = 0
        return all_nodes, stats, paths_found

    # ----------------------------------------------------------------
    # Step 2: For each seed, find its case_master via HAS_NODE
    # ----------------------------------------------------------------
    print("\n   Step 2: Finding case_masters for each seed node...")

    seed_to_master = {}  # seed_uuid → { master_uuid, master_name }
    master_counter = Counter()  # master_uuid → count of seeds

    for seed in resolved_seeds:
        master = _get_case_master_for_node(tx, seed["uuid"])
        if master:
            seed_to_master[seed["uuid"]] = master
            master_counter[master["uuid"]] += 1

    print(f"      Case master distribution:")
    for master_uuid, count in master_counter.most_common():
        master_info = next(
            (v for v in seed_to_master.values() if v["uuid"] == master_uuid), None
        )
        name = master_info["name"] if master_info else "Unknown"
        print(f"         {name}: {count} seed(s)")

    if not master_counter:
        print("   ⚠️  No case_masters found for any seed. Falling back to seed expansion.")
        # Fallback: just add seeds
        for node in resolved_seeds:
            if node["uuid"] not in visited_uuids:
                visited_uuids.add(node["uuid"])
                all_nodes.append(node)
        stats["total_nodes"] = len(all_nodes)
        return all_nodes, stats, paths_found

    # ----------------------------------------------------------------
    # Step 3: Rank case_masters by frequency → pick top_k_seeds
    # ----------------------------------------------------------------
    print(f"\n   Step 3: Selecting top {top_k_seeds} source case(s)...")

    top_masters = master_counter.most_common(top_k_seeds)
    source_master_uuids = set()

    for master_uuid, count in top_masters:
        master_info = next(
            (v for v in seed_to_master.values() if v["uuid"] == master_uuid), None
        )
        name = master_info["name"] if master_info else "Unknown"
        source_master_uuids.add(master_uuid)
        print(f"      ✅ SOURCE: {name} ({count} seeds)")

    stats["source_cases"] = len(source_master_uuids)

    # ----------------------------------------------------------------
    # Step 4: For each SOURCE case, selectively expand seed IRAC chains
    # ----------------------------------------------------------------
    print(f"\n   Step 4: Selectively expanding source case IRAC context...")

    source_law_nodes = []  # LawNodes found from source cases
    source_law_uuids: Set[str] = set()
    source_rules_all: Set[str] = set()  # All rule UUIDs from source cases

    for master_uuid in source_master_uuids:
        master_info = next(
            (v for v in seed_to_master.values() if v["uuid"] == master_uuid), None
        )
        master_name = master_info["name"] if master_info else "Unknown"
        print(f"\n   🔵 SOURCE CASE: {master_name}")

        # Get seeds belonging to this case
        case_seeds = [
            s for s in resolved_seeds
            if seed_to_master.get(s["uuid"], {}).get("uuid") == master_uuid
        ]
        print(f"      Seeds in this case: {len(case_seeds)}")

        # Add seeds to results
        for seed in case_seeds:
            if seed["uuid"] not in visited_uuids:
                visited_uuids.add(seed["uuid"])
                all_nodes.append(seed)
                stats["source_irac_nodes"] += 1

        # Collect all rule UUIDs from seeds (direct rules + rules from issues/interps)
        seed_rule_uuids = set()
        seed_issue_uuids = set()

        for seed in case_seeds:
            if seed["type"] == "rule":
                seed_rule_uuids.add(seed["uuid"])
            elif seed["type"] == "issue":
                seed_issue_uuids.add(seed["uuid"])
                # Issue → RAISES_RULE → Rules (cap at 3 per issue)
                rules = _get_connected(tx, seed["uuid"], "RAISES_RULE", "outgoing")
                for r in rules[:3]:
                    seed_rule_uuids.add(r["uuid"])
                    if r["uuid"] not in visited_uuids:
                        visited_uuids.add(r["uuid"])
                        all_nodes.append(r)
                        stats["source_irac_nodes"] += 1
                # Issue → RAISES_FACT → Facts (cap at 3 per issue)
                facts = _get_connected(tx, seed["uuid"], "RAISES_FACT", "outgoing")
                for f in facts[:3]:
                    if f["uuid"] not in visited_uuids:
                        visited_uuids.add(f["uuid"])
                        all_nodes.append(f)
                        stats["source_irac_nodes"] += 1
            elif seed["type"] == "interpretation":
                # Interp → INTERPRETS → Rule
                rules = _get_connected(tx, seed["uuid"], "INTERPRETS", "outgoing")
                for r in rules:
                    seed_rule_uuids.add(r["uuid"])
                    if r["uuid"] not in visited_uuids:
                        visited_uuids.add(r["uuid"])
                        all_nodes.append(r)
                        stats["source_irac_nodes"] += 1
            elif seed["type"] == "fact":
                # Fact ← RAISES_FACT ← Issue (find parent issues, cap at 2)
                issues = _get_connected(tx, seed["uuid"], "RAISES_FACT", "incoming")
                for iss in issues[:2]:
                    seed_issue_uuids.add(iss["uuid"])
                    if iss["uuid"] not in visited_uuids:
                        visited_uuids.add(iss["uuid"])
                        all_nodes.append(iss)
                        stats["source_irac_nodes"] += 1
                    # Also get rules from these issues (cap at 3)
                    rules = _get_connected(tx, iss["uuid"], "RAISES_RULE", "outgoing")
                    for r in rules[:3]:
                        seed_rule_uuids.add(r["uuid"])
                        if r["uuid"] not in visited_uuids:
                            visited_uuids.add(r["uuid"])
                            all_nodes.append(r)
                            stats["source_irac_nodes"] += 1

        # Track ALL rule UUIDs for LawNode discovery (no cap)
        for rule_uuid in seed_rule_uuids:
            source_rules_all.add(rule_uuid)

        # From rules, expand: Interpretations, Applications, Conclusions
        # Cap at 5 rules for IRAC expansion to prevent explosion
        capped_rules = list(seed_rule_uuids)[:5]
        for rule_uuid in capped_rules:
            # Rule ← INTERPRETS ← Interpretation (cap at 2 per rule)
            interps = _get_connected(tx, rule_uuid, "INTERPRETS", "incoming")
            for interp in interps[:2]:
                if interp["uuid"] not in visited_uuids:
                    visited_uuids.add(interp["uuid"])
                    all_nodes.append(interp)
                    stats["source_irac_nodes"] += 1

            # Rule ← APPLIES_RULE ← Application (cap at 2 per rule)
            apps = _get_connected(tx, rule_uuid, "APPLIES_RULE", "incoming")
            for app in apps[:2]:
                if app["uuid"] not in visited_uuids:
                    visited_uuids.add(app["uuid"])
                    all_nodes.append(app)
                    stats["source_irac_nodes"] += 1

                # Application ← BASED_ON ← Conclusion (cap at 2 per app)
                concs = _get_connected(tx, app["uuid"], "BASED_ON", "incoming")
                for conc in concs[:2]:
                    if conc["uuid"] not in visited_uuids:
                        visited_uuids.add(conc["uuid"])
                        all_nodes.append(conc)
                        stats["source_irac_nodes"] += 1

        # Check ALL rules (not just capped) for REFERENCES → LawNode
        # This is critical: the shared LawNode might only be referenced
        # by rules outside the top-5 IRAC expansion set.
        for rule_uuid in source_rules_all:
            laws = _get_referenced_laws(tx, rule_uuid)
            for law in laws:
                if law["uuid"] not in source_law_uuids:
                    source_law_uuids.add(law["uuid"])
                    source_law_nodes.append(law)
                if law["uuid"] not in visited_uuids:
                    visited_uuids.add(law["uuid"])
                    all_nodes.append(law)

        print(f"      📜 Rules: {len(seed_rule_uuids)}")
        print(f"      📖 LawNodes: {len([l for l in source_law_nodes if l['uuid'] in source_law_uuids])}")

    stats["law_nodes_found"] = len(source_law_nodes)
    print(f"\n      Total LawNodes from source cases: {len(source_law_nodes)}")
    for law in source_law_nodes[:5]:
        print(f"      📖 {law['title'][:60]}")

    if not source_law_nodes:
        print("   ⚠️  No LawNodes found from source cases. Trying to find ALL rules for source cases...")
        # Fallback: query ALL rules for the source case_masters directly
        for master_uuid in source_master_uuids:
            all_case_rules = tx.run("""
                MATCH (m:CaseNode {type: 'case_master', uuid: $mu})-[:HAS_NODE]->(r:CaseNode {type: 'rule'})
                RETURN r.uuid as uuid
            """, mu=master_uuid)
            for rec in all_case_rules:
                rule_uuid = rec["uuid"]
                source_rules_all.add(rule_uuid)
                laws = _get_referenced_laws(tx, rule_uuid)
                for law in laws:
                    if law["uuid"] not in source_law_uuids:
                        source_law_uuids.add(law["uuid"])
                        source_law_nodes.append(law)
                    if law["uuid"] not in visited_uuids:
                        visited_uuids.add(law["uuid"])
                        all_nodes.append(law)
        print(f"      After fallback: {len(source_law_nodes)} LawNodes found")

    if not source_law_nodes:
        print("   ⚠️  Still no LawNodes. Building source-only paths as fallback.")
        # Build a fallback path showing just the source case
        for source_mu in source_master_uuids:
            source_info = next(
                (v for v in seed_to_master.values() if v["uuid"] == source_mu), None
            )
            source_name = source_info["name"] if source_info else "Unknown"
            source_count = sum(
                1 for n in all_nodes if n.get("label") == "CaseNode"
            )
            paths_found.append({
                "path_string": f"📋 {source_name} ({source_count} IRAC nodes, no cross-case bridge found)",
                "path_details": [],
                "start_node": source_name,
                "end_node": source_name,
                "length": 0,
                "score": 0,
            })
        stats["total_nodes"] = len(all_nodes)
        stats["total_paths"] = len(paths_found)
        return all_nodes, stats, paths_found

    # ----------------------------------------------------------------
    # Step 5: From LawNodes, find OTHER Rules that REFERENCE them
    # ----------------------------------------------------------------
    print(f"\n   Step 5: Finding other cases citing the same LawNodes...")

    cross_rules = _get_rules_referencing_laws(tx, list(source_law_uuids))

    # Filter out rules already in source cases
    new_cross_rules = [r for r in cross_rules if r["uuid"] not in source_rules_all]
    print(f"      Found {len(cross_rules)} total cross-case Rules, {len(new_cross_rules)} after excluding source rules")

    # ----------------------------------------------------------------
    # Step 6: From cross-case rules, find their case_masters → TARGET cases
    # ----------------------------------------------------------------
    print(f"\n   Step 6: Identifying target cases...")

    target_master_counter = Counter()
    cross_rule_to_master = {}  # rule_uuid → master info

    for rule in new_cross_rules:
        master = _get_case_master_for_node(tx, rule["uuid"])
        if master and master["uuid"] not in source_master_uuids:
            cross_rule_to_master[rule["uuid"]] = master
            target_master_counter[master["uuid"]] += 1

    # Pick top target cases (limit to avoid explosion)
    max_target_cases = max(2, top_k_seeds)
    top_target_masters = target_master_counter.most_common(max_target_cases)
    target_master_uuids = set()

    for master_uuid, count in top_target_masters:
        master_info = next(
            (v for v in cross_rule_to_master.values() if v["uuid"] == master_uuid), None
        )
        name = master_info["name"] if master_info else "Unknown"
        target_master_uuids.add(master_uuid)
        print(f"      🎯 TARGET: {name} ({count} bridging rules)")

    stats["target_cases"] = len(target_master_uuids)

    # ----------------------------------------------------------------
    # Step 7: For each TARGET case, expand only the bridging Rules' IRAC
    # ----------------------------------------------------------------
    print(f"\n   Step 7: Selectively expanding target case IRAC context...")

    for master_uuid in target_master_uuids:
        master_info = next(
            (v for v in cross_rule_to_master.values() if v["uuid"] == master_uuid), None
        )
        master_name = master_info["name"] if master_info else "Unknown"
        print(f"\n   🎯 TARGET CASE: {master_name}")

        # Get bridging rules for this target case (cap at 3)
        target_rules = [
            r for r in new_cross_rules
            if cross_rule_to_master.get(r["uuid"], {}).get("uuid") == master_uuid
        ][:3]
        print(f"      Bridging rules: {len(target_rules)}")

        for rule in target_rules:
            # Add the bridging rule
            if rule["uuid"] not in visited_uuids:
                visited_uuids.add(rule["uuid"])
                all_nodes.append(rule)
                stats["target_irac_nodes"] += 1

            # Rule ← RAISES_RULE ← Issue
            issues = _get_connected(tx, rule["uuid"], "RAISES_RULE", "incoming")
            for issue in issues:
                if issue["uuid"] not in visited_uuids:
                    visited_uuids.add(issue["uuid"])
                    all_nodes.append(issue)
                    stats["target_irac_nodes"] += 1

                # Issue → RAISES_FACT → Facts (limit to avoid explosion)
                facts = _get_connected(tx, issue["uuid"], "RAISES_FACT", "outgoing")
                for f in facts[:5]:  # Cap at 5 facts per issue
                    if f["uuid"] not in visited_uuids:
                        visited_uuids.add(f["uuid"])
                        all_nodes.append(f)
                        stats["target_irac_nodes"] += 1

            # Rule ← INTERPRETS ← Interpretation (cap at 2)
            interps = _get_connected(tx, rule["uuid"], "INTERPRETS", "incoming")
            for interp in interps[:2]:
                if interp["uuid"] not in visited_uuids:
                    visited_uuids.add(interp["uuid"])
                    all_nodes.append(interp)
                    stats["target_irac_nodes"] += 1

            # Rule ← APPLIES_RULE ← Application (cap at 2)
            apps = _get_connected(tx, rule["uuid"], "APPLIES_RULE", "incoming")
            for app in apps[:2]:
                if app["uuid"] not in visited_uuids:
                    visited_uuids.add(app["uuid"])
                    all_nodes.append(app)
                    stats["target_irac_nodes"] += 1

                # Application ← BASED_ON ← Conclusion (cap at 2)
                concs = _get_connected(tx, app["uuid"], "BASED_ON", "incoming")
                for conc in concs[:2]:
                    if conc["uuid"] not in visited_uuids:
                        visited_uuids.add(conc["uuid"])
                        all_nodes.append(conc)
                        stats["target_irac_nodes"] += 1

            # Also get LawNodes from target rules (for completeness)
            laws = _get_referenced_laws(tx, rule["uuid"])
            for law in laws:
                if law["uuid"] not in visited_uuids:
                    visited_uuids.add(law["uuid"])
                    all_nodes.append(law)

    # ----------------------------------------------------------------
    # Step 8: Build path representations (one per source→target bridge)
    # ----------------------------------------------------------------
    print(f"\n   Step 8: Building path representations...")

    # Collect all case names
    all_case_node_uuids = [n["uuid"] for n in all_nodes if n.get("label") == "CaseNode"]
    case_names = _get_case_names(tx, all_case_node_uuids)
    stats["cases_found"] = list(case_names | {
        next((v["name"] for v in seed_to_master.values() if v["uuid"] == mu), "Unknown")
        for mu in source_master_uuids
    })

    # Build a lookup: uuid → node dict for all collected nodes
    uuid_to_node = {n["uuid"]: n for n in all_nodes}

    # Build a lookup: node_uuid → case_master_uuid for ALL collected nodes
    # (not just seeds/cross-rules — we need this for counting)
    node_to_case_master = {}  # node_uuid → master_uuid
    _all_case_uuids = [n["uuid"] for n in all_nodes if n.get("label") == "CaseNode"]
    if _all_case_uuids:
        _master_results = tx.run("""
            MATCH (master:CaseNode {type: 'case_master'})-[:HAS_NODE]->(n:CaseNode)
            WHERE n.uuid IN $uuids
            RETURN n.uuid AS node_uuid, master.uuid AS master_uuid
        """, uuids=_all_case_uuids)
        for rec in _master_results:
            node_to_case_master[rec["node_uuid"]] = rec["master_uuid"]

    # Also get ALL edges between collected nodes in one batch query
    _all_uuids = list(visited_uuids)
    collected_edges = []
    if _all_uuids:
        _edge_results = tx.run("""
            MATCH (a)-[r]->(b)
            WHERE a.uuid IN $uuids AND b.uuid IN $uuids
              AND type(r) IN ['RAISES_FACT','RAISES_RULE','INTERPRETS',
                              'APPLIES_RULE','USES_FACT','BASED_ON','REFERENCES']
            RETURN a.uuid AS src, b.uuid AS tgt, type(r) AS rel
        """, uuids=_all_uuids)
        for rec in _edge_results:
            collected_edges.append({
                "src": rec["src"],
                "tgt": rec["tgt"],
                "rel": rec["rel"],
            })
    print(f"      Collected {len(collected_edges)} edges between {len(_all_uuids)} nodes")

    # Build case → LawNode mapping so we can find shared LawNodes
    # between ANY pair of cases (source-source or source-target).
    # We need to know which LawNodes each case references, even for rules
    # that were tracked in source_rules_all but not added to all_nodes.
    case_law_map = {}  # master_uuid → set of law_uuids

    # For source cases: query Neo4j for ALL rules of each source case
    # and their referenced LawNodes (more reliable than filtering all_nodes)
    for master_uuid in source_master_uuids:
        law_results = tx.run("""
            MATCH (m:CaseNode {type: 'case_master', uuid: $mu})-[:HAS_NODE]->(r:CaseNode {type: 'rule'})-[:REFERENCES]->(law:LawNode)
            RETURN DISTINCT law.uuid AS uuid
        """, mu=master_uuid)
        case_law_map[master_uuid] = {rec["uuid"] for rec in law_results}

    for master_uuid in target_master_uuids:
        target_rules_for_case = [
            r for r in new_cross_rules
            if cross_rule_to_master.get(r["uuid"], {}).get("uuid") == master_uuid
        ]
        if target_rules_for_case:
            laws = _get_laws_from_rules(tx, [r["uuid"] for r in target_rules_for_case])
            case_law_map[master_uuid] = {l["uuid"] for l in laws}
        else:
            case_law_map[master_uuid] = set()

    # ----------------------------------------------------------------
    # Step 8b: Ensure bridging rules from ALL cases are in all_nodes.
    # When two source cases share a LawNode, the rules that REFERENCE
    # that LawNode might not have been added during IRAC expansion
    # (e.g. only 5 rules were expanded per case). We need those rules
    # so the graph shows edges from BOTH cases to the shared LawNode.
    # ----------------------------------------------------------------
    print(f"\n   Step 8b: Adding bridging rules for shared LawNodes...")

    # Find ALL shared LawNode UUIDs across any pair of cases
    all_case_masters = list(source_master_uuids | target_master_uuids)
    all_shared_law_uuids = set()
    for i in range(len(all_case_masters)):
        for j in range(i + 1, len(all_case_masters)):
            shared = case_law_map.get(all_case_masters[i], set()) & case_law_map.get(all_case_masters[j], set())
            all_shared_law_uuids |= shared

    if all_shared_law_uuids:
        print(f"      Found {len(all_shared_law_uuids)} shared LawNode(s) across cases")

        # For each case, find the rules that reference shared LawNodes
        # and add them (+ the REFERENCES edges) to all_nodes
        for master_uuid in all_case_masters:
            bridge_results = tx.run("""
                MATCH (m:CaseNode {type: 'case_master', uuid: $mu})-[:HAS_NODE]->(r:CaseNode {type: 'rule'})-[:REFERENCES]->(law:LawNode)
                WHERE law.uuid IN $shared_laws
                RETURN DISTINCT r.uuid AS uuid, COALESCE(r.node_id, r.name) AS title,
                       r.content AS content, r.type AS type
            """, mu=master_uuid, shared_laws=list(all_shared_law_uuids))

            added_count = 0
            for rec in bridge_results:
                if rec["uuid"] not in visited_uuids:
                    visited_uuids.add(rec["uuid"])
                    node = {
                        "uuid": rec["uuid"],
                        "title": rec["title"] or "",
                        "content": rec["content"] or "",
                        "type": rec["type"] or "",
                        "label": "CaseNode",
                    }
                    all_nodes.append(node)
                    added_count += 1
                    # Also update node_to_case_master for the new node
                    node_to_case_master[rec["uuid"]] = master_uuid

            master_info = next(
                (v for v in seed_to_master.values() if v["uuid"] == master_uuid),
                next((v for v in cross_rule_to_master.values() if v["uuid"] == master_uuid), None)
            )
            m_name = master_info["name"] if master_info else "Unknown"
            if added_count > 0:
                print(f"      Added {added_count} bridging rule(s) for {m_name}")

        # Rebuild uuid_to_node and re-collect edges with the new nodes
        uuid_to_node = {n["uuid"]: n for n in all_nodes}
        _all_uuids = list(visited_uuids)
        collected_edges = []
        if _all_uuids:
            _edge_results = tx.run("""
                MATCH (a)-[r]->(b)
                WHERE a.uuid IN $uuids AND b.uuid IN $uuids
                  AND type(r) IN ['RAISES_FACT','RAISES_RULE','INTERPRETS',
                                  'APPLIES_RULE','USES_FACT','BASED_ON','REFERENCES']
                RETURN a.uuid AS src, b.uuid AS tgt, type(r) AS rel
            """, uuids=_all_uuids)
            for rec in _edge_results:
                collected_edges.append({
                    "src": rec["src"],
                    "tgt": rec["tgt"],
                    "rel": rec["rel"],
                })
        print(f"      Re-collected {len(collected_edges)} edges between {len(_all_uuids)} nodes")
    else:
        print("      No shared LawNodes found between cases")

    # Build all unique case pairs (source→target AND source→source)
    all_case_uuids_for_paths = list(source_master_uuids | target_master_uuids)
    case_pairs_done = set()

    def _build_path_for_pair(case_a_uuid, case_b_uuid):
        """Build a path between two cases if they share LawNodes."""
        pair_key = tuple(sorted([case_a_uuid, case_b_uuid]))
        if pair_key in case_pairs_done:
            return
        case_pairs_done.add(pair_key)

        # Find shared LawNodes
        laws_a = case_law_map.get(case_a_uuid, set())
        laws_b = case_law_map.get(case_b_uuid, set())
        shared_law_uuids = laws_a & laws_b

        if not shared_law_uuids:
            return

        # Get case names
        case_a_info = next(
            (v for v in seed_to_master.values() if v["uuid"] == case_a_uuid),
            next((v for v in cross_rule_to_master.values() if v["uuid"] == case_a_uuid), None)
        )
        case_b_info = next(
            (v for v in seed_to_master.values() if v["uuid"] == case_b_uuid),
            next((v for v in cross_rule_to_master.values() if v["uuid"] == case_b_uuid), None)
        )
        case_a_name = case_a_info["name"] if case_a_info else "Unknown"
        case_b_name = case_b_info["name"] if case_b_info else "Unknown"

        # Count nodes per case
        case_a_count = sum(
            1 for n in all_nodes
            if n.get("label") == "CaseNode"
            and node_to_case_master.get(n["uuid"]) == case_a_uuid
        )
        case_b_count = sum(
            1 for n in all_nodes
            if n.get("label") == "CaseNode"
            and node_to_case_master.get(n["uuid"]) == case_b_uuid
        )

        # Build path string
        path_parts = [
            f"📋 {case_a_name} ({case_a_count} nodes)",
            f"[{len(shared_law_uuids)} shared LawNodes]",
            f"📋 {case_b_name} ({case_b_count} nodes)",
        ]

        # Build path_details from the batch-collected edges
        case_a_node_uuids = {
            n["uuid"] for n in all_nodes
            if node_to_case_master.get(n["uuid"]) == case_a_uuid
        }
        case_b_node_uuids = {
            n["uuid"] for n in all_nodes
            if node_to_case_master.get(n["uuid"]) == case_b_uuid
        }
        path_relevant_uuids = case_a_node_uuids | case_b_node_uuids | shared_law_uuids

        path_details = []
        for edge in collected_edges:
            src_uuid = edge["src"]
            tgt_uuid = edge["tgt"]
            if src_uuid in path_relevant_uuids and tgt_uuid in path_relevant_uuids:
                src_node = uuid_to_node.get(src_uuid)
                tgt_node = uuid_to_node.get(tgt_uuid)
                if not src_node or not tgt_node:
                    continue

                # Determine category for layout grouping
                if src_uuid in case_a_node_uuids or tgt_uuid in case_a_node_uuids:
                    category = "source_case"
                elif src_uuid in case_b_node_uuids or tgt_uuid in case_b_node_uuids:
                    category = "target_case"
                else:
                    category = "shared_law"

                # Bridge edges (rule → LawNode) keep their case's category
                if tgt_uuid in shared_law_uuids:
                    if src_uuid in case_a_node_uuids:
                        category = "source_case"
                    elif src_uuid in case_b_node_uuids:
                        category = "target_case"

                path_details.append({
                    "from_node": src_node.get("title", ""),
                    "from_uuid": src_uuid,
                    "from_type": src_node.get("type", ""),
                    "relationship": edge["rel"],
                    "explanation": "",
                    "category": category,
                    "to_node": tgt_node.get("title", ""),
                    "to_uuid": tgt_uuid,
                    "to_type": tgt_node.get("type", ""),
                })

        paths_found.append({
            "path_string": " → ".join(path_parts),
            "path_details": path_details,
            "start_node": case_a_name,
            "end_node": case_b_name,
            "length": len(path_details),
            "score": len(shared_law_uuids),
        })
        print(f"      Path: {case_a_name} → [{len(shared_law_uuids)} laws] → {case_b_name} ({len(path_details)} edges)")

    # Build paths for all pairs: source↔source and source↔target
    source_list = list(source_master_uuids)
    target_list = list(target_master_uuids)

    # Cross-source pairs (when both cases are source cases)
    for i in range(len(source_list)):
        for j in range(i + 1, len(source_list)):
            _build_path_for_pair(source_list[i], source_list[j])

    # Source→target pairs
    for s_mu in source_list:
        for t_mu in target_list:
            _build_path_for_pair(s_mu, t_mu)

    # If no paths were built (all source-target pairs had no shared LawNodes),
    # build a fallback path per source case so the user sees something.
    if not paths_found:
        print("   ⚠️  No cross-case bridges found. Building source-only fallback paths.")
        for source_mu in source_master_uuids:
            source_info = next(
                (v for v in seed_to_master.values() if v["uuid"] == source_mu), None
            )
            source_name = source_info["name"] if source_info else "Unknown"
            source_count = sum(
                1 for n in all_nodes
                if n.get("label") == "CaseNode"
                and node_to_case_master.get(n["uuid"]) == source_mu
            )
            # Include all edges for this source case in path_details
            source_node_uuids = {
                n["uuid"] for n in all_nodes
                if node_to_case_master.get(n["uuid"]) == source_mu
            }
            # Also include LawNodes connected to source rules
            source_law_uuid_set = {l["uuid"] for l in source_law_nodes}
            relevant_uuids = source_node_uuids | source_law_uuid_set

            fallback_details = []
            for edge in collected_edges:
                if edge["src"] in relevant_uuids and edge["tgt"] in relevant_uuids:
                    src_node = uuid_to_node.get(edge["src"])
                    tgt_node = uuid_to_node.get(edge["tgt"])
                    if src_node and tgt_node:
                        fallback_details.append({
                            "from_node": src_node.get("title", ""),
                            "from_uuid": edge["src"],
                            "from_type": src_node.get("type", ""),
                            "relationship": edge["rel"],
                            "explanation": "",
                            "category": "source_case",
                            "to_node": tgt_node.get("title", ""),
                            "to_uuid": edge["tgt"],
                            "to_type": tgt_node.get("type", ""),
                        })

            target_names = []
            for tmu in target_master_uuids:
                ti = next((v for v in cross_rule_to_master.values() if v["uuid"] == tmu), None)
                if ti:
                    target_names.append(ti["name"])

            path_str = f"📋 {source_name} ({source_count} nodes)"
            if target_names:
                path_str += f" → (no shared LawNodes with {', '.join(target_names)})"
            elif source_law_nodes:
                path_str += f" → [{len(source_law_nodes)} LawNodes, no other case found]"
            else:
                path_str += " → (no LawNode references found)"

            paths_found.append({
                "path_string": path_str,
                "path_details": fallback_details,
                "start_node": source_name,
                "end_node": source_name,
                "length": len(fallback_details),
                "score": 0,
            })
            print(f"      Fallback path: {source_name} ({len(fallback_details)} edges)")

    stats["total_paths"] = len(paths_found)
    stats["total_nodes"] = len(all_nodes)

    print(f"\n   ✅ Total: {stats['total_nodes']} nodes, {stats['total_paths']} path(s)")
    print(f"      Source cases: {stats['source_cases']}, Target cases: {stats['target_cases']}")
    print(f"      Source IRAC nodes: {stats['source_irac_nodes']}, "
          f"Target IRAC nodes: {stats['target_irac_nodes']}, "
          f"LawNodes: {stats['law_nodes_found']}")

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


def _get_case_master_for_node(tx, node_uuid: str) -> Dict:
    """Find the case_master for a given CaseNode via HAS_NODE relationship"""
    result = tx.run(
        """
        MATCH (master:CaseNode {type: 'case_master'})-[:HAS_NODE]->(n:CaseNode {uuid: $uuid})
        RETURN master.uuid as uuid, master.name as name, master.content as content
        """,
        uuid=node_uuid
    ).single()

    if result:
        return {
            "uuid": result["uuid"],
            "name": result["name"] or "",
            "content": result["content"] or "",
        }
    return None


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
    """Get LawNodes referenced by a single Rule CaseNode"""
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


def _get_laws_from_rules(tx, rule_uuids: List[str]) -> List[Dict]:
    """Get LawNodes referenced by a list of Rule CaseNodes"""
    result = tx.run("""
        MATCH (rule:CaseNode)-[:REFERENCES]->(law:LawNode)
        WHERE rule.uuid IN $uuids
        RETURN DISTINCT law.uuid as uuid, law.title as title,
               law.content as content, law.type as type
    """, uuids=rule_uuids)
    return [
        {
            "uuid": r["uuid"],
            "title": r["title"] or "",
            "content": r["content"] or "",
            "type": r["type"] or "",
            "label": "LawNode",
        }
        for r in result
    ]


def _get_rules_referencing_laws(tx, law_uuids: List[str]) -> List[Dict]:
    """Get ALL Rules (from any case) that REFERENCE the given LawNodes"""
    result = tx.run("""
        MATCH (rule:CaseNode {type: 'rule'})-[:REFERENCES]->(law:LawNode)
        WHERE law.uuid IN $uuids
        RETURN DISTINCT rule.uuid as uuid, COALESCE(rule.node_id, rule.name) as title,
               rule.content as content, rule.type as type
    """, uuids=law_uuids)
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


def _get_case_names(tx, case_node_uuids: List[str]) -> Set[str]:
    """Get case names by finding case_master nodes connected to the given CaseNodes"""
    if not case_node_uuids:
        return set()
    result = tx.run("""
        MATCH (master:CaseNode {type: 'case_master'})-[:HAS_NODE]->(n:CaseNode)
        WHERE n.uuid IN $uuids
        RETURN DISTINCT master.name as name
    """, uuids=case_node_uuids)
    return {r["name"] for r in result if r["name"]}
