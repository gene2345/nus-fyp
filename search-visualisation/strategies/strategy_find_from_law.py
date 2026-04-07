"""
Strategy: Find From Law (LawNode → Cases)

Given a user query about a legal provision, this strategy:
1. Vector searches for matching LawNodes (Articles, Sections, etc.)
2. Finds CaseNode Rules that REFERENCE those LawNodes
3. Expands the IRAC context from those Rules (Issues, Facts, Interpretations,
   Applications, Conclusions)
4. Groups results by case_master to show which cases cite the law

Flow:
1. Vector search for relevant LawNodes
2. For each LawNode, find Rules that REFERENCE it
3. For each Rule, find its case_master → group by case
4. Selectively expand IRAC context from the bridging Rules
5. Build paths: LawNode → [Rules] → Case (with IRAC context)
"""

import re
import json
from typing import List, Dict, Tuple, Set
from collections import Counter


def strategy_find_from_law(
    tx,
    seed_nodes: List[Dict],
    user_query: str,
    vector_search_fn,
    top_k_laws: int = 1,
    llm=None
) -> Tuple[List[Dict], Dict, List[Dict]]:
    """
    FIND_FROM_LAW Strategy: LawNode-centric case discovery.

    Searches for LawNodes matching the user query, then finds all cases
    that cite those laws via REFERENCES relationships, and expands their
    IRAC context.

    Args:
        tx: Neo4j transaction
        seed_nodes: Initial nodes from vector search (unused — strategy does its own)
        user_query: User's question
        vector_search_fn: Function to search LanceDB
        top_k_laws: Number of LawNode starting nodes to use as entry points (controlled by top_paths UI slider)
        llm: LangChain LLM instance for reranking (optional but recommended)

    Returns:
        Tuple of (all_nodes, stats, paths_found)
    """
    print(f"   Using Find-From-Law Strategy (top_k_laws={top_k_laws})...")

    all_nodes = []
    visited_uuids: Set[str] = set()
    paths_found = []
    stats = {
        "law_nodes_found": 0,
        "rules_referencing": 0,
        "cases_found": [],
        "case_count": 0,
        "irac_nodes_per_case": {},
        "total_irac_nodes": 0,
        "total_nodes": 0,
        "total_paths": 0,
    }

    # ----------------------------------------------------------------
    # Step 1: Find relevant LawNodes
    #   Priority: Neo4j text search (exact) > Vector search (semantic)
    #   Then LLM reranking to pick the best matches
    # ----------------------------------------------------------------
    print("\n   Step 1: Searching for relevant LawNodes...")

    # Extract law-specific keywords from the user query
    law_keywords = _extract_law_keywords(user_query)
    print(f"      Extracted law keywords: '{law_keywords}' (from: '{user_query}')")

    all_candidates: List[Dict] = []
    seen_law_uuids: Set[str] = set()

    # --- 1a. PRIMARY: Direct Neo4j text search (most reliable for exact refs) ---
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

    # --- 1b. SECONDARY: Vector search (semantic, as supplement) ---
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
        print("   ⚠️  No LawNodes found from any source. Cannot find cases from law.")
        stats["total_nodes"] = 0
        return all_nodes, stats, paths_found

    # --- 1c. LLM RERANKING: Pick the most relevant LawNodes ---
    if llm and len(all_candidates) > top_k_laws:
        print(f"      1c. LLM reranking {len(all_candidates)} candidates → top {top_k_laws}...")
        resolved_laws = _llm_rerank_law_nodes(llm, user_query, all_candidates, top_k_laws)
        print(f"         LLM selected {len(resolved_laws)} LawNodes")
    else:
        # No LLM or few candidates — just take top_k_laws, prioritizing neo4j_text
        # Sort: neo4j_text first, then vector
        all_candidates.sort(key=lambda x: 0 if x.get("_source") == "neo4j_text" else 1)
        resolved_laws = all_candidates[:top_k_laws]
        if not llm:
            print(f"      1c. No LLM available — using top {len(resolved_laws)} candidates (neo4j_text prioritized)")

    # Clean up internal _source field
    for law in resolved_laws:
        law.pop("_source", None)

    stats["law_nodes_found"] = len(resolved_laws)

    print(f"      Using {len(resolved_laws)} LawNodes:")
    for law in resolved_laws:
        print(f"      📖 {law['title'][:80]} ({law['type']})")

    if not resolved_laws:
        print("   ⚠️  No LawNodes found after filtering. Cannot find cases from law.")
        stats["total_nodes"] = 0
        return all_nodes, stats, paths_found

    # Add LawNodes to results
    for law in resolved_laws:
        if law["uuid"] not in visited_uuids:
            visited_uuids.add(law["uuid"])
            all_nodes.append(law)

    # ----------------------------------------------------------------
    # Step 2: Find Rules that REFERENCE these LawNodes
    # ----------------------------------------------------------------
    print(f"\n   Step 2: Finding Rules that REFERENCE these LawNodes...")

    law_uuids = [law["uuid"] for law in resolved_laws]
    referencing_rules = _get_rules_referencing_laws(tx, law_uuids)

    stats["rules_referencing"] = len(referencing_rules)
    print(f"      Found {len(referencing_rules)} Rules referencing these LawNodes")

    if not referencing_rules:
        print("   ⚠️  No Rules reference these LawNodes. Building law-only result.")
        stats["total_nodes"] = len(all_nodes)
        for law in resolved_laws:
            paths_found.append({
                "path_string": f"📖 {law['title'][:60]} (no cases reference this law)",
                "path_details": [],
                "start_node": law["title"],
                "end_node": law["title"],
                "length": 0,
                "score": 0,
            })
        stats["total_paths"] = len(paths_found)
        return all_nodes, stats, paths_found

    # ----------------------------------------------------------------
    # Step 3: Find case_master for each Rule → group by case
    # ----------------------------------------------------------------
    print(f"\n   Step 3: Grouping Rules by case_master...")

    rule_to_master = {}  # rule_uuid → master info
    master_counter = Counter()  # master_uuid → count of rules
    master_to_rules = {}  # master_uuid → list of rule dicts

    for rule in referencing_rules:
        master = _get_case_master_for_node(tx, rule["uuid"])
        if master:
            rule_to_master[rule["uuid"]] = master
            master_counter[master["uuid"]] += 1
            if master["uuid"] not in master_to_rules:
                master_to_rules[master["uuid"]] = []
            master_to_rules[master["uuid"]].append(rule)

    print(f"      Case distribution:")
    for master_uuid, count in master_counter.most_common():
        master_info = next(
            (v for v in rule_to_master.values() if v["uuid"] == master_uuid), None
        )
        name = master_info["name"] if master_info else "Unknown"
        print(f"         📋 {name}: {count} rule(s)")

    if not master_counter:
        print("   ⚠️  No case_masters found for any referencing rules.")
        # Add rules anyway
        for rule in referencing_rules:
            if rule["uuid"] not in visited_uuids:
                visited_uuids.add(rule["uuid"])
                all_nodes.append(rule)
        stats["total_nodes"] = len(all_nodes)
        return all_nodes, stats, paths_found

    # Select all cases (no cap — top_k_laws controls LawNode entry points, not case count)
    top_masters = master_counter.most_common()
    selected_master_uuids = set()

    case_names = []
    for master_uuid, count in top_masters:
        master_info = next(
            (v for v in rule_to_master.values() if v["uuid"] == master_uuid), None
        )
        name = master_info["name"] if master_info else "Unknown"
        selected_master_uuids.add(master_uuid)
        case_names.append(name)
        print(f"      ✅ Selected: {name} ({count} rules)")

    stats["cases_found"] = case_names
    stats["case_count"] = len(selected_master_uuids)

    # ----------------------------------------------------------------
    # Step 4: For each case, expand IRAC context from bridging Rules
    # ----------------------------------------------------------------
    print(f"\n   Step 4: Expanding IRAC context for {len(selected_master_uuids)} case(s)...")

    # Track which rules reference which laws (for path building)
    rule_to_laws = {}  # rule_uuid → set of law_uuids

    for master_uuid in selected_master_uuids:
        master_info = next(
            (v for v in rule_to_master.values() if v["uuid"] == master_uuid), None
        )
        master_name = master_info["name"] if master_info else "Unknown"
        print(f"\n   📋 CASE: {master_name}")

        case_rules = master_to_rules.get(master_uuid, [])[:5]  # Cap at 5 rules per case
        irac_count = 0

        for rule in case_rules:
            # Add the rule
            if rule["uuid"] not in visited_uuids:
                visited_uuids.add(rule["uuid"])
                all_nodes.append(rule)
                irac_count += 1

            # Track which laws this rule references (among our selected laws)
            rule_laws = _get_referenced_laws(tx, rule["uuid"])
            rule_law_uuids = {l["uuid"] for l in rule_laws} & set(law_uuids)
            rule_to_laws[rule["uuid"]] = rule_law_uuids

            # Rule ← RAISES_RULE ← Issue
            issues = _get_connected(tx, rule["uuid"], "RAISES_RULE", "incoming")
            for issue in issues[:3]:
                if issue["uuid"] not in visited_uuids:
                    visited_uuids.add(issue["uuid"])
                    all_nodes.append(issue)
                    irac_count += 1

                # Issue → RAISES_FACT → Facts
                facts = _get_connected(tx, issue["uuid"], "RAISES_FACT", "outgoing")
                for f in facts[:3]:
                    if f["uuid"] not in visited_uuids:
                        visited_uuids.add(f["uuid"])
                        all_nodes.append(f)
                        irac_count += 1

            # Rule ← INTERPRETS ← Interpretation
            interps = _get_connected(tx, rule["uuid"], "INTERPRETS", "incoming")
            for interp in interps[:2]:
                if interp["uuid"] not in visited_uuids:
                    visited_uuids.add(interp["uuid"])
                    all_nodes.append(interp)
                    irac_count += 1

            # Rule ← APPLIES_RULE ← Application
            apps = _get_connected(tx, rule["uuid"], "APPLIES_RULE", "incoming")
            for app in apps[:2]:
                if app["uuid"] not in visited_uuids:
                    visited_uuids.add(app["uuid"])
                    all_nodes.append(app)
                    irac_count += 1

                # Application ← BASED_ON ← Conclusion
                concs = _get_connected(tx, app["uuid"], "BASED_ON", "incoming")
                for conc in concs[:2]:
                    if conc["uuid"] not in visited_uuids:
                        visited_uuids.add(conc["uuid"])
                        all_nodes.append(conc)
                        irac_count += 1

            # Also get facts used by applications
            for app in apps[:2]:
                facts = _get_connected(tx, app["uuid"], "USES_FACT", "outgoing")
                for f in facts[:2]:
                    if f["uuid"] not in visited_uuids:
                        visited_uuids.add(f["uuid"])
                        all_nodes.append(f)
                        irac_count += 1

        stats["irac_nodes_per_case"][master_name] = irac_count
        stats["total_irac_nodes"] += irac_count
        print(f"      IRAC nodes expanded: {irac_count}")

    # ----------------------------------------------------------------
    # Step 5: Collect edges and build path representations
    # ----------------------------------------------------------------
    print(f"\n   Step 5: Building path representations...")

    # Collect all edges between collected nodes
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

    # Build a lookup: uuid → node dict
    uuid_to_node = {n["uuid"]: n for n in all_nodes}

    # Build a lookup: node_uuid → case_master_uuid
    node_to_case_master = {}
    _case_uuids = [n["uuid"] for n in all_nodes if n.get("label") == "CaseNode"]
    if _case_uuids:
        _master_results = tx.run("""
            MATCH (master:CaseNode {type: 'case_master'})-[:HAS_NODE]->(n:CaseNode)
            WHERE n.uuid IN $uuids
            RETURN n.uuid AS node_uuid, master.uuid AS master_uuid
        """, uuids=_case_uuids)
        for rec in _master_results:
            node_to_case_master[rec["node_uuid"]] = rec["master_uuid"]

    # Build one path per LawNode → Case pair
    for law in resolved_laws:
        for master_uuid in selected_master_uuids:
            master_info = next(
                (v for v in rule_to_master.values() if v["uuid"] == master_uuid), None
            )
            master_name = master_info["name"] if master_info else "Unknown"

            # Find rules in this case that reference this law
            case_rules_for_law = [
                r for r in master_to_rules.get(master_uuid, [])
                if law["uuid"] in rule_to_laws.get(r["uuid"], set())
            ]

            if not case_rules_for_law:
                continue

            # Count IRAC nodes for this case
            case_node_uuids = {
                n["uuid"] for n in all_nodes
                if n.get("label") == "CaseNode"
                and node_to_case_master.get(n["uuid"]) == master_uuid
            }

            # Build path string
            law_title = law["title"][:60] if len(law["title"]) > 60 else law["title"]
            path_parts = [
                f"📖 {law_title}",
                f"[{len(case_rules_for_law)} rule(s)]",
                f"📋 {master_name} ({len(case_node_uuids)} IRAC nodes)",
            ]

            # Build path_details from collected edges
            path_relevant_uuids = case_node_uuids | {law["uuid"]}
            path_details = []
            for edge in collected_edges:
                src_uuid = edge["src"]
                tgt_uuid = edge["tgt"]
                if src_uuid in path_relevant_uuids and tgt_uuid in path_relevant_uuids:
                    src_node = uuid_to_node.get(src_uuid)
                    tgt_node = uuid_to_node.get(tgt_uuid)
                    if not src_node or not tgt_node:
                        continue

                    # Determine category
                    if tgt_uuid == law["uuid"] or src_uuid == law["uuid"]:
                        category = "law_bridge"
                    else:
                        category = "case_irac"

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
                "start_node": law["title"],
                "end_node": master_name,
                "length": len(path_details),
                "score": len(case_rules_for_law),
            })
            print(f"      Path: {law_title} → [{len(case_rules_for_law)} rules] → {master_name} ({len(path_details)} edges)")

    stats["total_paths"] = len(paths_found)
    stats["total_nodes"] = len(all_nodes)

    print(f"\n   ✅ Total: {stats['total_nodes']} nodes, {stats['total_paths']} path(s)")
    print(f"      LawNodes: {stats['law_nodes_found']}, Cases: {stats['case_count']}")
    print(f"      Total IRAC nodes: {stats['total_irac_nodes']}")

    return all_nodes, stats, paths_found


# ============================================================================
# Helper Functions
# ============================================================================


def _llm_rerank_law_nodes(llm, user_query: str, candidates: List[Dict], top_k: int) -> List[Dict]:
    """
    Use LLM to rerank/filter LawNode candidates and pick the most relevant ones.

    The LLM sees the user query and a numbered list of candidate LawNodes
    (title + snippet of content), and returns the indices of the best matches.

    Args:
        llm: LangChain LLM instance
        user_query: Original user query
        candidates: List of candidate LawNode dicts
        top_k: Max number to select

    Returns:
        Filtered list of LawNode dicts (up to top_k)
    """
    # Build candidate list for the LLM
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

        # Parse the JSON array from the response
        # Handle cases where LLM wraps in markdown code blocks
        if "```" in response_text:
            # Extract content between code blocks
            match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', response_text, re.DOTALL)
            if match:
                response_text = match.group(1).strip()

        selected_indices = json.loads(response_text)

        if not isinstance(selected_indices, list):
            print(f"      ⚠️  LLM returned non-list: {response_text}")
            return candidates[:top_k]

        # Filter to valid indices and deduplicate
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
        # Fallback: prioritize neo4j_text results
        candidates.sort(key=lambda x: 0 if x.get("_source") == "neo4j_text" else 1)
        return candidates[:top_k]


def _extract_law_keywords(user_query: str) -> str:
    """
    Extract law-specific references from a user query.

    Examples:
        "find me cases that cite Article 9" → "Article 9"
        "cases about GDPR Article 13(1)(f)" → "GDPR Article 13(1)(f)"
        "what does Article 46 say" → "Article 46"
        "Regulation 2017/1001 Article 9" → "Regulation 2017/1001 Article 9"
    """
    # Pattern: match common legal references
    # Matches: Article X, Art. X, Section X, Regulation X, Directive X, etc.
    # Including optional sub-references like (1)(a), (2)(b), etc.
    patterns = [
        # "Article 9(2)(a) of Regulation (EU) 2017/1001" or "Article 9 GDPR"
        r'(?:Article|Art\.?)\s*\d+(?:\(\d+\))*(?:\([a-z]\))*(?:\s+(?:of\s+)?(?:the\s+)?(?:GDPR|Regulation|Directive|CTMR|Convention|Act)[^,;.]*)?',
        # "Regulation 2017/1001" or "Directive 96/9"
        r'(?:Regulation|Directive)\s*(?:\(EU\)\s*)?\d+[/\d]*',
        # "Section 10" or "s. 10"
        r'(?:Section|s\.)\s*\d+(?:\(\d+\))*',
        # "GDPR" standalone
        r'\bGDPR\b',
    ]

    matches = []
    for pattern in patterns:
        found = re.findall(pattern, user_query, re.IGNORECASE)
        matches.extend(found)

    if matches:
        # Deduplicate while preserving order; also check for substring containment
        # e.g., if we already have "Article 46 GDPR", skip standalone "GDPR"
        seen = set()
        unique = []
        for m in matches:
            m_stripped = m.strip()
            m_lower = m_stripped.lower()
            if m_lower not in seen:
                # Skip if this match is a substring of an already-added match
                is_substring = any(m_lower in existing.lower() for existing in unique)
                if not is_substring:
                    seen.add(m_lower)
                    unique.append(m_stripped)
        return " ".join(unique)

    return ""


def _search_law_nodes_by_text(tx, query: str) -> List[Dict]:
    """
    Search LawNodes in Neo4j using text matching.
    This is the PRIMARY search method for exact article/section references.

    Strategy:
    1. First search TITLES only (most precise — "Article 9 - ...")
    2. Then search CONTENT as supplement (broader but noisier)
    3. Use word-boundary-aware matching to avoid "Article 9" matching "Article 90"
    """
    results = []
    seen_uuids = set()

    # Extract article/section numbers for targeted search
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
        # Extract meaningful keywords (remove stop words)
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
            for kw in keywords[:4]:  # Use top 4 keywords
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
    # Use "Article X -" or "Article X(" to avoid matching Article 90 when searching Article 9
    for term in search_terms:
        try:
            # First try exact title patterns: "Article 9 -", "Article 9(", "Article 9 "
            # These are more precise than just CONTAINS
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

    # --- Pass 2: Broader title CONTAINS search (if pass 1 found nothing) ---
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

    # --- Pass 3: Content search as last resort (if still nothing) ---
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
    """Resolve a vector search result to a Neo4j LawNode"""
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
