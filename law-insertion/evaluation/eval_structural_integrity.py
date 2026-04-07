"""
Structural Integrity Evaluation for Law Insertion

Runs deterministic checks on Neo4j and LanceDB to verify the law graph
was inserted correctly. No LLM needed — purely structural validation.

Checks performed:
1. Node count consistency (Neo4j vs LanceDB)
2. Hierarchy validity (all edges respect HIERARCHY_DICT)
3. Single root check (exactly 1 root with in-degree 0)
4. Graph connectedness (no orphan subgraphs)
5. No duplicate UUIDs
6. Type distribution sanity check
"""

import os
import sys
import json
import lancedb
import pandas as pd
from datetime import datetime
from collections import Counter
from neo4j import GraphDatabase

# Add law-insertion root to path for config/models imports
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from config import (
    LANCEDB_PATH, LANCEDB_TABLE,
    NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD
)
from core.models import HIERARCHY_DICT


# ============================================================================
# Check 1: Node Count Consistency
# ============================================================================

def check_node_count_consistency(driver, db, table_name):
    """
    Verify that Neo4j and LanceDB have the same number of nodes.
    Every node inserted into Neo4j should also exist in LanceDB and vice versa.
    """
    print("\n" + "=" * 60)
    print("CHECK 1: Node Count Consistency (Neo4j vs LanceDB)")
    print("=" * 60)

    # Count Neo4j nodes
    with driver.session() as session:
        result = session.run("MATCH (n:LawNode) RETURN count(n) AS cnt").single()
        neo4j_count = result["cnt"]

    # Count LanceDB nodes
    try:
        table = db.open_table(table_name)
        lance_df = table.to_pandas()
        lance_count = len(lance_df)
    except Exception as e:
        print(f"  ✗ FAIL: Could not open LanceDB table '{table_name}': {e}")
        return False, {"neo4j_count": neo4j_count, "lancedb_count": None}

    match = neo4j_count == lance_count
    status = "✓ PASS" if match else "✗ FAIL"

    print(f"  Neo4j nodes:  {neo4j_count}")
    print(f"  LanceDB rows: {lance_count}")
    print(f"  {status}")

    if not match:
        # Find which UUIDs are missing
        with driver.session() as session:
            neo4j_uuids = set()
            results = session.run("MATCH (n:LawNode) RETURN n.uuid AS uuid")
            for r in results:
                neo4j_uuids.add(r["uuid"])

        lance_uuids = set(lance_df["uuid"].tolist())

        only_neo4j = neo4j_uuids - lance_uuids
        only_lance = lance_uuids - neo4j_uuids

        if only_neo4j:
            print(f"  ⚠ {len(only_neo4j)} nodes in Neo4j but NOT in LanceDB")
        if only_lance:
            print(f"  ⚠ {len(only_lance)} nodes in LanceDB but NOT in Neo4j")

    return match, {"neo4j_count": neo4j_count, "lancedb_count": lance_count}


# ============================================================================
# Check 2: Hierarchy Validity
# ============================================================================

def check_hierarchy_validity(driver):
    """
    Verify every HAS_CHILD edge respects the HIERARCHY_DICT.
    For example, an Article should only be a child of Section or Chapter.
    """
    print("\n" + "=" * 60)
    print("CHECK 2: Hierarchy Validity")
    print("=" * 60)

    violations = []

    with driver.session() as session:
        results = session.run("""
            MATCH (parent:LawNode)-[:HAS_CHILD]->(child:LawNode)
            RETURN parent.uuid AS p_uuid, parent.title AS p_title, parent.type AS p_type,
                   child.uuid AS c_uuid, child.title AS c_title, child.type AS c_type
        """)

        total_edges = 0
        for record in results:
            total_edges += 1
            child_type = record["c_type"]
            parent_type = record["p_type"]

            allowed_parents = HIERARCHY_DICT.get(child_type, [])

            # If the child type has no entry in HIERARCHY_DICT, flag it
            if child_type not in HIERARCHY_DICT:
                violations.append({
                    "parent_title": record["p_title"],
                    "parent_type": parent_type,
                    "child_title": record["c_title"],
                    "child_type": child_type,
                    "reason": f"Unknown child type '{child_type}'"
                })
            elif allowed_parents and parent_type not in allowed_parents:
                violations.append({
                    "parent_title": record["p_title"],
                    "parent_type": parent_type,
                    "child_title": record["c_title"],
                    "child_type": child_type,
                    "reason": f"'{child_type}' expects parent in {allowed_parents}, got '{parent_type}'"
                })

    valid_edges = total_edges - len(violations)
    pct = (valid_edges / total_edges * 100) if total_edges > 0 else 0

    print(f"  Total edges:     {total_edges}")
    print(f"  Valid edges:     {valid_edges}")
    print(f"  Violations:      {len(violations)}")
    print(f"  Validity rate:   {pct:.1f}%")

    if violations:
        print(f"\n  ✗ FAIL — {len(violations)} hierarchy violations found:")
        for v in violations[:10]:  # Show first 10
            print(f"    • {v['parent_title'][:40]} ({v['parent_type']}) → "
                  f"{v['child_title'][:40]} ({v['child_type']})")
            print(f"      Reason: {v['reason']}")
        if len(violations) > 10:
            print(f"    ... and {len(violations) - 10} more")
    else:
        print(f"\n  ✓ PASS — All edges respect the hierarchy")

    return len(violations) == 0, {
        "total_edges": total_edges,
        "valid_edges": valid_edges,
        "violations": violations,
        "validity_rate": pct
    }


# ============================================================================
# Check 3: Single Root Check
# ============================================================================

def check_single_root(driver):
    """
    Verify there is exactly 1 root node (in-degree 0).
    The insertion pipeline creates a single fake root "ACT" node.
    """
    print("\n" + "=" * 60)
    print("CHECK 3: Single Root Node")
    print("=" * 60)

    with driver.session() as session:
        results = session.run("""
            MATCH (n:LawNode)
            WHERE NOT ()-[:HAS_CHILD]->(n)
            RETURN n.uuid AS uuid, n.title AS title, n.type AS type
        """)
        roots = [dict(r) for r in results]

    print(f"  Root nodes found: {len(roots)}")
    for r in roots:
        print(f"    • {r['title']} (type: {r['type']})")

    is_single = len(roots) == 1
    status = "✓ PASS" if is_single else "✗ FAIL"
    print(f"\n  {status}")

    if len(roots) > 1:
        print(f"  ⚠ Expected 1 root, found {len(roots)}. "
              f"Some nodes may be orphaned or the fake root was not created.")

    return is_single, {"root_count": len(roots), "roots": roots}


# ============================================================================
# Check 4: Graph Connectedness
# ============================================================================

def check_connectedness(driver):
    """
    Verify all nodes are reachable from the root (no orphan subgraphs).
    Uses BFS from root nodes to check reachability.
    """
    print("\n" + "=" * 60)
    print("CHECK 4: Graph Connectedness")
    print("=" * 60)

    with driver.session() as session:
        # Get all nodes
        all_nodes = set()
        results = session.run("MATCH (n:LawNode) RETURN n.uuid AS uuid")
        for r in results:
            all_nodes.add(r["uuid"])

        # Get all edges (parent -> child)
        adjacency = {}
        results = session.run("""
            MATCH (p:LawNode)-[:HAS_CHILD]->(c:LawNode)
            RETURN p.uuid AS parent, c.uuid AS child
        """)
        for r in results:
            adjacency.setdefault(r["parent"], []).append(r["child"])
            # Also track reverse for undirected reachability
            adjacency.setdefault(r["child"], []).append(r["parent"])

        # Find roots
        roots_result = session.run("""
            MATCH (n:LawNode)
            WHERE NOT ()-[:HAS_CHILD]->(n)
            RETURN n.uuid AS uuid
        """)
        roots = [r["uuid"] for r in roots_result]

    # BFS from all roots
    visited = set()
    queue = list(roots)
    visited.update(roots)

    while queue:
        current = queue.pop(0)
        for neighbor in adjacency.get(current, []):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)

    orphans = all_nodes - visited
    is_connected = len(orphans) == 0

    print(f"  Total nodes:     {len(all_nodes)}")
    print(f"  Reachable:       {len(visited)}")
    print(f"  Orphan nodes:    {len(orphans)}")

    status = "✓ PASS" if is_connected else "✗ FAIL"
    print(f"\n  {status}")

    if orphans:
        # Fetch titles for orphan nodes
        with driver.session() as session:
            for orphan_uuid in list(orphans)[:5]:
                result = session.run(
                    "MATCH (n:LawNode {uuid: $uuid}) RETURN n.title AS title, n.type AS type",
                    uuid=orphan_uuid
                ).single()
                if result:
                    print(f"    • Orphan: {result['title'][:50]} ({result['type']})")
            if len(orphans) > 5:
                print(f"    ... and {len(orphans) - 5} more orphans")

    return is_connected, {
        "total_nodes": len(all_nodes),
        "reachable": len(visited),
        "orphan_count": len(orphans)
    }


# ============================================================================
# Check 5: No Duplicate UUIDs
# ============================================================================

def check_no_duplicate_uuids(driver, db, table_name):
    """
    Verify all UUIDs are unique within each database.
    """
    print("\n" + "=" * 60)
    print("CHECK 5: No Duplicate UUIDs")
    print("=" * 60)

    # Check Neo4j
    with driver.session() as session:
        results = session.run("MATCH (n:LawNode) RETURN n.uuid AS uuid")
        neo4j_uuids = [r["uuid"] for r in results]

    neo4j_dupes = [uuid for uuid, count in Counter(neo4j_uuids).items() if count > 1]

    # Check LanceDB
    try:
        table = db.open_table(table_name)
        lance_df = table.to_pandas()
        lance_uuids = lance_df["uuid"].tolist()
        lance_dupes = [uuid for uuid, count in Counter(lance_uuids).items() if count > 1]
    except Exception:
        lance_uuids = []
        lance_dupes = []

    no_dupes = len(neo4j_dupes) == 0 and len(lance_dupes) == 0

    print(f"  Neo4j unique UUIDs:  {len(set(neo4j_uuids))} / {len(neo4j_uuids)}")
    print(f"  Neo4j duplicates:    {len(neo4j_dupes)}")
    print(f"  LanceDB unique UUIDs: {len(set(lance_uuids))} / {len(lance_uuids)}")
    print(f"  LanceDB duplicates:  {len(lance_dupes)}")

    status = "✓ PASS" if no_dupes else "✗ FAIL"
    print(f"\n  {status}")

    return no_dupes, {
        "neo4j_total": len(neo4j_uuids),
        "neo4j_unique": len(set(neo4j_uuids)),
        "neo4j_duplicates": neo4j_dupes,
        "lancedb_total": len(lance_uuids),
        "lancedb_unique": len(set(lance_uuids)),
        "lancedb_duplicates": lance_dupes
    }


# ============================================================================
# Check 6: Type Distribution
# ============================================================================

def check_type_distribution(driver):
    """
    Report the distribution of node types and flag anomalies.
    """
    print("\n" + "=" * 60)
    print("CHECK 6: Type Distribution")
    print("=" * 60)

    with driver.session() as session:
        results = session.run("""
            MATCH (n:LawNode)
            RETURN n.type AS type, count(n) AS cnt
            ORDER BY cnt DESC
        """)
        type_counts = {r["type"]: r["cnt"] for r in results}

    total = sum(type_counts.values())
    known_types = set(HIERARCHY_DICT.keys())
    unknown_types = set(type_counts.keys()) - known_types

    print(f"  Total nodes: {total}")
    print(f"\n  Type breakdown:")
    for t, c in sorted(type_counts.items(), key=lambda x: -x[1]):
        marker = " ⚠ UNKNOWN TYPE" if t in unknown_types else ""
        print(f"    {t:20s}: {c:4d}  ({c/total*100:5.1f}%){marker}")

    no_unknowns = len(unknown_types) == 0
    status = "✓ PASS" if no_unknowns else "⚠ WARNING"
    print(f"\n  {status} — {'All types are valid' if no_unknowns else f'{len(unknown_types)} unknown types found'}")

    return no_unknowns, {"type_counts": type_counts, "unknown_types": list(unknown_types)}


# ============================================================================
# Main
# ============================================================================

def run_all_checks():
    """Run all structural integrity checks and produce a summary report."""
    print("\n" + "#" * 60)
    print("#  LAW INSERTION — STRUCTURAL INTEGRITY EVALUATION")
    print("#" * 60)
    print(f"  Timestamp: {datetime.now().isoformat()}")
    print(f"  Neo4j:     {NEO4J_URI}")
    print(f"  LanceDB:   {LANCEDB_PATH}/{LANCEDB_TABLE}")

    # Connect
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    db = lancedb.connect(LANCEDB_PATH)

    results = {}

    try:
        # Run all checks
        results["node_count_consistency"] = check_node_count_consistency(driver, db, LANCEDB_TABLE)
        results["hierarchy_validity"] = check_hierarchy_validity(driver)
        results["single_root"] = check_single_root(driver)
        results["connectedness"] = check_connectedness(driver)
        results["no_duplicate_uuids"] = check_no_duplicate_uuids(driver, db, LANCEDB_TABLE)
        results["type_distribution"] = check_type_distribution(driver)

    finally:
        driver.close()

    # Summary
    print("\n" + "#" * 60)
    print("#  SUMMARY")
    print("#" * 60)

    all_passed = True
    for name, (passed, details) in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"  {status}  {name}")
        if not passed:
            all_passed = False

    overall = "✓ ALL CHECKS PASSED" if all_passed else "✗ SOME CHECKS FAILED"
    print(f"\n  Overall: {overall}")
    print("#" * 60)

    # Save results to JSON
    output_path = os.path.join(os.path.dirname(__file__), "eval_structural_results.json")
    serializable = {}
    for name, (passed, details) in results.items():
        serializable[name] = {"passed": passed, "details": details}

    with open(output_path, "w") as f:
        json.dump(serializable, f, indent=2, default=str)
    print(f"\n  Results saved to: {output_path}")

    return all_passed


if __name__ == "__main__":
    run_all_checks()
