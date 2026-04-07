"""
Gold-Standard Parent-Child Evaluation for Law Insertion

This module evaluates whether the law insertion pipeline correctly assigns
parent-child relationships by comparing against a manually curated
gold-standard test set based on the known structure of the GDPR.

The gold standard contains 50 test cases covering:
- Chapter → Act relationships
- Section → Chapter relationships
- Article → Chapter/Section relationships
- Paragraph/Explanation → Article relationships
- Edge cases (deeply nested nodes, ambiguous placements)

Usage:
    python eval_parent_child.py              # Run evaluation against Neo4j
    python eval_parent_child.py --export     # Export gold standard to JSON
"""

import os
import sys
import re
import json
from datetime import datetime
from typing import Optional
from neo4j import GraphDatabase

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD


# ============================================================================
# Gold-Standard Test Set
# ============================================================================
# Each entry defines:
#   child_title_pattern:  regex to match the child node's title
#   child_type:           expected type of the child node
#   parent_title_pattern: regex to match the expected parent node's title
#   parent_type:          expected type of the parent node
#   description:          human-readable description of what this tests
#
# These are based on the official GDPR structure:
# https://gdpr-info.eu/
# ============================================================================

GOLD_STANDARD = [
    # =========================================================================
    # GROUP 1: Chapter → Act (top-level chapters should be children of the Act)
    # =========================================================================
    {
        "id": "GS-01",
        "child_title_pattern": r"(?i)chapter\s+I\b.*general\s+provisions",
        "child_type": "Chapter",
        "parent_title_pattern": r"(?i)gdpr\s+act",
        "parent_type": "Act",
        "description": "Chapter I (General provisions) should be child of GDPR Act"
    },
    {
        "id": "GS-02",
        "child_title_pattern": r"(?i)chapter\s+II\b.*principles",
        "child_type": "Chapter",
        "parent_title_pattern": r"(?i)gdpr\s+act",
        "parent_type": "Act",
        "description": "Chapter II (Principles) should be child of GDPR Act"
    },
    {
        "id": "GS-03",
        "child_title_pattern": r"(?i)chapter\s+III\b.*rights",
        "child_type": "Chapter",
        "parent_title_pattern": r"(?i)gdpr\s+act",
        "parent_type": "Act",
        "description": "Chapter III (Rights of the data subject) should be child of GDPR Act"
    },
    {
        "id": "GS-04",
        "child_title_pattern": r"(?i)chapter\s+IV\b.*controller",
        "child_type": "Chapter",
        "parent_title_pattern": r"(?i)gdpr\s+act",
        "parent_type": "Act",
        "description": "Chapter IV (Controller and processor) should be child of GDPR Act"
    },
    {
        "id": "GS-05",
        "child_title_pattern": r"(?i)chapter\s+V\b.*transfer",
        "child_type": "Chapter",
        "parent_title_pattern": r"(?i)gdpr\s+act",
        "parent_type": "Act",
        "description": "Chapter V (Transfers) should be child of GDPR Act"
    },
    {
        "id": "GS-06",
        "child_title_pattern": r"(?i)chapter\s+VIII\b.*remed",
        "child_type": "Chapter",
        "parent_title_pattern": r"(?i)gdpr\s+act",
        "parent_type": "Act",
        "description": "Chapter VIII (Remedies) should be child of GDPR Act"
    },
    {
        "id": "GS-07",
        "child_title_pattern": r"(?i)chapter\s+XI\b.*final",
        "child_type": "Chapter",
        "parent_title_pattern": r"(?i)gdpr\s+act",
        "parent_type": "Act",
        "description": "Chapter XI (Final provisions) should be child of GDPR Act"
    },

    # =========================================================================
    # GROUP 2: Article → Chapter (articles directly under chapters)
    # =========================================================================
    {
        "id": "GS-08",
        "child_title_pattern": r"(?i)article\s+1\b",
        "child_type": "Article",
        "parent_title_pattern": r"(?i)chapter\s+I\b",
        "parent_type": "Chapter",
        "description": "Article 1 (Subject-matter and objectives) should be under Chapter I",
        "ancestor": True  # May be indirect (Chapter -> Section -> Article)
    },
    {
        "id": "GS-09",
        "child_title_pattern": r"(?i)article\s+5\b",
        "child_type": "Article",
        "parent_title_pattern": r"(?i)chapter\s+II\b",
        "parent_type": "Chapter",
        "description": "Article 5 (Principles) should be under Chapter II",
        "ancestor": True
    },
    {
        "id": "GS-10",
        "child_title_pattern": r"(?i)article\s+6\b",
        "child_type": "Article",
        "parent_title_pattern": r"(?i)chapter\s+II\b",
        "parent_type": "Chapter",
        "description": "Article 6 (Lawfulness of processing) should be under Chapter II",
        "ancestor": True
    },
    {
        "id": "GS-11",
        "child_title_pattern": r"(?i)article\s+12\b",
        "child_type": "Article",
        "parent_title_pattern": r"(?i)chapter\s+III\b",
        "parent_type": "Chapter",
        "description": "Article 12 (Transparent information) should be under Chapter III",
        "ancestor": True
    },
    {
        "id": "GS-12",
        "child_title_pattern": r"(?i)article\s+17\b",
        "child_type": "Article",
        "parent_title_pattern": r"(?i)chapter\s+III\b",
        "parent_type": "Chapter",
        "description": "Article 17 (Right to erasure) should be under Chapter III",
        "ancestor": True
    },
    {
        "id": "GS-13",
        "child_title_pattern": r"(?i)article\s+25\b",
        "child_type": "Article",
        "parent_title_pattern": r"(?i)chapter\s+IV\b",
        "parent_type": "Chapter",
        "description": "Article 25 (Data protection by design) should be under Chapter IV",
        "ancestor": True
    },
    {
        "id": "GS-14",
        "child_title_pattern": r"(?i)article\s+33\b",
        "child_type": "Article",
        "parent_title_pattern": r"(?i)chapter\s+IV\b",
        "parent_type": "Chapter",
        "description": "Article 33 (Notification of breach) should be under Chapter IV",
        "ancestor": True
    },
    {
        "id": "GS-15",
        "child_title_pattern": r"(?i)article\s+44\b",
        "child_type": "Article",
        "parent_title_pattern": r"(?i)chapter\s+V\b",
        "parent_type": "Chapter",
        "description": "Article 44 (General principle for transfers) should be under Chapter V",
        "ancestor": True
    },
    {
        "id": "GS-16",
        "child_title_pattern": r"(?i)article\s+51\b",
        "child_type": "Article",
        "parent_title_pattern": r"(?i)chapter\s+VI\b",
        "parent_type": "Chapter",
        "description": "Article 51 (Supervisory authority) should be under Chapter VI",
        "ancestor": True
    },
    {
        "id": "GS-17",
        "child_title_pattern": r"(?i)article\s+60\b",
        "child_type": "Article",
        "parent_title_pattern": r"(?i)chapter\s+VII\b",
        "parent_type": "Chapter",
        "description": "Article 60 (Cooperation) should be under Chapter VII",
        "ancestor": True
    },
    {
        "id": "GS-18",
        "child_title_pattern": r"(?i)article\s+77\b",
        "child_type": "Article",
        "parent_title_pattern": r"(?i)chapter\s+VIII\b",
        "parent_type": "Chapter",
        "description": "Article 77 (Right to lodge a complaint) should be under Chapter VIII",
        "ancestor": True
    },
    {
        "id": "GS-19",
        "child_title_pattern": r"(?i)article\s+85\b",
        "child_type": "Article",
        "parent_title_pattern": r"(?i)chapter\s+IX\b",
        "parent_type": "Chapter",
        "description": "Article 85 (Processing and freedom of expression) should be under Chapter IX",
        "ancestor": True
    },
    {
        "id": "GS-20",
        "child_title_pattern": r"(?i)article\s+99\b",
        "child_type": "Article",
        "parent_title_pattern": r"(?i)chapter\s+XI\b",
        "parent_type": "Chapter",
        "description": "Article 99 (Entry into force) should be under Chapter XI",
        "ancestor": True
    },

    # =========================================================================
    # GROUP 3: Section → Chapter (sections within chapters)
    # =========================================================================
    {
        "id": "GS-21",
        "child_title_pattern": r"(?i)section\s+1.*transparency",
        "child_type": "Section",
        "parent_title_pattern": r"(?i)chapter\s+III\b",
        "parent_type": "Chapter",
        "description": "Section 1 (Transparency) should be under Chapter III"
    },
    {
        "id": "GS-22",
        "child_title_pattern": r"(?i)section\s+2.*information.*access",
        "child_type": "Section",
        "parent_title_pattern": r"(?i)chapter\s+III\b",
        "parent_type": "Chapter",
        "description": "Section 2 (Information and access) should be under Chapter III"
    },
    {
        "id": "GS-23",
        "child_title_pattern": r"(?i)section\s+3.*rectification.*erasure",
        "child_type": "Section",
        "parent_title_pattern": r"(?i)chapter\s+III\b",
        "parent_type": "Chapter",
        "description": "Section 3 (Rectification and erasure) should be under Chapter III"
    },
    {
        "id": "GS-24",
        "child_title_pattern": r"(?i)section\s+4.*right\s+to\s+object",
        "child_type": "Section",
        "parent_title_pattern": r"(?i)chapter\s+III\b",
        "parent_type": "Chapter",
        "description": "Section 4 (Right to object) should be under Chapter III"
    },
    {
        "id": "GS-25",
        "child_title_pattern": r"(?i)section\s+1.*general\s+obligations",
        "child_type": "Section",
        "parent_title_pattern": r"(?i)chapter\s+IV\b",
        "parent_type": "Chapter",
        "description": "Section 1 (General obligations) should be under Chapter IV"
    },
    {
        "id": "GS-26",
        "child_title_pattern": r"(?i)section\s+2.*security",
        "child_type": "Section",
        "parent_title_pattern": r"(?i)chapter\s+IV\b",
        "parent_type": "Chapter",
        "description": "Section 2 (Security of personal data) should be under Chapter IV"
    },
    {
        "id": "GS-27",
        "child_title_pattern": r"(?i)section\s+4.*data\s+protection\s+officer",
        "child_type": "Section",
        "parent_title_pattern": r"(?i)chapter\s+IV\b",
        "parent_type": "Chapter",
        "description": "Section 4 (Data protection officer) should be under Chapter IV"
    },
    {
        "id": "GS-28",
        "child_title_pattern": r"(?i)section\s+1.*cooperation",
        "child_type": "Section",
        "parent_title_pattern": r"(?i)chapter\s+VII\b",
        "parent_type": "Chapter",
        "description": "Section 1 (Cooperation) should be under Chapter VII"
    },
    {
        "id": "GS-29",
        "child_title_pattern": r"(?i)section\s+2.*consistency",
        "child_type": "Section",
        "parent_title_pattern": r"(?i)chapter\s+VII\b",
        "parent_type": "Chapter",
        "description": "Section 2 (Consistency) should be under Chapter VII"
    },

    # =========================================================================
    # GROUP 4: Article → Section (articles under specific sections)
    # =========================================================================
    {
        "id": "GS-30",
        "child_title_pattern": r"(?i)article\s+13\b",
        "child_type": "Article",
        "parent_title_pattern": r"(?i)section\s+2.*information",
        "parent_type": "Section",
        "description": "Article 13 (Information for data collected from subject) should be under Section 2 of Ch III",
        "ancestor": True
    },
    {
        "id": "GS-31",
        "child_title_pattern": r"(?i)article\s+15\b",
        "child_type": "Article",
        "parent_title_pattern": r"(?i)section\s+2.*information.*access",
        "parent_type": "Section",
        "description": "Article 15 (Right of access) should be under Section 2 of Ch III",
        "ancestor": True
    },
    {
        "id": "GS-32",
        "child_title_pattern": r"(?i)article\s+16\b",
        "child_type": "Article",
        "parent_title_pattern": r"(?i)section\s+3.*rectification",
        "parent_type": "Section",
        "description": "Article 16 (Right to rectification) should be under Section 3 of Ch III",
        "ancestor": True
    },
    {
        "id": "GS-33",
        "child_title_pattern": r"(?i)article\s+17\b",
        "child_type": "Article",
        "parent_title_pattern": r"(?i)section\s+3.*rectification.*erasure",
        "parent_type": "Section",
        "description": "Article 17 (Right to erasure) should be under Section 3 of Ch III",
        "ancestor": True
    },
    {
        "id": "GS-34",
        "child_title_pattern": r"(?i)article\s+21\b",
        "child_type": "Article",
        "parent_title_pattern": r"(?i)section\s+4.*right\s+to\s+object",
        "parent_type": "Section",
        "description": "Article 21 (Right to object) should be under Section 4 of Ch III",
        "ancestor": True
    },
    {
        "id": "GS-35",
        "child_title_pattern": r"(?i)article\s+24\b",
        "child_type": "Article",
        "parent_title_pattern": r"(?i)section\s+1.*general\s+obligations",
        "parent_type": "Section",
        "description": "Article 24 (Responsibility of the controller) should be under Section 1 of Ch IV",
        "ancestor": True
    },
    {
        "id": "GS-36",
        "child_title_pattern": r"(?i)article\s+32\b",
        "child_type": "Article",
        "parent_title_pattern": r"(?i)section\s+2.*security",
        "parent_type": "Section",
        "description": "Article 32 (Security of processing) should be under Section 2 of Ch IV",
        "ancestor": True
    },
    {
        "id": "GS-37",
        "child_title_pattern": r"(?i)article\s+37\b",
        "child_type": "Article",
        "parent_title_pattern": r"(?i)section\s+4.*data\s+protection\s+officer",
        "parent_type": "Section",
        "description": "Article 37 (Designation of DPO) should be under Section 4 of Ch IV",
        "ancestor": True
    },
    {
        "id": "GS-38",
        "child_title_pattern": r"(?i)article\s+40\b",
        "child_type": "Article",
        "parent_title_pattern": r"(?i)section\s+5.*codes.*conduct",
        "parent_type": "Section",
        "description": "Article 40 (Codes of conduct) should be under Section 5 of Ch IV",
        "ancestor": True
    },
    {
        "id": "GS-39",
        "child_title_pattern": r"(?i)article\s+60\b",
        "child_type": "Article",
        "parent_title_pattern": r"(?i)section\s+1.*cooperation",
        "parent_type": "Section",
        "description": "Article 60 (Cooperation between authorities) should be under Section 1 of Ch VII",
        "ancestor": True
    },
    {
        "id": "GS-40",
        "child_title_pattern": r"(?i)article\s+64\b",
        "child_type": "Article",
        "parent_title_pattern": r"(?i)section\s+2.*consistency",
        "parent_type": "Section",
        "description": "Article 64 (Opinion of the Board) should be under Section 2 of Ch VII",
        "ancestor": True
    },

    # =========================================================================
    # GROUP 5: Boundary / Edge Cases
    # =========================================================================
    {
        "id": "GS-41",
        "child_title_pattern": r"(?i)article\s+4\b",
        "child_type": "Article",
        "parent_title_pattern": r"(?i)chapter\s+I\b",
        "parent_type": "Chapter",
        "description": "Article 4 (Definitions — last article of Ch I) should be under Chapter I",
        "ancestor": True
    },
    {
        "id": "GS-42",
        "child_title_pattern": r"(?i)article\s+11\b",
        "child_type": "Article",
        "parent_title_pattern": r"(?i)chapter\s+II\b",
        "parent_type": "Chapter",
        "description": "Article 11 (last article of Ch II) should be under Chapter II, not Chapter III",
        "ancestor": True
    },
    {
        "id": "GS-43",
        "child_title_pattern": r"(?i)article\s+23\b",
        "child_type": "Article",
        "parent_title_pattern": r"(?i)chapter\s+III\b",
        "parent_type": "Chapter",
        "description": "Article 23 (Restrictions — last article of Ch III) should be under Chapter III",
        "ancestor": True
    },
    {
        "id": "GS-44",
        "child_title_pattern": r"(?i)article\s+43\b",
        "child_type": "Article",
        "parent_title_pattern": r"(?i)chapter\s+IV\b",
        "parent_type": "Chapter",
        "description": "Article 43 (last article of Ch IV) should be under Chapter IV, not Chapter V",
        "ancestor": True
    },
    {
        "id": "GS-45",
        "child_title_pattern": r"(?i)article\s+50\b",
        "child_type": "Article",
        "parent_title_pattern": r"(?i)chapter\s+V\b",
        "parent_type": "Chapter",
        "description": "Article 50 (last article of Ch V) should be under Chapter V",
        "ancestor": True
    },
    {
        "id": "GS-46",
        "child_title_pattern": r"(?i)article\s+83\b",
        "child_type": "Article",
        "parent_title_pattern": r"(?i)chapter\s+VIII\b",
        "parent_type": "Chapter",
        "description": "Article 83 (General conditions for fines) should be under Chapter VIII",
        "ancestor": True
    },
    {
        "id": "GS-47",
        "child_title_pattern": r"(?i)article\s+89\b",
        "child_type": "Article",
        "parent_title_pattern": r"(?i)chapter\s+IX\b",
        "parent_type": "Chapter",
        "description": "Article 89 (Safeguards for research) should be under Chapter IX",
        "ancestor": True
    },
    {
        "id": "GS-48",
        "child_title_pattern": r"(?i)article\s+92\b",
        "child_type": "Article",
        "parent_title_pattern": r"(?i)chapter\s+X\b",
        "parent_type": "Chapter",
        "description": "Article 92 (Exercise of the delegation) should be under Chapter X",
        "ancestor": True
    },
    {
        "id": "GS-49",
        "child_title_pattern": r"(?i)article\s+94\b",
        "child_type": "Article",
        "parent_title_pattern": r"(?i)chapter\s+XI\b",
        "parent_type": "Chapter",
        "description": "Article 94 (Repeal of Directive 95/46/EC) should be under Chapter XI",
        "ancestor": True
    },
    {
        "id": "GS-50",
        "child_title_pattern": r"(?i)article\s+35\b",
        "child_type": "Article",
        "parent_title_pattern": r"(?i)section\s+3.*impact\s+assessment",
        "parent_type": "Section",
        "description": "Article 35 (Data protection impact assessment) should be under Section 3 of Ch IV",
        "ancestor": True
    },
]


# ============================================================================
# Evaluation Logic
# ============================================================================

def find_node_by_pattern(session, title_pattern: str, node_type: str) -> Optional[dict]:
    """Find a node in Neo4j matching a title regex pattern and type."""
    results = session.run(
        "MATCH (n:LawNode {type: $type}) RETURN n.uuid AS uuid, n.title AS title",
        type=node_type
    )
    for record in results:
        if re.search(title_pattern, record["title"]):
            return {"uuid": record["uuid"], "title": record["title"]}
    return None


def find_actual_parent(session, child_uuid: str) -> Optional[dict]:
    """Find the direct parent of a node."""
    result = session.run("""
        MATCH (parent:LawNode)-[:HAS_CHILD]->(child:LawNode {uuid: $uuid})
        RETURN parent.uuid AS uuid, parent.title AS title, parent.type AS type
    """, uuid=child_uuid).single()

    if result:
        return {"uuid": result["uuid"], "title": result["title"], "type": result["type"]}
    return None


def find_ancestor_by_pattern(session, child_uuid: str, ancestor_pattern: str,
                              ancestor_type: str, max_depth: int = 6) -> Optional[dict]:
    """
    Walk up the graph from child to find an ancestor matching the pattern.
    Used for 'ancestor' mode where the parent may be indirect.
    """
    result = session.run("""
        MATCH path = (ancestor:LawNode)-[:HAS_CHILD*1..6]->(child:LawNode {uuid: $uuid})
        WHERE ancestor.type = $type
        RETURN ancestor.uuid AS uuid, ancestor.title AS title, ancestor.type AS type,
               length(path) AS depth
        ORDER BY length(path) ASC
    """, uuid=child_uuid, type=ancestor_type)

    for record in result:
        if re.search(ancestor_pattern, record["title"]):
            return {
                "uuid": record["uuid"],
                "title": record["title"],
                "type": record["type"],
                "depth": record["depth"]
            }
    return None


def evaluate_test_case(session, test_case: dict) -> dict:
    """
    Evaluate a single gold-standard test case.

    Returns a result dict with:
        - id, description
        - status: PASS / FAIL / CHILD_NOT_FOUND / PARENT_NOT_FOUND
        - details
    """
    tc_id = test_case["id"]
    is_ancestor = test_case.get("ancestor", False)

    # Step 1: Find the child node
    child = find_node_by_pattern(
        session,
        test_case["child_title_pattern"],
        test_case["child_type"]
    )

    if not child:
        return {
            "id": tc_id,
            "description": test_case["description"],
            "status": "CHILD_NOT_FOUND",
            "child_pattern": test_case["child_title_pattern"],
            "child_type": test_case["child_type"],
            "details": "Child node not found in graph"
        }

    # Step 2: Check parent relationship
    if is_ancestor:
        # Walk up the graph to find the expected ancestor
        ancestor = find_ancestor_by_pattern(
            session,
            child["uuid"],
            test_case["parent_title_pattern"],
            test_case["parent_type"]
        )

        if ancestor:
            return {
                "id": tc_id,
                "description": test_case["description"],
                "status": "PASS",
                "child": child["title"],
                "expected_ancestor": test_case["parent_title_pattern"],
                "actual_ancestor": ancestor["title"],
                "depth": ancestor["depth"],
                "details": f"Found at depth {ancestor['depth']}"
            }
        else:
            # Find what the actual ancestors are for debugging
            actual_parent = find_actual_parent(session, child["uuid"])
            return {
                "id": tc_id,
                "description": test_case["description"],
                "status": "FAIL",
                "child": child["title"],
                "expected_ancestor_pattern": test_case["parent_title_pattern"],
                "expected_ancestor_type": test_case["parent_type"],
                "actual_parent": actual_parent["title"] if actual_parent else "NO PARENT",
                "actual_parent_type": actual_parent["type"] if actual_parent else None,
                "details": "Expected ancestor not found in path to root"
            }
    else:
        # Direct parent check
        actual_parent = find_actual_parent(session, child["uuid"])

        if not actual_parent:
            return {
                "id": tc_id,
                "description": test_case["description"],
                "status": "FAIL",
                "child": child["title"],
                "expected_parent_pattern": test_case["parent_title_pattern"],
                "actual_parent": "NO PARENT (root node)",
                "details": "Node has no parent but should have one"
            }

        # Check if actual parent matches expected pattern
        if (re.search(test_case["parent_title_pattern"], actual_parent["title"]) and
                actual_parent["type"] == test_case["parent_type"]):
            return {
                "id": tc_id,
                "description": test_case["description"],
                "status": "PASS",
                "child": child["title"],
                "expected_parent": test_case["parent_title_pattern"],
                "actual_parent": actual_parent["title"],
                "actual_parent_type": actual_parent["type"],
                "details": "Direct parent matches expected"
            }
        else:
            return {
                "id": tc_id,
                "description": test_case["description"],
                "status": "FAIL",
                "child": child["title"],
                "expected_parent_pattern": test_case["parent_title_pattern"],
                "expected_parent_type": test_case["parent_type"],
                "actual_parent": actual_parent["title"],
                "actual_parent_type": actual_parent["type"],
                "details": "Parent does not match expected"
            }


# ============================================================================
# Main Evaluation
# ============================================================================

def run_evaluation():
    """Run the full gold-standard parent-child evaluation."""
    print("\n" + "#" * 60)
    print("#  LAW INSERTION — PARENT-CHILD GOLD STANDARD EVALUATION")
    print("#" * 60)
    print(f"  Timestamp:   {datetime.now().isoformat()}")
    print(f"  Neo4j:       {NEO4J_URI}")
    print(f"  Test cases:  {len(GOLD_STANDARD)}")

    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    all_results = []

    try:
        with driver.session() as session:
            for tc in GOLD_STANDARD:
                result = evaluate_test_case(session, tc)
                all_results.append(result)
    finally:
        driver.close()

    # Categorize results
    passed = [r for r in all_results if r["status"] == "PASS"]
    failed = [r for r in all_results if r["status"] == "FAIL"]
    not_found = [r for r in all_results if r["status"] == "CHILD_NOT_FOUND"]

    # Print detailed results
    print("\n" + "=" * 60)
    print("DETAILED RESULTS")
    print("=" * 60)

    for r in all_results:
        icon = {"PASS": "✓", "FAIL": "✗", "CHILD_NOT_FOUND": "?"}[r["status"]]
        print(f"\n  [{icon}] {r['id']}: {r['description']}")
        if r["status"] == "PASS":
            print(f"      Child:  {r.get('child', 'N/A')}")
            ancestor_key = "actual_ancestor" if "actual_ancestor" in r else "actual_parent"
            print(f"      Parent: {r.get(ancestor_key, 'N/A')}")
            if "depth" in r:
                print(f"      Depth:  {r['depth']}")
        elif r["status"] == "FAIL":
            print(f"      Child:           {r.get('child', 'N/A')}")
            print(f"      Expected parent: {r.get('expected_parent_pattern', r.get('expected_ancestor_pattern', 'N/A'))}")
            print(f"      Actual parent:   {r.get('actual_parent', 'N/A')} ({r.get('actual_parent_type', 'N/A')})")
        elif r["status"] == "CHILD_NOT_FOUND":
            print(f"      Pattern: {r.get('child_pattern', 'N/A')} (type: {r.get('child_type', 'N/A')})")

    # Summary
    total = len(all_results)
    evaluable = len(passed) + len(failed)
    accuracy = (len(passed) / evaluable * 100) if evaluable > 0 else 0

    print("\n" + "#" * 60)
    print("#  SUMMARY")
    print("#" * 60)
    print(f"  Total test cases:     {total}")
    print(f"  Passed:               {len(passed)}")
    print(f"  Failed:               {len(failed)}")
    print(f"  Child not found:      {len(not_found)}")
    print(f"  Evaluable:            {evaluable}")
    print(f"  Parent Assignment Accuracy: {accuracy:.1f}%")

    # Breakdown by group
    groups = {
        "Chapter → Act": [r for r in all_results if r["id"].startswith("GS-0")],
        "Article → Chapter": [r for r in all_results if "GS-08" <= r["id"] <= "GS-20"],
        "Section → Chapter": [r for r in all_results if "GS-21" <= r["id"] <= "GS-29"],
        "Article → Section": [r for r in all_results if "GS-30" <= r["id"] <= "GS-40"],
        "Edge Cases": [r for r in all_results if "GS-41" <= r["id"] <= "GS-50"],
    }

    print(f"\n  Breakdown by relationship type:")
    for group_name, group_results in groups.items():
        group_passed = sum(1 for r in group_results if r["status"] == "PASS")
        group_total = len(group_results)
        group_pct = (group_passed / group_total * 100) if group_total > 0 else 0
        print(f"    {group_name:25s}: {group_passed}/{group_total} ({group_pct:.0f}%)")

    print("#" * 60)

    # Save results
    output_path = os.path.join(os.path.dirname(__file__), "eval_parent_child_results.json")
    output = {
        "timestamp": datetime.now().isoformat(),
        "summary": {
            "total": total,
            "passed": len(passed),
            "failed": len(failed),
            "child_not_found": len(not_found),
            "accuracy_pct": accuracy
        },
        "results": all_results
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n  Results saved to: {output_path}")

    return accuracy


def export_gold_standard():
    """Export the gold standard test set to a standalone JSON file."""
    output_path = os.path.join(os.path.dirname(__file__), "gold_standard_parent_child.json")
    with open(output_path, "w") as f:
        json.dump(GOLD_STANDARD, f, indent=2)
    print(f"Gold standard exported to: {output_path}")
    print(f"Total test cases: {len(GOLD_STANDARD)}")


if __name__ == "__main__":
    import sys
    if "--export" in sys.argv:
        export_gold_standard()
    else:
        run_evaluation()
