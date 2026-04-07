"""
Content Completeness Evaluation for Law Insertion (GDPR-specific)

Verifies that the GDPR was fully and correctly inserted by checking:
1. All 11 Chapters are present (Chapter I through Chapter XI)
2. All 99 Articles are present (Article 1 through Article 99)
3. Each Article is under the correct Chapter
4. Key Sections are present where expected

This is a ground-truth check — we know the exact structure of the GDPR.
"""

import os
import sys
import re
import json
from datetime import datetime
from neo4j import GraphDatabase

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD


# ============================================================================
# GDPR Ground Truth
# ============================================================================

# The 11 Chapters of the GDPR
GDPR_CHAPTERS = {
    "I": "General provisions",
    "II": "Principles",
    "III": "Rights of the data subject",
    "IV": "Controller and processor",
    "V": "Transfers of personal data to third countries or international organisations",
    "VI": "Independent supervisory authorities",
    "VII": "Cooperation and consistency",
    "VIII": "Remedies, liability and penalties",
    "IX": "Provisions relating to specific processing situations",
    "X": "Delegated acts and implementing acts",
    "XI": "Final provisions",
}

# Article-to-Chapter mapping (Article number -> Chapter Roman numeral)
ARTICLE_TO_CHAPTER = {
    # Chapter I: General provisions (Articles 1-4)
    1: "I", 2: "I", 3: "I", 4: "I",
    # Chapter II: Principles (Articles 5-11)
    5: "II", 6: "II", 7: "II", 8: "II", 9: "II", 10: "II", 11: "II",
    # Chapter III: Rights of the data subject (Articles 12-23)
    12: "III", 13: "III", 14: "III", 15: "III", 16: "III", 17: "III",
    18: "III", 19: "III", 20: "III", 21: "III", 22: "III", 23: "III",
    # Chapter IV: Controller and processor (Articles 24-43)
    24: "IV", 25: "IV", 26: "IV", 27: "IV", 28: "IV", 29: "IV",
    30: "IV", 31: "IV", 32: "IV", 33: "IV", 34: "IV", 35: "IV",
    36: "IV", 37: "IV", 38: "IV", 39: "IV", 40: "IV", 41: "IV",
    42: "IV", 43: "IV",
    # Chapter V: Transfers (Articles 44-50)
    44: "V", 45: "V", 46: "V", 47: "V", 48: "V", 49: "V", 50: "V",
    # Chapter VI: Supervisory authorities (Articles 51-59)
    51: "VI", 52: "VI", 53: "VI", 54: "VI", 55: "VI", 56: "VI",
    57: "VI", 58: "VI", 59: "VI",
    # Chapter VII: Cooperation and consistency (Articles 60-76)
    60: "VII", 61: "VII", 62: "VII", 63: "VII", 64: "VII", 65: "VII",
    66: "VII", 67: "VII", 68: "VII", 69: "VII", 70: "VII", 71: "VII",
    72: "VII", 73: "VII", 74: "VII", 75: "VII", 76: "VII",
    # Chapter VIII: Remedies (Articles 77-84)
    77: "VIII", 78: "VIII", 79: "VIII", 80: "VIII", 81: "VIII",
    82: "VIII", 83: "VIII", 84: "VIII",
    # Chapter IX: Specific processing (Articles 85-91)
    85: "IX", 86: "IX", 87: "IX", 88: "IX", 89: "IX", 90: "IX", 91: "IX",
    # Chapter X: Delegated acts (Articles 92-93)
    92: "X", 93: "X",
    # Chapter XI: Final provisions (Articles 94-99)
    94: "XI", 95: "XI", 96: "XI", 97: "XI", 98: "XI", 99: "XI",
}

# Sections within Chapter III (known structure)
GDPR_SECTIONS_CHAPTER_III = [
    "Transparency and modalities",
    "Information and access to personal data",
    "Rectification and erasure",
    "Right to object and automated individual decision-making",
    "Restrictions",
]

# Sections within Chapter IV
GDPR_SECTIONS_CHAPTER_IV = [
    "General obligations",
    "Security of personal data",
    "Data protection impact assessment and prior consultation",
    "Data protection officer",
    "Codes of conduct and certification",
]

# Sections within Chapter VII
GDPR_SECTIONS_CHAPTER_VII = [
    "Cooperation",
    "Consistency",
    "European data protection board",
]


# ============================================================================
# Check 1: Chapter Completeness
# ============================================================================

def check_chapters(driver):
    """Verify all 11 GDPR chapters are present."""
    print("\n" + "=" * 60)
    print("CHECK 1: Chapter Completeness (11 expected)")
    print("=" * 60)

    with driver.session() as session:
        results = session.run("""
            MATCH (n:LawNode)
            WHERE n.type = 'Chapter'
            RETURN n.title AS title, n.uuid AS uuid
            ORDER BY n.title
        """)
        chapters = [dict(r) for r in results]

    found_chapters = {}
    for ch in chapters:
        title = ch["title"]
        # Try to extract Roman numeral from title
        for roman in GDPR_CHAPTERS.keys():
            # Match patterns like "Chapter II", "CHAPTER II", "Chapter II -", etc.
            pattern = rf'(?i)chapter\s+{roman}(?:\s|$|-|–|:)'
            if re.search(pattern, title):
                found_chapters[roman] = title
                break

    missing = set(GDPR_CHAPTERS.keys()) - set(found_chapters.keys())
    found = set(found_chapters.keys())

    print(f"  Expected: {len(GDPR_CHAPTERS)} chapters")
    print(f"  Found:    {len(found)} chapters")
    print(f"  Raw chapter nodes in DB: {len(chapters)}")

    if found:
        print(f"\n  Found chapters:")
        for roman in sorted(found, key=lambda x: list(GDPR_CHAPTERS.keys()).index(x)):
            print(f"    ✓ Chapter {roman}: {found_chapters[roman][:60]}")

    if missing:
        print(f"\n  Missing chapters:")
        for roman in sorted(missing, key=lambda x: list(GDPR_CHAPTERS.keys()).index(x)):
            print(f"    ✗ Chapter {roman}: {GDPR_CHAPTERS[roman]}")

    coverage = len(found) / len(GDPR_CHAPTERS) * 100
    passed = len(missing) == 0
    status = "✓ PASS" if passed else "✗ FAIL"
    print(f"\n  Coverage: {coverage:.0f}%")
    print(f"  {status}")

    return passed, {
        "expected": len(GDPR_CHAPTERS),
        "found": len(found),
        "coverage_pct": coverage,
        "missing_chapters": list(missing),
        "found_chapters": found_chapters
    }


# ============================================================================
# Check 2: Article Completeness
# ============================================================================

def check_articles(driver):
    """Verify all 99 GDPR articles are present."""
    print("\n" + "=" * 60)
    print("CHECK 2: Article Completeness (99 expected)")
    print("=" * 60)

    with driver.session() as session:
        results = session.run("""
            MATCH (n:LawNode)
            WHERE n.type = 'Article'
            RETURN n.title AS title, n.uuid AS uuid
            ORDER BY n.title
        """)
        articles = [dict(r) for r in results]

    found_articles = {}
    for art in articles:
        title = art["title"]
        # Extract article number from title
        match = re.search(r'(?i)article\s+(\d+)', title)
        if match:
            num = int(match.group(1))
            if 1 <= num <= 99:
                found_articles[num] = title

    expected = set(range(1, 100))
    found = set(found_articles.keys())
    missing = expected - found

    print(f"  Expected: 99 articles")
    print(f"  Found:    {len(found)} articles")
    print(f"  Raw article nodes in DB: {len(articles)}")

    if missing:
        print(f"\n  Missing articles ({len(missing)}):")
        for num in sorted(missing):
            chapter = ARTICLE_TO_CHAPTER.get(num, "?")
            print(f"    ✗ Article {num} (should be in Chapter {chapter})")

    coverage = len(found) / 99 * 100
    passed = len(missing) == 0
    status = "✓ PASS" if passed else "✗ FAIL"
    print(f"\n  Coverage: {coverage:.1f}% ({len(found)}/99)")
    print(f"  {status}")

    return passed, {
        "expected": 99,
        "found": len(found),
        "coverage_pct": coverage,
        "missing_articles": sorted(list(missing)),
        "found_articles": {str(k): v for k, v in found_articles.items()}
    }


# ============================================================================
# Check 3: Article-Chapter Placement
# ============================================================================

def check_article_chapter_placement(driver):
    """
    Verify each Article is under the correct Chapter.
    Walks up the graph from each Article to find its ancestor Chapter.
    """
    print("\n" + "=" * 60)
    print("CHECK 3: Article-Chapter Placement")
    print("=" * 60)

    correct = 0
    incorrect = 0
    unverifiable = 0
    details = []

    with driver.session() as session:
        # For each article, find its ancestor chapter
        results = session.run("""
            MATCH (art:LawNode)
            WHERE art.type = 'Article'
            OPTIONAL MATCH path = (ch:LawNode)-[:HAS_CHILD*1..5]->(art)
            WHERE ch.type = 'Chapter'
            RETURN art.title AS art_title, art.uuid AS art_uuid,
                   ch.title AS ch_title, ch.type AS ch_type
        """)

        for record in results:
            art_title = record["art_title"]
            ch_title = record["ch_title"]

            # Extract article number
            art_match = re.search(r'(?i)article\s+(\d+)', art_title)
            if not art_match:
                continue

            art_num = int(art_match.group(1))
            expected_chapter = ARTICLE_TO_CHAPTER.get(art_num)

            if not expected_chapter:
                continue

            if not ch_title:
                unverifiable += 1
                details.append({
                    "article": art_num,
                    "expected_chapter": expected_chapter,
                    "actual_chapter": None,
                    "status": "NO_ANCESTOR_CHAPTER"
                })
                continue

            # Extract chapter Roman numeral from ancestor
            actual_chapter = None
            for roman in GDPR_CHAPTERS.keys():
                pattern = rf'(?i)chapter\s+{roman}(?:\s|$|-|–|:)'
                if re.search(pattern, ch_title):
                    actual_chapter = roman
                    break

            if actual_chapter == expected_chapter:
                correct += 1
            else:
                incorrect += 1
                details.append({
                    "article": art_num,
                    "expected_chapter": expected_chapter,
                    "actual_chapter": actual_chapter or ch_title[:40],
                    "status": "WRONG_CHAPTER"
                })

    total = correct + incorrect + unverifiable
    accuracy = (correct / (correct + incorrect) * 100) if (correct + incorrect) > 0 else 0

    print(f"  Articles checked:  {total}")
    print(f"  Correct placement: {correct}")
    print(f"  Wrong placement:   {incorrect}")
    print(f"  No ancestor found: {unverifiable}")
    print(f"  Placement accuracy: {accuracy:.1f}%")

    if incorrect > 0:
        print(f"\n  Misplaced articles:")
        for d in [x for x in details if x["status"] == "WRONG_CHAPTER"][:10]:
            print(f"    ✗ Article {d['article']}: expected Chapter {d['expected_chapter']}, "
                  f"got {d['actual_chapter']}")

    if unverifiable > 0:
        print(f"\n  Articles with no ancestor Chapter:")
        for d in [x for x in details if x["status"] == "NO_ANCESTOR_CHAPTER"][:10]:
            print(f"    ⚠ Article {d['article']}: expected Chapter {d['expected_chapter']}")

    passed = incorrect == 0 and unverifiable == 0
    status = "✓ PASS" if passed else "✗ FAIL"
    print(f"\n  {status}")

    return passed, {
        "total": total,
        "correct": correct,
        "incorrect": incorrect,
        "unverifiable": unverifiable,
        "accuracy_pct": accuracy,
        "misplaced": [d for d in details if d["status"] == "WRONG_CHAPTER"],
        "no_ancestor": [d for d in details if d["status"] == "NO_ANCESTOR_CHAPTER"]
    }


# ============================================================================
# Check 4: Section Presence (Spot Check)
# ============================================================================

def check_sections(driver):
    """
    Spot-check that key Sections exist in the graph.
    The GDPR has named Sections within Chapters III, IV, VI, and VII.
    """
    print("\n" + "=" * 60)
    print("CHECK 4: Section Presence (Spot Check)")
    print("=" * 60)

    with driver.session() as session:
        results = session.run("""
            MATCH (n:LawNode)
            WHERE n.type = 'Section'
            RETURN n.title AS title, n.uuid AS uuid
        """)
        sections = [dict(r) for r in results]

    section_titles = [s["title"].lower() for s in sections]

    all_expected = (
        GDPR_SECTIONS_CHAPTER_III +
        GDPR_SECTIONS_CHAPTER_IV +
        GDPR_SECTIONS_CHAPTER_VII
    )

    found = []
    missing = []

    for expected in all_expected:
        # Fuzzy match: check if the expected section name appears in any section title
        matched = any(expected.lower() in t for t in section_titles)
        if matched:
            found.append(expected)
        else:
            missing.append(expected)

    print(f"  Total Section nodes in DB: {len(sections)}")
    print(f"  Expected key sections:     {len(all_expected)}")
    print(f"  Found:                     {len(found)}")
    print(f"  Missing:                   {len(missing)}")

    if found:
        print(f"\n  Found sections:")
        for s in found:
            print(f"    ✓ {s}")

    if missing:
        print(f"\n  Missing sections:")
        for s in missing:
            print(f"    ✗ {s}")

    coverage = len(found) / len(all_expected) * 100 if all_expected else 100
    passed = len(missing) == 0
    status = "✓ PASS" if passed else "⚠ PARTIAL"
    print(f"\n  Coverage: {coverage:.0f}%")
    print(f"  {status}")

    return passed, {
        "total_sections_in_db": len(sections),
        "expected_key_sections": len(all_expected),
        "found": len(found),
        "missing": missing,
        "coverage_pct": coverage
    }


# ============================================================================
# Main
# ============================================================================

def run_all_checks():
    """Run all content completeness checks and produce a summary."""
    print("\n" + "#" * 60)
    print("#  LAW INSERTION — CONTENT COMPLETENESS EVALUATION (GDPR)")
    print("#" * 60)
    print(f"  Timestamp: {datetime.now().isoformat()}")
    print(f"  Neo4j:     {NEO4J_URI}")

    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    results = {}

    try:
        results["chapter_completeness"] = check_chapters(driver)
        results["article_completeness"] = check_articles(driver)
        results["article_chapter_placement"] = check_article_chapter_placement(driver)
        results["section_presence"] = check_sections(driver)
    finally:
        driver.close()

    # Summary
    print("\n" + "#" * 60)
    print("#  SUMMARY")
    print("#" * 60)

    all_passed = True
    for name, (passed, details) in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        # Add key metric
        if "coverage_pct" in details:
            status += f"  ({details['coverage_pct']:.0f}% coverage)"
        elif "accuracy_pct" in details:
            status += f"  ({details['accuracy_pct']:.0f}% accuracy)"
        print(f"  {status}  {name}")
        if not passed:
            all_passed = False

    overall = "✓ ALL CHECKS PASSED" if all_passed else "✗ SOME CHECKS FAILED"
    print(f"\n  Overall: {overall}")
    print("#" * 60)

    # Save results
    output_path = os.path.join(os.path.dirname(__file__), "eval_completeness_results.json")
    serializable = {}
    for name, (passed, details) in results.items():
        serializable[name] = {"passed": passed, "details": details}

    with open(output_path, "w") as f:
        json.dump(serializable, f, indent=2, default=str)
    print(f"\n  Results saved to: {output_path}")

    return all_passed


if __name__ == "__main__":
    run_all_checks()
