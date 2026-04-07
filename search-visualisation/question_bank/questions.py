"""
Shared question bank for evaluation scripts.

Questions span multiple cases in the knowledge graph:
  - CNIL v Google (SAN-2024-020) — cookie consent, Gmail advertising
  - DPC v TikTok — GDPR Article 46 data transfers
  - Marriott GDPR Case — Article 32 security, breach notification
  - ClearviewAI — biometric data, Article 9, right of access
  - Grindr — consent, special categories

Questions are organized by the strategy best suited to answer them.
Each question has a "best_strategy" field for strategy-specific evaluation.

IMPORTANT: find_from_law questions MUST reference GDPR articles (the LawNode
database contains GDPR articles only, not national laws like French LIL or CPCE).

Used by comparative_strategy_viz.py and provenance_tracing.py.
"""

from typing import List, Dict

# ═══════════════════════════════════════════════════════════════════════════
# FIND BEST PATH — Fact→Conclusion pathfinding
# Best for: causal chains, tracing how facts led to outcomes,
#           citation/source precision, remediation paths
# ═══════════════════════════════════════════════════════════════════════════

_FIND_BEST_PATH: List[Dict[str, str]] = [
    {
        "id": "Q1",
        "theme": "causal_chain",
        "best_strategy": "find_best_path",
        "question": (
            "Trace the causal chain from the facts about Google's cookie "
            "consent mechanism during account creation to the final "
            "conclusion of a cookie consent violation. What facts were "
            "established, what rules applied, and what was concluded?"
        ),
        "focus": "fact→rule→conclusion chain, cookie consent violation",
    },
    {
        "id": "Q2",
        "theme": "causal_chain",
        "best_strategy": "find_best_path",
        "question": (
            "How did the factual finding that Gmail advertising messages "
            "resembled personal emails lead to the legal conclusion that "
            "they constituted electronic prospecting without consent? "
            "Trace the full reasoning path from facts to conclusion."
        ),
        "focus": "fact→conclusion path, Gmail ads, electronic prospecting",
    },
    {
        "id": "Q3",
        "theme": "remediation",
        "best_strategy": "find_best_path",
        "question": (
            "What compliance failures were identified in Google's "
            "'Express personalisation' account creation journey, and "
            "what corrective measures did the decision require? Connect "
            "the violation to the remedy."
        ),
        "focus": "violation→remedy path, express personalisation, compliance",
    },
    {
        "id": "Q4",
        "theme": "citation",
        "best_strategy": "find_best_path",
        "question": (
            "What quantitative evidence did the CNIL present to support "
            "the severity of the violations, and how did these figures "
            "influence the final fine amounts of 150 million and 60 "
            "million euros?"
        ),
        "focus": "evidence→fine calculation path, quantitative data",
    },
    {
        "id": "Q5",
        "theme": "remediation",
        "best_strategy": "find_best_path",
        "question": (
            "What periodic penalty payment conditions were imposed on "
            "Google, and what is the path from the identified violations "
            "to the specific compliance actions required to avoid the "
            "daily penalty?"
        ),
        "focus": "violation→astreinte→compliance path, deadline, daily amount",
    },
]

# ═══════════════════════════════════════════════════════════════════════════
# ISSUE HUB — Issue-centric expansion
# Best for: identifying legal issues, understanding all aspects of an issue,
#           case basics, key principles connected to issues
# ═══════════════════════════════════════════════════════════════════════════

_ISSUE_HUB: List[Dict[str, str]] = [
    {
        "id": "Q6",
        "theme": "legal_issues",
        "best_strategy": "issue_hub",
        "question": (
            "What were the distinct legal issues before the CNIL restricted "
            "committee? List each breach allegation separately, identifying "
            "the relevant statutory provision and the facts supporting each."
        ),
        "focus": "legal issues, breach allegations, statutory provisions",
    },
    {
        "id": "Q7",
        "theme": "legal_issues",
        "best_strategy": "issue_hub",
        "question": (
            "What legal issue arose regarding the validity of user consent "
            "for cookies during Google account creation? Identify all the "
            "facts, rules, and interpretations connected to this issue."
        ),
        "focus": "cookie consent issue, connected IRAC nodes",
    },
    {
        "id": "Q8",
        "theme": "case_basics",
        "best_strategy": "issue_hub",
        "question": (
            "What are the key facts of the CNIL v Google case? Identify the "
            "main conduct under investigation, the services involved (Google "
            "account creation, Gmail), and how these facts connect to the "
            "legal issues raised."
        ),
        "focus": "facts, conduct, services, connection to issues",
    },
    {
        "id": "Q9",
        "theme": "key_principles",
        "best_strategy": "issue_hub",
        "question": (
            "What legal principle regarding 'free consent' for cookies does "
            "this decision establish? How does the issue of 'cookie walls' "
            "connect to the broader principle about conditioning service "
            "access on cookie acceptance?"
        ),
        "focus": "free consent principle, cookie wall issue, connected rules",
    },
    {
        "id": "Q10",
        "theme": "legal_issues",
        "best_strategy": "issue_hub",
        "question": (
            "How does the restricted committee address the jurisdictional "
            "issue — specifically the companies' argument that the GDPR's "
            "'one-stop-shop' mechanism should prevent the CNIL from acting? "
            "What facts, rules, and interpretations support the committee's "
            "position?"
        ),
        "focus": "jurisdiction issue, one-stop-shop, all connected nodes",
    },
]

# ═══════════════════════════════════════════════════════════════════════════
# REASONING CHAIN — Application-centric IRAC chain walking
# Best for: deep reasoning, ratio decidendi, judgment logic,
#           procedural analysis, policy implications
# ═══════════════════════════════════════════════════════════════════════════

_REASONING_CHAIN: List[Dict[str, str]] = [
    {
        "id": "Q11",
        "theme": "reasoning",
        "best_strategy": "reasoning_chain",
        "question": (
            "How did the restricted committee reason that Google's cookie "
            "consent mechanism during account creation failed to meet the "
            "GDPR requirements for valid consent? Trace the reasoning chain "
            "from the identified facts about the consent flow, through the "
            "applicable GDPR rules on freely given and informed consent, "
            "to the final conclusion of a violation."
        ),
        "focus": "cookie consent, GDPR consent requirements, IRAC reasoning steps",
    },
    {
        "id": "Q12",
        "theme": "reasoning",
        "best_strategy": "reasoning_chain",
        "question": (
            "How did the restricted committee reason that Gmail advertising "
            "messages constituted 'electronic prospecting' under Article "
            "L. 34-5 of the CPCE, applying the CJEU's StWL judgment? "
            "Explain the application of law to facts."
        ),
        "focus": "Gmail ads, CPCE, StWL application, reasoning chain",
    },
    {
        "id": "Q13",
        "theme": "reasoning",
        "best_strategy": "reasoning_chain",
        "question": (
            "Why did the restricted committee determine that Google LLC and "
            "Google Ireland Limited are 'joint controllers' for both the "
            "cookie and email prospecting violations? Trace the reasoning "
            "from the applicable rules through to the conclusion."
        ),
        "focus": "joint controllers, reasoning chain, shared responsibility",
    },
    {
        "id": "Q14",
        "theme": "judgment",
        "best_strategy": "reasoning_chain",
        "question": (
            "What did the restricted committee ultimately decide regarding "
            "each breach allegation? For each finding, explain the reasoning "
            "that led from the identified issue through the application of "
            "law to the specific sanction imposed."
        ),
        "focus": "decision, reasoning per breach, sanctions",
    },
    {
        "id": "Q15",
        "theme": "reasoning",
        "best_strategy": "reasoning_chain",
        "question": (
            "The companies argued that users who created Gmail accounts had "
            "given informed consent because creating the account implied "
            "acceptance of advertising. How did the restricted committee "
            "reason through and reject this argument step by step?"
        ),
        "focus": "implied consent rejection, step-by-step reasoning",
    },
]

# ═══════════════════════════════════════════════════════════════════════════
# FIND SIMILAR CASES — Cross-case comparison via shared LawNodes
# Best for: comparing across cases, finding shared legal authorities,
#           understanding how different cases apply the same law
# ═══════════════════════════════════════════════════════════════════════════

_SIMILAR_CASES: List[Dict[str, str]] = [
    {
        "id": "Q16",
        "theme": "cross_case",
        "best_strategy": "find_similar_cases",
        "question": (
            "How does the CNIL's approach to cookie consent violations in "
            "the Google case compare to its enforcement in other cases? "
            "Find similar cases that deal with consent requirements for "
            "cookies or tracking technologies."
        ),
        "focus": "cross-case comparison, cookie consent, similar enforcement",
    },
    {
        "id": "Q17",
        "theme": "cross_case",
        "best_strategy": "find_similar_cases",
        "question": (
            "Which other cases in the knowledge graph share legal "
            "provisions about the definition of consent under GDPR "
            "Article 4(11) and Article 7? Compare how consent "
            "requirements were applied across different cases."
        ),
        "focus": "GDPR consent definition, cross-case comparison, Article 7",
    },
    {
        "id": "Q18",
        "theme": "cross_case",
        "best_strategy": "find_similar_cases",
        "question": (
            "How do the fine calculation approaches compare across the "
            "Google, Marriott, and ClearviewAI cases? What shared GDPR "
            "provisions (such as Article 83) were used to determine "
            "proportionality of sanctions?"
        ),
        "focus": "fine calculation, Article 83, cross-case comparison",
    },
    {
        "id": "Q19",
        "theme": "cross_case",
        "best_strategy": "find_similar_cases",
        "question": (
            "Are there other cases in the knowledge graph that address "
            "joint controllership similar to the Google case? Compare "
            "how different decisions determined shared responsibility "
            "between corporate entities."
        ),
        "focus": "joint controllership, cross-case, shared responsibility",
    },
    {
        "id": "Q20",
        "theme": "cross_case",
        "best_strategy": "find_similar_cases",
        "question": (
            "Which cases in the knowledge graph deal with data protection "
            "violations involving personal data security under GDPR "
            "Article 32? Compare the security obligations and how "
            "breaches were assessed across cases."
        ),
        "focus": "Article 32, data security, cross-case breach assessment",
    },
]

# ═══════════════════════════════════════════════════════════════════════════
# FIND FROM LAW — LawNode-centric: law article → citing cases
# Best for: understanding specific legal provisions, how articles are
#           interpreted, article-to-case connections
# ═══════════════════════════════════════════════════════════════════════════

_FIND_FROM_LAW: List[Dict[str, str]] = [
    {
        "id": "Q21",
        "theme": "law_interpretation",
        "best_strategy": "find_from_law",
        "question": (
            "What does GDPR Article 7 require for valid consent? How "
            "have different cases in the knowledge graph applied these "
            "consent conditions, and what violations were found?"
        ),
        "focus": "GDPR Article 7, consent conditions, case applications",
    },
    {
        "id": "Q22",
        "theme": "law_interpretation",
        "best_strategy": "find_from_law",
        "question": (
            "How does GDPR Article 83 define the criteria for imposing "
            "administrative fines? What factors must be considered when "
            "determining the fine amount, and how was Article 83 applied "
            "in the cases in the knowledge graph?"
        ),
        "focus": "GDPR Article 83, fine criteria, proportionality",
    },
    {
        "id": "Q23",
        "theme": "law_interpretation",
        "best_strategy": "find_from_law",
        "question": (
            "What do GDPR Articles 4(7) and 26 say about the definition "
            "of 'controller' and 'joint controllers'? Which cases in the "
            "knowledge graph cite these provisions, and how were they "
            "interpreted?"
        ),
        "focus": "GDPR Articles 4(7) and 26, joint controller, interpretation",
    },
    {
        "id": "Q24",
        "theme": "law_interpretation",
        "best_strategy": "find_from_law",
        "question": (
            "What obligations does GDPR Article 32 impose regarding the "
            "security of personal data processing? Which cases cite this "
            "article, and what security failures were identified?"
        ),
        "focus": "GDPR Article 32, security obligations, case citations",
    },
    {
        "id": "Q25",
        "theme": "law_interpretation",
        "best_strategy": "find_from_law",
        "question": (
            "How does GDPR Article 9 regulate the processing of special "
            "categories of personal data such as biometric data? Which "
            "cases in the knowledge graph involve Article 9 violations, "
            "and what were the findings?"
        ),
        "focus": "GDPR Article 9, special categories, biometric data, cases",
    },
]

# ═══════════════════════════════════════════════════════════════════════════
# LAW TREE EXPLORER — Hierarchical LawNode traversal
# Best for: exploring the structure of a legal provision, understanding
#           parent/child article hierarchy, seeing which cases cite
#           provisions at different levels of the hierarchy
# ═══════════════════════════════════════════════════════════════════════════

_LAW_TREE_EXPLORER: List[Dict[str, str]] = [
    {
        "id": "Q26",
        "theme": "law_hierarchy",
        "best_strategy": "law_tree_explorer",
        "question": (
            "Explore the full structure of GDPR Article 7 on conditions "
            "for consent. What sub-paragraphs does it contain, what "
            "chapter does it belong to, and which cases in the knowledge "
            "graph cite provisions at each level of the hierarchy?"
        ),
        "focus": "Article 7 hierarchy, sub-paragraphs, chapter context, citing cases",
    },
    {
        "id": "Q27",
        "theme": "law_hierarchy",
        "best_strategy": "law_tree_explorer",
        "question": (
            "Show the hierarchical breakdown of GDPR Article 83 on "
            "administrative fines. What are its sub-provisions, how do "
            "they relate to the parent chapter on remedies, and which "
            "cases reference different parts of this article?"
        ),
        "focus": "Article 83 tree, fine sub-provisions, chapter context",
    },
    {
        "id": "Q28",
        "theme": "law_hierarchy",
        "best_strategy": "law_tree_explorer",
        "question": (
            "What is the hierarchical context of GDPR Article 5 on "
            "principles relating to processing of personal data? Show "
            "its parent chapter, all sub-paragraphs (such as lawfulness, "
            "fairness, purpose limitation, data minimisation), and which "
            "cases cite each sub-principle."
        ),
        "focus": "Article 5 tree, processing principles, sub-paragraphs, cases",
    },
    {
        "id": "Q29",
        "theme": "law_hierarchy",
        "best_strategy": "law_tree_explorer",
        "question": (
            "Explore the structure of GDPR Article 9 on special categories "
            "of personal data. What exceptions and conditions does it list "
            "in its sub-paragraphs, and which cases (such as ClearviewAI "
            "or Grindr) cite specific parts of this article?"
        ),
        "focus": "Article 9 tree, special categories, exceptions, case citations",
    },
    {
        "id": "Q30",
        "theme": "law_hierarchy",
        "best_strategy": "law_tree_explorer",
        "question": (
            "Show the full hierarchical tree of GDPR Article 32 on "
            "security of processing. What are its sub-provisions about "
            "technical and organisational measures, and which cases "
            "(such as the Marriott case) reference each part?"
        ),
        "focus": "Article 32 tree, security measures, sub-provisions, Marriott",
    },
]

# ═══════════════════════════════════════════════════════════════════════════
# Combined question bank
# ═══════════════════════════════════════════════════════════════════════════

QUESTIONS: List[Dict[str, str]] = (
    _FIND_BEST_PATH
    + _ISSUE_HUB
    + _REASONING_CHAIN
    + _SIMILAR_CASES
    + _FIND_FROM_LAW
    + _LAW_TREE_EXPLORER
)

# ═══════════════════════════════════════════════════════════════════════════
# Strategy-to-questions mapping (for strategy-specific evaluation)
# ═══════════════════════════════════════════════════════════════════════════

STRATEGY_QUESTIONS: Dict[str, List[str]] = {
    "find_best_path":      ["Q1", "Q2", "Q3", "Q4", "Q5"],
    "issue_hub":           ["Q6", "Q7", "Q8", "Q9", "Q10"],
    "reasoning_chain":     ["Q11", "Q12", "Q13", "Q14", "Q15"],
    "find_similar_cases":  ["Q16", "Q17", "Q18", "Q19", "Q20"],
    "find_from_law":       ["Q21", "Q22", "Q23", "Q24", "Q25"],
    "law_tree_explorer":   ["Q26", "Q27", "Q28", "Q29", "Q30"],
}

# ═══════════════════════════════════════════════════════════════════════════
# Best strategy per theme (backward compatibility)
# ═══════════════════════════════════════════════════════════════════════════

THEME_BEST_STRATEGY: Dict[str, str] = {
    "causal_chain":        "find_best_path",
    "remediation":         "find_best_path",
    "citation":            "find_best_path",
    "legal_issues":        "issue_hub",
    "case_basics":         "issue_hub",
    "key_principles":      "issue_hub",
    "reasoning":           "reasoning_chain",
    "judgment":            "reasoning_chain",
    "cross_case":          "find_similar_cases",
    "law_interpretation":  "find_from_law",
    "law_hierarchy":       "law_tree_explorer",
}

# Theme metadata for reporting
THEMES = {
    "causal_chain":       {"name": "🔗 Causal Chain",          "description": "Tracing fact→conclusion paths through IRAC"},
    "remediation":        {"name": "🔧 Remediation",           "description": "Violation→remedy paths and compliance measures"},
    "citation":           {"name": "📜 Citation & Evidence",    "description": "Quantitative evidence and source precision"},
    "legal_issues":       {"name": "⚖️ Legal Issues",           "description": "Core legal questions and breach allegations"},
    "case_basics":        {"name": "📖 Case Basics",            "description": "Key facts, parties, and issue connections"},
    "key_principles":     {"name": "📌 Key Principles",         "description": "Abstract legal principles from the case"},
    "reasoning":          {"name": "🧩 Reasoning",              "description": "Step-by-step IRAC reasoning chains"},
    "judgment":           {"name": "🧑‍⚖️ Judgment",               "description": "Decision outcomes and reasoning per breach"},
    "cross_case":         {"name": "📚 Cross-Case",             "description": "Comparing across cases via shared legal authorities"},
    "law_interpretation": {"name": "📜 Law Interpretation",     "description": "How specific legal provisions are interpreted and applied"},
    "law_hierarchy":      {"name": "🌳 Law Hierarchy",          "description": "Hierarchical structure of legal provisions and citing cases at each level"},
}
