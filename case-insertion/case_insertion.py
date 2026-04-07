"""Case Insertion System for Legal Case Analysis

Inserts case nodes (6 types: facts, rules, issues, interpretations, applications, conclusions)
from Excel into Neo4j graph and LanceDB.
Links rule nodes to GDPR law nodes using vector search and LLM verification.

Supported Excel format: <case_name>_analysis.xlsx
Required sheets: Facts, Rules, Issue-Spotting, Interpretation, Rule-Application, Rule-Conclusion
"""
import uuid
import pandas as pd
import numpy as np
import lancedb
from typing import List, Dict, Optional, Literal, Tuple
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
from neo4j import GraphDatabase
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from config import *


# ============================================================================
# Data Models
# ============================================================================

NODE_TYPES = Literal[
    "fact", "rule", "issue", "interpretation", "application", "conclusion"
]


class CaseNode(BaseModel):
    """Universal case node model for all 6 node types"""
    model_config = {"arbitrary_types_allowed": True}

    node_id: str = Field(..., description="Original ID from Excel (e.g., F1, R1, IS1, IN1)")
    content: str = Field(..., description="Primary content/description of the node")
    type: NODE_TYPES = Field(..., description="Node type")
    uuid: Optional[str] = Field(None, description="Generated UUID")
    metadata: Dict = Field(default_factory=dict, description="Additional metadata")
    embedding: Optional[np.ndarray] = Field(None, description="Vector embedding")


class RuleLinkDecision(BaseModel):
    """Decision model for linking rules to GDPR nodes"""
    rule_content: str = Field(..., description="Content of the rule node")
    gdpr_node_uuid: Optional[str] = Field(None, description="UUID of matching GDPR node")
    gdpr_node_title: Optional[str] = Field(None, description="Title of matching GDPR node")
    confidence: Literal["high", "medium", "low", "none"] = Field(..., description="Confidence level")
    reasoning: str = Field(..., description="Explanation for the decision")


# ============================================================================
# Helper Functions - Embeddings
# ============================================================================

# Global model cache to avoid reloading
_sbert_model = None


def get_sbert_model():
    """Get or create the sentence transformer model (cached)"""
    global _sbert_model
    if _sbert_model is None:
        _sbert_model = SentenceTransformer(EMBEDDING_MODEL, device=EMBEDDING_DEVICE)
    return _sbert_model


def get_embedding(text: str) -> np.ndarray:
    """Generate embedding for text"""
    model = get_sbert_model()
    text = text or ""
    return model.encode(text, batch_size=16)


def get_embeddings_batch(texts: List[str]) -> List[np.ndarray]:
    """Generate embeddings for a batch of texts (more efficient)"""
    model = get_sbert_model()
    texts = [t or "" for t in texts]
    return model.encode(texts, batch_size=32, show_progress_bar=True)


# ============================================================================
# Helper Functions - Excel Processing
# ============================================================================

def parse_id_list(id_string: str) -> List[str]:
    """Parse comma-separated ID string into list of clean IDs"""
    if pd.isna(id_string) or not id_string:
        return []
    return [id_.strip() for id_ in str(id_string).split(",") if id_.strip()]


def load_case_data(excel_path: str) -> Dict:
    """
    Load case data from Excel file with 6 node types for graph insertion.

    All 6 types are inserted: Facts, Rules, Issues, Interpretations,
    Applications (Rule-Application), Conclusions (Rule-Conclusion).

    Returns:
        Dict with keys: 'facts', 'rules', 'issues', 'interpretations',
                         'applications', 'conclusions', 'edges'
    """
    xls = pd.ExcelFile(excel_path)

    # --- 1. Facts ---
    facts_df = pd.read_excel(xls, "Facts")
    facts = []
    for _, row in facts_df.iterrows():
        facts.append(CaseNode(
            node_id=str(row["ID"]),
            content=str(row["Description"]),
            type="fact",
            metadata={
                "category": str(row.get("Category", "")),
                "is_disputed": str(row.get("Disputed?", "No")),
                "attributed_to": str(row.get("Attributed To", "")),
            }
        ))

    # --- 2. Rules ---
    rules_df = pd.read_excel(xls, "Rules")
    rules = []
    for _, row in rules_df.iterrows():
        rules.append(CaseNode(
            node_id=str(row["ID"]),
            content=str(row["Description"]),
            type="rule",
            metadata={
                "sources": str(row.get("Sources", "")),
                "rule_type": str(row.get("Type", "")),
                "elements": str(row.get("Elements", "")),
            }
        ))

    # --- 3. Issue-Spotting ---
    issues_df = pd.read_excel(xls, "Issue-Spotting")
    issues = []
    for _, row in issues_df.iterrows():
        issues.append(CaseNode(
            node_id=str(row["ID"]),
            content=str(row["Description"]),
            type="issue",
            metadata={
                "quote": str(row.get("Quote", "")),
            }
        ))

    # --- 4. Interpretation ---
    interp_df = pd.read_excel(xls, "Interpretation")
    interpretations = []
    for _, row in interp_df.iterrows():
        interpretations.append(CaseNode(
            node_id=str(row["ID"]),
            content=f"{row.get('Term', '')}: {row.get('Interpretation', '')}",
            type="interpretation",
            metadata={
                "term": str(row.get("Term", "")),
                "interpretation": str(row.get("Interpretation", "")),
                "quote": str(row.get("Quote", "")),
            }
        ))

    # --- Extract Edges (relationships between inserted nodes only) ---
    edges = []

    # Issue-Spotting -> Facts (RAISES_FACT)
    for _, row in issues_df.iterrows():
        issue_id = str(row["ID"])
        for fact_id in parse_id_list(row.get("Related Facts", "")):
            edges.append({"from": issue_id, "to": fact_id, "type": "RAISES_FACT"})
        for rule_id in parse_id_list(row.get("Related Rules", "")):
            edges.append({"from": issue_id, "to": rule_id, "type": "RAISES_RULE"})

    # Interpretation -> Rules (INTERPRETS)
    for _, row in interp_df.iterrows():
        interp_id = str(row["ID"])
        for rule_id in parse_id_list(row.get("Related Rules", "")):
            edges.append({"from": interp_id, "to": rule_id, "type": "INTERPRETS"})

    # --- 5. Rule-Application ---
    applications = []
    try:
        app_df = pd.read_excel(xls, "Rule-Application")
        for _, row in app_df.iterrows():
            ra_id = str(row["ID"])
            element = str(row.get("Element Analyzed", ""))
            reasoning = str(row.get("Reasoning", ""))
            quote = str(row.get("Quote", ""))
            content = f"{element}: {reasoning}" if element and element != "nan" else reasoning
            applications.append(CaseNode(
                node_id=ra_id,
                content=content,
                type="application",
                metadata={
                    "element_analyzed": element,
                    "reasoning": reasoning[:500],
                    "quote": quote if quote != "nan" else "",
                }
            ))

            # RA → R (APPLIES_RULE)
            for rule_id in parse_id_list(row.get("Rule Applied", "")):
                edges.append({"from": ra_id, "to": rule_id, "type": "APPLIES_RULE"})

            # RA → F (USES_FACT)
            for fact_id in parse_id_list(row.get("Facts Used", "")):
                edges.append({"from": ra_id, "to": fact_id, "type": "USES_FACT"})
    except Exception as e:
        print(f"   ⚠ Rule-Application sheet not found or error: {e}")

    # --- 6. Rule-Conclusion ---
    conclusions = []
    try:
        conc_df = pd.read_excel(xls, "Rule-Conclusion")
        for _, row in conc_df.iterrows():
            rc_id = str(row["ID"])
            category = str(row.get("Category", ""))
            conclusion_text = str(row.get("Conclusion", ""))
            quote = str(row.get("Quote", ""))
            content = f"{category}: {conclusion_text}" if category and category != "nan" else conclusion_text
            conclusions.append(CaseNode(
                node_id=rc_id,
                content=content,
                type="conclusion",
                metadata={
                    "category": category,
                    "conclusion": conclusion_text[:500],
                    "quote": quote if quote != "nan" else "",
                }
            ))

            # RC → RA (BASED_ON)
            for ra_id in parse_id_list(row.get("Based On", "")):
                edges.append({"from": rc_id, "to": ra_id, "type": "BASED_ON"})
    except Exception as e:
        print(f"   ⚠ Rule-Conclusion sheet not found or error: {e}")

    return {
        "facts": facts,
        "rules": rules,
        "issues": issues,
        "interpretations": interpretations,
        "applications": applications,
        "conclusions": conclusions,
        "edges": edges,
    }


# ============================================================================
# Helper Functions - GDPR Linking
# ============================================================================

def query_law_nodes(db_path: str, table_name: str, query_text: str, top_k: int = 5) -> List[Dict]:
    """Query law nodes database for matching GDPR articles"""
    db = lancedb.connect(db_path)
    table = db.open_table(table_name)

    query_embedding = get_embedding(query_text)

    results = (
        table.search(query_embedding, vector_column_name="embedding")
             .metric("cosine")
             .limit(top_k)
    )

    results_df = results.to_pandas()

    return [
        {
            "uuid": row["uuid"],
            "title": row["title"],
            "content": row.get("content", ""),
            "type": row.get("type", ""),
            "distance": row.get("_distance", 0),
        }
        for _, row in results_df.iterrows()
    ]


def create_rule_link_chain(openai_api_key: str):
    """Create LangChain for linking rules to GDPR law nodes"""
    llm = ChatOpenAI(
        model_name=OPENAI_MODEL,
        temperature=OPENAI_TEMPERATURE,
        openai_api_key=openai_api_key,
    )

    prompt = ChatPromptTemplate.from_template("""\
You are a legal knowledge linking assistant.

You are given:
1. A rule from a legal case:
{rule_content}

2. Candidate GDPR/law nodes from the knowledge base:
{candidate_nodes}

Task:
- Determine which law node (if any) this rule directly references or is based on.
- Look for explicit mentions of articles (e.g., "Article 46(1) GDPR", "Article 13(1)(f)", "art. 82 LIL").
- If there's a clear match, output the UUID and title of the law node with high confidence.
- If there's a likely match but not explicit, use medium confidence.
- If uncertain, use low confidence.
- If no match, set confidence to "none" and leave UUID/title as null.

Output strictly in JSON matching the RuleLinkDecision schema.

Example output:
{{
    "rule_content": "Article 46(1) GDPR requires appropriate safeguards for data transfers",
    "gdpr_node_uuid": "abc-123-def",
    "gdpr_node_title": "Article 46 - Transfers subject to appropriate safeguards",
    "confidence": "high",
    "reasoning": "Rule explicitly mentions Article 46(1) GDPR and the candidate node is Article 46"
}}
""")

    parser = JsonOutputParser(pydantic_object=RuleLinkDecision)
    chain = prompt | llm | parser

    return chain


def is_gdpr_rule(rule: CaseNode) -> bool:
    """Check if a rule references GDPR based on its sources metadata"""
    sources = rule.metadata.get("sources", "").lower()
    return "gdpr" in sources


def create_new_law_node_data(rule: CaseNode) -> Dict:
    """
    Create a new LawNode dict for non-GDPR rules.
    Extracts the source legislation/case law from the rule's metadata
    and packages it as a LawNode.

    Returns:
        Dict with uuid, title, content, type, references for the new LawNode
    """
    sources_str = rule.metadata.get("sources", "")

    # Build a descriptive title from the sources
    # e.g. "Directive 2002/58/EC art. 5(3), French Data Protection Act art. 82"
    title = f"Non-GDPR Source: {sources_str[:100]}" if sources_str else f"Source for {rule.node_id}"

    # Content combines rule content with source info for searchability
    content = (
        f"Legal source(s): {sources_str}\n\n"
        f"Referenced by rule {rule.node_id}: {rule.content}"
    )

    # Determine type based on common patterns in sources
    sources_lower = sources_str.lower()
    if "directive" in sources_lower:
        node_type = "Directive"
    elif "cjeu" in sources_lower or "echr" in sources_lower:
        node_type = "Case Law"
    elif "french" in sources_lower or "loi" in sources_lower or "decree" in sources_lower:
        node_type = "National Law"
    elif "edpb" in sources_lower or "cnil" in sources_lower:
        node_type = "Guidance"
    else:
        node_type = "Other"

    return {
        "uuid": str(uuid.uuid4()),
        "title": title,
        "content": content,
        "type": node_type,
        "references": "[]",
    }


def insert_new_law_node_neo4j(tx, law_data: Dict):
    """Insert a new LawNode into Neo4j for non-GDPR sources"""
    tx.run(
        """
        MERGE (n:LawNode {uuid: $uuid})
        SET n.title = $title,
            n.content = $content,
            n.type = $type,
            n.references = $references
        """,
        uuid=law_data["uuid"],
        title=law_data["title"],
        content=law_data["content"],
        type=law_data["type"],
        references=law_data["references"],
    )


def insert_new_law_node_lancedb(db_path: str, table_name: str, law_data: Dict):
    """Insert a new LawNode into LanceDB for vector search"""
    db = lancedb.connect(db_path)
    embedding = get_embedding(law_data["content"])

    data_to_insert = [{
        "uuid": law_data["uuid"],
        "title": law_data["title"],
        "content": law_data["content"],
        "type": law_data["type"],
        "embedding": [np.float32(x) for x in embedding],
    }]

    try:
        table = db.open_table(table_name)
        table.add(data_to_insert)
    except Exception:
        db.create_table(table_name, data_to_insert)


def link_rule_to_law(
    rule: CaseNode,
    law_db_path: str,
    law_table: str,
    link_chain,
    top_k: int = 5
) -> Tuple[Optional[str], Optional[Dict]]:
    """
    Link a rule node to a law node.

    - If the rule sources contain 'GDPR': search existing GDPR LawNodes
      via vector search + LLM verification.
    - If not: create a new LawNode for the non-GDPR source.

    Returns:
        Tuple of (law_node_uuid, new_law_data_or_None)
        - For GDPR rules: (matched_uuid, None)
        - For non-GDPR rules: (new_uuid, new_law_data_dict)
        - If no match: (None, None)
    """
    print(f"\n  Linking rule: {rule.node_id}")
    print(f"  Content: {rule.content[:100]}...")
    print(f"  Sources: {rule.metadata.get('sources', 'N/A')}")

    if is_gdpr_rule(rule):
        # --- GDPR rule: search existing LawNodes ---
        print(f"  📋 GDPR source detected → searching existing law nodes...")

        candidates = query_law_nodes(law_db_path, law_table, rule.content, top_k)

        if not candidates:
            print("  ✗ No candidate law nodes found")
            return None, None

        print(f"  Found {len(candidates)} candidate law nodes")

        # Format candidates for LLM
        candidates_str = "\n\n".join([
            f"--- Candidate {i+1} ---\n"
            f"UUID: {c['uuid']}\n"
            f"Title: {c['title']}\n"
            f"Type: {c['type']}\n"
            f"Content: {c['content'][:200]}...\n"
            f"Distance: {c['distance']:.4f}"
            for i, c in enumerate(candidates)
        ])

        # Use LLM to determine best match
        result = link_chain.invoke({
            "rule_content": rule.content,
            "candidate_nodes": candidates_str,
        })

        if result["confidence"] in ["high", "medium"] and result["gdpr_node_uuid"]:
            print(f"  ✓ Linked to existing: {result['gdpr_node_title']}")
            print(f"  ✓ Confidence: {result['confidence']}")
            print(f"  ✓ Reasoning: {result['reasoning']}")
            return result["gdpr_node_uuid"], None
        else:
            print(f"  ✗ No confident match (confidence: {result['confidence']})")
            print(f"  ✗ Reasoning: {result['reasoning']}")
            return None, None
    else:
        # --- Non-GDPR rule: create a new LawNode ---
        print(f"  🆕 Non-GDPR source → creating new LawNode...")
        law_data = create_new_law_node_data(rule)
        print(f"  ✓ Created new LawNode: {law_data['title'][:80]}...")
        print(f"  ✓ Type: {law_data['type']}")
        return law_data["uuid"], law_data


# ============================================================================
# Helper Functions - LanceDB Insertion
# ============================================================================

def insert_case_nodes_to_lancedb(db_path: str, table_name: str, nodes: List[CaseNode]):
    """Insert case nodes with embeddings into LanceDB"""
    if not nodes:
        print(f"  Skipping empty node list for table '{table_name}'")
        return

    db = lancedb.connect(db_path)

    # Batch generate embeddings (more efficient)
    contents = [node.content for node in nodes]
    embeddings = get_embeddings_batch(contents)
    for node, emb in zip(nodes, embeddings):
        node.embedding = emb

    # Prepare data
    data_to_insert = [
        {
            "uuid": node.uuid,
            "node_id": node.node_id,
            "content": node.content,
            "type": node.type,
            "metadata": str(node.metadata),
            "embedding": [np.float32(x) for x in node.embedding],
        }
        for node in nodes
    ]

    # Create or append to table
    try:
        table = db.open_table(table_name)
        table.add(data_to_insert)
        print(f"  Added {len(nodes)} {nodes[0].type} nodes to existing table '{table_name}'")
    except Exception:
        db.create_table(table_name, data_to_insert)
        print(f"  Created table '{table_name}' with {len(nodes)} {nodes[0].type} nodes")


def insert_case_master_to_lancedb(db_path: str, table_name: str, case_name: str,
                                   case_uuid: str, metadata: Dict):
    """
    Insert master case node into LanceDB for vector search.
    Allows the master case node to be discovered during search,
    enabling it as a START node in path-finding strategies.
    """
    db = lancedb.connect(db_path)

    # Build rich content for embedding
    description = metadata.get("description", "")
    parties = metadata.get("parties", "")
    jurisdiction = metadata.get("jurisdiction", "")

    content_parts = [case_name]
    if description:
        content_parts.append(description)
    if parties:
        content_parts.append(f"Parties: {parties}")
    if jurisdiction:
        content_parts.append(f"Jurisdiction: {jurisdiction}")

    content = ". ".join(content_parts)
    embedding = get_embedding(content)

    data_to_insert = [{
        "uuid": case_uuid,
        "node_id": "MASTER",
        "content": content,
        "type": "case_master",
        "metadata": str(metadata),
        "embedding": [np.float32(x) for x in embedding],
    }]

    try:
        table = db.open_table(table_name)
        table.add(data_to_insert)
        print(f"  Added master case node to existing table '{table_name}'")
    except Exception:
        db.create_table(table_name, data_to_insert)
        print(f"  Created table '{table_name}' with master case node")


# ============================================================================
# Helper Functions - Neo4j Insertion
# ============================================================================

def insert_case_master_node(tx, case_name: str, case_uuid: str, metadata: Dict):
    """Insert master case node into Neo4j"""
    tx.run(
        """
        MERGE (c:CaseNode {uuid: $uuid})
        SET c.name = $name,
            c.type = $type,
            c.metadata = $metadata
        """,
        uuid=case_uuid,
        name=case_name,
        type="case_master",
        metadata=str(metadata),
    )


def insert_case_node(tx, node: CaseNode, case_master_uuid: str):
    """Insert case node into Neo4j and link to master"""
    tx.run(
        """
        MERGE (n:CaseNode {uuid: $uuid})
        SET n.node_id = $node_id,
            n.content = $content,
            n.type = $type,
            n.metadata = $metadata
        """,
        uuid=node.uuid,
        node_id=node.node_id,
        content=node.content,
        type=node.type,
        metadata=str(node.metadata),
    )

    # Link to case master
    tx.run(
        """
        MATCH (master:CaseNode {uuid: $master_uuid}),
              (node:CaseNode {uuid: $node_uuid})
        MERGE (master)-[:HAS_NODE]->(node)
        """,
        master_uuid=case_master_uuid,
        node_uuid=node.uuid,
    )


def create_edge(tx, from_uuid: str, to_uuid: str, edge_type: str):
    """Create a typed edge between two CaseNodes"""
    tx.run(
        f"""
        MATCH (from:CaseNode {{uuid: $from_uuid}}),
              (to:CaseNode {{uuid: $to_uuid}})
        MERGE (from)-[:{edge_type}]->(to)
        """,
        from_uuid=from_uuid,
        to_uuid=to_uuid,
    )


def link_rule_to_law_node(tx, rule_uuid: str, law_uuid: str):
    """Create edge from rule node to GDPR law node"""
    tx.run(
        """
        MATCH (rule:CaseNode {uuid: $rule_uuid}),
              (law:LawNode {uuid: $law_uuid})
        MERGE (rule)-[:REFERENCES]->(law)
        """,
        rule_uuid=rule_uuid,
        law_uuid=law_uuid,
    )


# ============================================================================
# Main Workflow
# ============================================================================

def insert_case(excel_path: str, case_name: str):
    """
    Main function to insert case from Excel into Neo4j and LanceDB.

    Inserts 6 node types: Facts, Rules, Issues, Interpretations,
    Applications (Rule-Application), Conclusions (Rule-Conclusion).

    Args:
        excel_path: Path to Excel file (e.g., "google_analysis.xlsx")
        case_name: Display name of the case (e.g., "Google CNIL Cookie Case")
    """
    print("=" * 70)
    print(f"CASE INSERTION: {case_name}")
    print("=" * 70)

    # ---- 1. Load case data ----
    print("\n1. Loading case data from Excel...")
    case_data = load_case_data(excel_path)

    node_types_info = {
        "facts": case_data["facts"],
        "rules": case_data["rules"],
        "issues": case_data["issues"],
        "interpretations": case_data["interpretations"],
        "applications": case_data["applications"],
        "conclusions": case_data["conclusions"],
    }

    for label, nodes in node_types_info.items():
        print(f"   ✓ Loaded {len(nodes)} {label}")
    print(f"   ✓ Loaded {len(case_data['edges'])} edges")

    # ---- 2. Assign UUIDs ----
    print("\n2. Assigning UUIDs...")
    case_master_uuid = str(uuid.uuid4())
    id_to_uuid: Dict[str, str] = {}

    for nodes in node_types_info.values():
        for node in nodes:
            node.uuid = str(uuid.uuid4())
            id_to_uuid[node.node_id] = node.uuid

    print(f"   ✓ Assigned {len(id_to_uuid)} UUIDs (+ 1 master)")

    # ---- 3. Insert into LanceDB ----
    print("\n3. Inserting into LanceDB...")

    lancedb_table_map = {
        "facts": LANCEDB_TABLE_FACTS,
        "rules": LANCEDB_TABLE_RULES,
        "issues": LANCEDB_TABLE_ISSUES,
        "interpretations": LANCEDB_TABLE_INTERPRETATIONS,
        "applications": LANCEDB_TABLE_APPLICATIONS,
        "conclusions": LANCEDB_TABLE_CONCLUSIONS,
    }

    for label, table_name in lancedb_table_map.items():
        insert_case_nodes_to_lancedb(LANCEDB_PATH, table_name, node_types_info[label])

    # Insert master case node
    master_metadata = {
        "source": excel_path,
        "type": "legal_case",
        "description": f"Legal case: {case_name}",
        "node_counts": {label: len(nodes) for label, nodes in node_types_info.items()},
    }
    insert_case_master_to_lancedb(
        LANCEDB_PATH, LANCEDB_TABLE_MASTERS,
        case_name, case_master_uuid, master_metadata,
    )

    # ---- 4. Link rules to law nodes (GDPR match or create new) ----
    print("\n4. Linking rules to law nodes...")
    link_chain = create_rule_link_chain(OPENAI_API_KEY)
    rule_to_law_links: Dict[str, str] = {}  # rule_uuid -> law_uuid
    new_law_nodes: List[Dict] = []  # new LawNode dicts to insert
    gdpr_matched = 0
    new_created = 0

    for rule in case_data["rules"]:
        law_uuid, new_law_data = link_rule_to_law(
            rule, LAW_LANCEDB_PATH, LAW_LANCEDB_TABLE,
            link_chain, TOP_K_MATCHES,
        )
        if law_uuid:
            rule_to_law_links[rule.uuid] = law_uuid
            if new_law_data:
                new_law_nodes.append(new_law_data)
                new_created += 1
            else:
                gdpr_matched += 1

    print(f"\n   ✓ Linked {len(rule_to_law_links)}/{len(case_data['rules'])} rules to law nodes")
    print(f"     - GDPR matched (existing): {gdpr_matched}")
    print(f"     - Non-GDPR (new LawNodes created): {new_created}")

    # ---- 5. Insert into Neo4j ----
    print("\n5. Inserting into Neo4j...")
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    try:
        with driver.session() as session:
            # Create master case node
            session.execute_write(
                insert_case_master_node,
                case_name,
                case_master_uuid,
                master_metadata,
            )
            print(f"   ✓ Created master case node: {case_name}")

            # Insert new (non-GDPR) LawNodes into Neo4j and LanceDB
            if new_law_nodes:
                print(f"\n   Inserting {len(new_law_nodes)} new LawNodes...")
                for law_data in new_law_nodes:
                    session.execute_write(insert_new_law_node_neo4j, law_data)
                    insert_new_law_node_lancedb(
                        LAW_LANCEDB_PATH, LAW_LANCEDB_TABLE, law_data
                    )
                print(f"   ✓ Inserted {len(new_law_nodes)} new LawNodes into Neo4j + LanceDB")

            # Insert all case nodes (all 6 types)
            all_nodes = []
            for nodes in node_types_info.values():
                all_nodes.extend(nodes)

            for node in all_nodes:
                session.execute_write(insert_case_node, node, case_master_uuid)
            print(f"   ✓ Inserted {len(all_nodes)} case nodes")

            # Create edges from the Excel relationships
            edge_count = 0
            skipped_edges = 0
            for edge in case_data["edges"]:
                from_uuid = id_to_uuid.get(edge["from"])
                to_uuid = id_to_uuid.get(edge["to"])
                if from_uuid and to_uuid:
                    session.execute_write(
                        create_edge, from_uuid, to_uuid, edge["type"],
                    )
                    edge_count += 1
                else:
                    skipped_edges += 1

            print(f"   ✓ Created {edge_count} edges")
            if skipped_edges > 0:
                print(f"   ⚠ Skipped {skipped_edges} edges (missing node IDs)")

            # Link rules to law nodes (both GDPR-matched and newly created)
            for rule_uuid, law_uuid in rule_to_law_links.items():
                session.execute_write(link_rule_to_law_node, rule_uuid, law_uuid)

            print(f"   ✓ Created {len(rule_to_law_links)} rule-to-law links (GDPR: {gdpr_matched}, New: {new_created})")

    finally:
        driver.close()

    # ---- Summary ----
    print("\n" + "=" * 70)
    print("CASE INSERTION COMPLETE")
    print("=" * 70)
    print(f"\nSummary:")
    print(f"  - Master case node: {case_name} ({case_master_uuid})")
    for label, nodes in node_types_info.items():
        print(f"  - {label.capitalize()}: {len(nodes)}")
    print(f"  - Total nodes: {sum(len(n) for n in node_types_info.values())}")
    print(f"  - Edges created: {edge_count}")
    print(f"  - Rules linked to law nodes: {len(rule_to_law_links)}")
    print(f"    ↳ GDPR matched: {gdpr_matched}")
    print(f"    ↳ New LawNodes created: {new_created}")


# ============================================================================
# Entry Point
# ============================================================================
# change to tiktok
if __name__ == "__main__":
    import sys

    excel_path = "cases_excel/tiktok-gdpr_analysis.xlsx"
    case_name = "Tiktok GDPR Case"

    # ---- Confirm config before running ----
    print("=" * 70)
    print("CASE INSERTION — Configuration Review")
    print("=" * 70)
    print(f"\n  Case Settings:")
    print(f"    Excel path:       {excel_path}")
    print(f"    Case name:        {case_name}")
    print(f"\n  Database — LanceDB (Case):")
    print(f"    LanceDB path:     {LANCEDB_PATH}")
    print(f"    Table (facts):    {LANCEDB_TABLE_FACTS}")
    print(f"    Table (rules):    {LANCEDB_TABLE_RULES}")
    print(f"    Table (issues):   {LANCEDB_TABLE_ISSUES}")
    print(f"    Table (interp):   {LANCEDB_TABLE_INTERPRETATIONS}")
    print(f"    Table (apps):     {LANCEDB_TABLE_APPLICATIONS}")
    print(f"    Table (concl):    {LANCEDB_TABLE_CONCLUSIONS}")
    print(f"    Table (masters):  {LANCEDB_TABLE_MASTERS}")
    print(f"\n  Database — LanceDB (Law — for rule linking):")
    print(f"    Law LanceDB path: {LAW_LANCEDB_PATH}")
    print(f"    Law LanceDB table:{LAW_LANCEDB_TABLE}")
    print(f"\n  Database — Neo4j:")
    print(f"    Neo4j URI:        {NEO4J_URI}")
    print(f"    Neo4j user:       {NEO4J_USER}")
    print(f"    Neo4j password:   {'*' * len(NEO4J_PASSWORD) if NEO4J_PASSWORD else '(empty)'}")
    print(f"\n  Model Settings:")
    print(f"    OpenAI model:     {OPENAI_MODEL}")
    print(f"    Embedding model:  {EMBEDDING_MODEL}")
    print(f"    OpenAI API key:   {'✓ set' if OPENAI_API_KEY else '✗ NOT SET'}")
    print(f"\n  Search Settings:")
    print(f"    Top-K matches:    {TOP_K_MATCHES}")
    print(f"\n" + "=" * 70)

    confirm = input("\n⚠ Please confirm the above config is correct (y/n): ").strip().lower()
    if confirm != "y":
        print("Aborted. Please update config.py or .env and try again.")
        sys.exit(0)

    insert_case(
        excel_path=excel_path,
        case_name=case_name,
    )
