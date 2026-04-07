"""
Legal GraphRAG Web Platform

Flask server that connects to Neo4j + LanceDB and runs the GraphRAG pipeline.
Provides a web UI for querying the legal knowledge graph and visualizing results.

Usage:
    cd search-visualisation/platform
    python app.py
"""

import os
import sys
import json
import time
import re
import traceback
import threading
import uuid as uuid_lib
import tempfile
import asyncio

# Add parent directory to path so we can import graph_rag
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv

# Load environment variables from project root .env
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
load_dotenv(os.path.join(_PROJECT_ROOT, ".env"))

from graph_rag import LegalGraphRAG, SearchStrategy

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Singleton GraphRAG instance (initialized on first request)
# ---------------------------------------------------------------------------
_rag_instance: LegalGraphRAG = None


def get_rag() -> LegalGraphRAG:
    """Lazy-initialize the GraphRAG system."""
    global _rag_instance
    if _rag_instance is not None:
        return _rag_instance

    neo4j_uri = os.getenv("NEO4J_URI", "neo4j://localhost:7687")
    neo4j_user = os.getenv("NEO4J_USER", "neo4j")
    neo4j_password = os.getenv("NEO4J_PASSWORD", "")
    law_lancedb_path = os.getenv("LAW_LANCEDB_PATH", "db/law_nodes")
    law_lancedb_table = os.getenv("LAW_LANCEDB_TABLE", "law_nodes_gdpr")
    case_lancedb_path = os.getenv("CASE_LANCEDB_PATH", "db/case_nodes")

    case_tables = {
        "facts": os.getenv("CASE_LANCEDB_TABLE_FACTS", "case_nodes_facts"),
        "rules": os.getenv("CASE_LANCEDB_TABLE_RULES", "case_nodes_rules"),
        "issues": os.getenv("CASE_LANCEDB_TABLE_ISSUES", "case_nodes_issues"),
        "interpretations": os.getenv("CASE_LANCEDB_TABLE_INTERPRETATIONS", "case_nodes_interpretations"),
        "applications": os.getenv("CASE_LANCEDB_TABLE_APPLICATIONS", "case_nodes_applications"),
        "conclusions": os.getenv("CASE_LANCEDB_TABLE_CONCLUSIONS", "case_nodes_conclusions"),
        "masters": os.getenv("CASE_LANCEDB_TABLE_MASTERS", "case_nodes_masters"),
    }

    # Resolve relative paths from the project root
    if not os.path.isabs(law_lancedb_path):
        law_lancedb_path = os.path.normpath(os.path.join(_PROJECT_ROOT, law_lancedb_path))
    if not os.path.isabs(case_lancedb_path):
        case_lancedb_path = os.path.normpath(os.path.join(_PROJECT_ROOT, case_lancedb_path))

    print(f"[init] Law LanceDB : {law_lancedb_path}")
    print(f"[init] Case LanceDB: {case_lancedb_path}")

    _rag_instance = LegalGraphRAG(
        neo4j_uri=neo4j_uri,
        neo4j_user=neo4j_user,
        neo4j_password=neo4j_password,
        law_lancedb_path=law_lancedb_path,
        law_lancedb_table=law_lancedb_table,
        case_lancedb_path=case_lancedb_path,
        case_lancedb_tables=case_tables,
        openai_api_key=os.getenv("OPENAI_API_KEY"),
    )
    return _rag_instance


# ---------------------------------------------------------------------------
# Async Upload Job Tracking
# ---------------------------------------------------------------------------
_upload_jobs = {}  # job_id -> { status, progress, message, error }
_upload_lock = threading.Lock()


def _create_job():
    """Create a new upload job and return its ID."""
    job_id = str(uuid_lib.uuid4())[:8]
    with _upload_lock:
        _upload_jobs[job_id] = {
            "status": "pending",
            "progress": 0,
            "message": "Queued...",
            "error": None,
        }
    return job_id


def _update_job(job_id, **kwargs):
    """Update a job's status fields."""
    with _upload_lock:
        if job_id in _upload_jobs:
            _upload_jobs[job_id].update(kwargs)


def _get_job(job_id):
    """Get a copy of a job's status."""
    with _upload_lock:
        return dict(_upload_jobs.get(job_id, {"status": "not_found"}))


# ---------------------------------------------------------------------------
# Upload Routes
# ---------------------------------------------------------------------------

UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)


@app.route("/api/upload/case", methods=["POST"])
def upload_case():
    """
    Upload an Excel file to insert a new case.

    Form data:
        file: .xlsx file
        case_name: display name for the case
    """
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]
    case_name = request.form.get("case_name", "").strip()

    if not file.filename:
        return jsonify({"error": "No file selected"}), 400
    if not case_name:
        return jsonify({"error": "Case name is required"}), 400
    if not file.filename.lower().endswith((".xlsx", ".xls")):
        return jsonify({"error": "File must be an Excel file (.xlsx)"}), 400

    # Save uploaded file
    safe_name = f"case_{uuid_lib.uuid4().hex[:8]}_{file.filename}"
    filepath = os.path.join(UPLOAD_DIR, safe_name)
    file.save(filepath)

    # Create async job
    job_id = _create_job()

    def _run_case_insertion():
        try:
            _update_job(job_id, status="running", progress=10,
                        message="Loading case insertion module...")

            # Import case_insertion module
            # NOTE: We dynamically add case-insertion/ to sys.path so we can import it.
            # Then we monkey-patch its config module with values from our .env,
            # because the web platform's .env is the single source of truth.
            case_insertion_dir = os.path.normpath(
                os.path.join(os.path.dirname(__file__), "..", "..", "case-insertion")
            )
            if case_insertion_dir not in sys.path:
                sys.path.insert(0, case_insertion_dir)

            # Patch the case-insertion config with our .env values
            import config as case_config
            case_config.NEO4J_URI = os.getenv("NEO4J_URI", "neo4j://localhost:7687")
            case_config.NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
            case_config.NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")
            case_config.OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
            case_config.LANCEDB_PATH = os.path.normpath(
                os.path.join(_PROJECT_ROOT,
                             os.getenv("CASE_LANCEDB_PATH", "db/case_nodes"))
            )
            case_config.LAW_LANCEDB_PATH = os.path.normpath(
                os.path.join(_PROJECT_ROOT,
                             os.getenv("LAW_LANCEDB_PATH", "db/law_nodes"))
            )
            case_config.LAW_LANCEDB_TABLE = os.getenv("LAW_LANCEDB_TABLE", "law_nodes_gdpr")

            from case_insertion import insert_case

            _update_job(job_id, progress=20,
                        message=f"Inserting case '{case_name}'... (this may take a few minutes)")

            insert_case(filepath, case_name)

            _update_job(job_id, status="done", progress=100,
                        message=f"Case '{case_name}' inserted successfully!")

            # Invalidate the cached RAG instance so it picks up new data
            global _rag_instance
            _rag_instance = None

        except Exception as exc:
            traceback.print_exc()
            _update_job(job_id, status="error", progress=0,
                        message="Insertion failed", error=str(exc))
        finally:
            # Clean up uploaded file
            try:
                os.remove(filepath)
            except OSError:
                pass

    thread = threading.Thread(target=_run_case_insertion, daemon=True)
    thread.start()

    return jsonify({"job_id": job_id, "message": "Case insertion started"})


@app.route("/api/upload/law", methods=["POST"])
def upload_law():
    """
    Upload a PDF file to insert a new law document.

    Form data:
        file: .pdf file
        document_name: name for the law document (e.g. "GDPR")
        start_page: starting page number (1-indexed, default 1)
        end_page: ending page number (1-indexed, default last page)
    """
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]
    document_name = request.form.get("document_name", "").strip()
    start_page = int(request.form.get("start_page", 1))
    end_page = int(request.form.get("end_page", 0))

    if not file.filename:
        return jsonify({"error": "No file selected"}), 400
    if not document_name:
        return jsonify({"error": "Document name is required"}), 400
    if not file.filename.lower().endswith(".pdf"):
        return jsonify({"error": "File must be a PDF file (.pdf)"}), 400

    # Save uploaded file
    safe_name = f"law_{uuid_lib.uuid4().hex[:8]}_{file.filename}"
    filepath = os.path.join(UPLOAD_DIR, safe_name)
    file.save(filepath)

    # If end_page not specified, detect from PDF
    if end_page <= 0:
        try:
            import fitz
            doc = fitz.open(filepath)
            end_page = len(doc)
            doc.close()
        except Exception:
            end_page = 100  # fallback

    # Create async job
    job_id = _create_job()

    def _run_law_insertion():
        try:
            _update_job(job_id, status="running", progress=10,
                        message="Loading law insertion module...")

            # Import law insertion module
            # NOTE: Same dynamic import pattern as case insertion above.
            # We import the free function `process_chunks` from insertion.py
            # (not the LawNodeInserter class) for backward compatibility.
            law_insertion_dir = os.path.normpath(
                os.path.join(os.path.dirname(__file__), "..", "..", "law-insertion")
            )
            if law_insertion_dir not in sys.path:
                sys.path.insert(0, law_insertion_dir)

            from core.pdf_parser import extract_text_and_chunk
            from insertion import process_chunks

            # Resolve paths
            law_lancedb_path = os.path.normpath(
                os.path.join(_PROJECT_ROOT,
                             os.getenv("LAW_LANCEDB_PATH", "db/law_nodes"))
            )
            law_lancedb_table = os.getenv("LAW_LANCEDB_TABLE", "law_nodes_gdpr")
            neo4j_uri = os.getenv("NEO4J_URI", "neo4j://localhost:7687")
            neo4j_user = os.getenv("NEO4J_USER", "neo4j")
            neo4j_password = os.getenv("NEO4J_PASSWORD", "")
            openai_api_key = os.getenv("OPENAI_API_KEY", "")

            _update_job(job_id, progress=20,
                        message=f"Extracting text from PDF (pages {start_page}-{end_page})...")

            chunks = extract_text_and_chunk(filepath, start_page, end_page)

            _update_job(job_id, progress=30,
                        message=f"Processing {len(chunks)} chunks... (this may take 5-15 minutes)")

            process_chunks(
                chunks,
                openai_api_key,
                law_lancedb_path,
                law_lancedb_table,
                neo4j_uri,
                neo4j_user,
                neo4j_password,
                document_name,
            )

            _update_job(job_id, status="done", progress=100,
                        message=f"Law document '{document_name}' inserted successfully!")

            # Invalidate the cached RAG instance
            global _rag_instance
            _rag_instance = None

        except Exception as exc:
            traceback.print_exc()
            _update_job(job_id, status="error", progress=0,
                        message="Insertion failed", error=str(exc))
        finally:
            try:
                os.remove(filepath)
            except OSError:
                pass

    thread = threading.Thread(target=_run_law_insertion, daemon=True)
    thread.start()

    return jsonify({"job_id": job_id, "message": "Law insertion started"})


@app.route("/api/upload/status/<job_id>", methods=["GET"])
def upload_status(job_id):
    """Poll the status of an upload job."""
    return jsonify(_get_job(job_id))


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    """Serve the main UI."""
    return render_template("index.html")


@app.route("/api/strategies", methods=["GET"])
def strategies():
    """Return the list of available search strategies."""
    return jsonify([
        {"value": s.value, "label": s.value.replace("_", " ").title()}
        for s in SearchStrategy
        if s != SearchStrategy.BASIC
    ])


@app.route("/api/query", methods=["POST"])
def run_query():
    """
    Run a GraphRAG query.

    Request JSON:
        { "query": "...", "strategy": "issue_hub", "top_paths": 3 }

    Response JSON:
        {
          "llm_response": "...",
          "nodes": [ { uuid, title, content, type, label }, ... ],
          "edges": [ { source, target, relationship }, ... ],
          "paths": [ ... ],
          "stats": { ... },
          "elapsed_s": 3.21
        }
    """
    data = request.get_json(force=True)
    user_query = data.get("query", "").strip()
    strategy_str = data.get("strategy", "issue_hub")
    top_paths = int(data.get("top_paths", 1))

    if not user_query:
        return jsonify({"error": "Query cannot be empty."}), 400

    # Resolve strategy enum
    try:
        strategy = SearchStrategy(strategy_str)
    except ValueError:
        return jsonify({"error": f"Unknown strategy: {strategy_str}"}), 400

    try:
        rag = get_rag()
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"error": f"Failed to initialize GraphRAG: {exc}"}), 500

    t0 = time.time()
    try:
        result = rag.query(
            user_query=user_query,
            top_paths=top_paths,
            strategy=strategy,
            include_reasoning_chains=True,
        )
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"error": f"Query failed: {exc}"}), 500

    elapsed = round(time.time() - t0, 2)

    # Build node list
    nodes = []
    seen_uuids = set()
    for n in result.relevant_nodes:
        if n.uuid not in seen_uuids:
            seen_uuids.add(n.uuid)
            nodes.append({
                "uuid": n.uuid,
                "title": n.title,
                "content": n.content[:500],  # truncate for frontend
                "type": n.node_type,
                "label": n.label,
            })

    # Build edges from reasoning chains + exploration paths
    edges = []
    edge_set = set()

    # From reasoning chain paths
    for path in result.graph_paths:
        for i in range(len(path.nodes) - 1):
            src = path.nodes[i].uuid
            tgt = path.nodes[i + 1].uuid
            rel = path.relationships[i] if i < len(path.relationships) else "RELATED"
            # Handle relationship that is a dict (new format)
            if isinstance(rel, dict):
                rel = rel.get("type", "RELATED")
            key = (src, tgt, rel)
            if key not in edge_set:
                edge_set.add(key)
                edges.append({"source": src, "target": tgt, "relationship": rel})

    # From exploration_log (path dicts from advanced strategies)
    exp_log = result.exploration_log
    if exp_log and isinstance(exp_log, list):
        # Check if exploration_stats has path-based data
        exp_stats = result.exploration_stats
        if isinstance(exp_stats, dict):
            # For path-based strategies, try to get edges from the raw stats
            pass  # edges already extracted from graph_paths above

    # Also try to extract edges from Neo4j directly for the retrieved nodes
    if nodes and len(edges) < len(nodes):
        try:
            _extract_edges_from_neo4j(rag, nodes, edges, edge_set)
        except Exception:
            pass  # Non-critical; graph will still show disconnected nodes

    # Ensure ALL context nodes appear in the graph by finding missing edges.
    # Step 1: Identify which nodes are currently isolated (no edges).
    # Step 2: Query Neo4j for ANY edge connecting isolated nodes to connected ones.
    # Step 3: If still isolated, connect them to their case_master via CONTEXT_OF.
    try:
        _connect_isolated_nodes(rag, nodes, edges, edge_set)
    except Exception:
        traceback.print_exc()  # Non-critical

    # For strategies that benefit from showing case_master nodes in the graph,
    # add case_master nodes + HAS_NODE edges for ALL CaseNodes (not just isolated).
    STRATEGIES_WITH_CASE_MASTERS = {
        "find_similar_cases", "find_from_law", "law_tree_explorer"
    }
    if result.strategy_used in STRATEGIES_WITH_CASE_MASTERS:
        try:
            _add_case_masters_for_all(rag, nodes, edges, edge_set)
        except Exception:
            traceback.print_exc()  # Non-critical

    # Annotate CaseNodes with their case_master name.
    # Runs AFTER _connect_isolated_nodes so that newly added nodes also get
    # their case_name (e.g. "TikTok GDPR Case").
    try:
        _annotate_case_names(rag, nodes)
    except Exception:
        traceback.print_exc()  # Print error so we can debug

    # Build the "Exact Paths" data for the frontend tab.
    # For advanced strategies we send both the aggregated summary string
    # AND the path_details so the frontend can render an expanded mini-graph.
    exact_paths = []
    if result.raw_paths:
        for p in result.raw_paths:
            exact_paths.append({
                "path_string": p.get("path_string", ""),
                "path_details": p.get("path_details", []),
            })
    else:
        # Fallback: parse exploration_path into string-only entries
        ep = (result.exploration_path or "").strip()
        if ep and ep != "No nodes explored":
            for line in ep.split("\n"):
                line = line.strip()
                if line:
                    exact_paths.append({"path_string": line, "path_details": []})

    # Normalize edge directions so the frontend always shows the true
    # Neo4j direction (e.g. issue→fact, never fact→issue).
    _normalize_edge_directions(nodes, edges)

    # Extract node contents for LLM-as-judge evaluation (IRAC nodes only)
    irac_pattern = re.compile(r'^(IS|IN|RA|RC|RR|F|R)\d+')
    contexts_for_judge = []
    for n in result.relevant_nodes:
        if n.title and irac_pattern.match(n.title) and n.content:
            contexts_for_judge.append(n.content)

    return jsonify({
        "llm_response": result.llm_response,
        "nodes": nodes,
        "edges": edges,
        "paths": exact_paths,
        "stats": result.exploration_stats,
        "strategy_used": result.strategy_used,
        "elapsed_s": elapsed,
        "contexts_for_judge": contexts_for_judge,
    })


def _annotate_case_names(rag, nodes):
    """
    For each CaseNode in *nodes*, look up its case_master via HAS_NODE
    and set node["case_name"] so the frontend can display it.
    Also handles case_master nodes themselves (they use their own name).
    """
    case_uuids = [n["uuid"] for n in nodes if n.get("label") == "CaseNode"]
    if not case_uuids:
        print(f"[annotate] No CaseNode nodes found. Labels: {set(n.get('label') for n in nodes)}")
        return

    print(f"[annotate] Annotating {len(case_uuids)} CaseNodes out of {len(nodes)} total nodes")

    uuid_to_case = {}

    with rag.driver.session() as session:
        # For regular CaseNodes: find their case_master via HAS_NODE
        result = session.run(
            """
            MATCH (master:CaseNode {type: 'case_master'})-[:HAS_NODE]->(n:CaseNode)
            WHERE n.uuid IN $uuids
            RETURN n.uuid AS uuid, master.name AS case_name
            """,
            uuids=case_uuids,
        )
        for rec in result:
            uuid_to_case[rec["uuid"]] = rec["case_name"]

        # For case_master nodes themselves: use their own name
        master_uuids = [n["uuid"] for n in nodes
                        if n.get("type") == "case_master" and n["uuid"] not in uuid_to_case]
        if master_uuids:
            result = session.run(
                """
                MATCH (m:CaseNode {type: 'case_master'})
                WHERE m.uuid IN $uuids
                RETURN m.uuid AS uuid, m.name AS case_name
                """,
                uuids=master_uuids,
            )
            for rec in result:
                uuid_to_case[rec["uuid"]] = rec["case_name"]

    print(f"[annotate] Found case_name for {len(uuid_to_case)}/{len(case_uuids)} nodes")
    missing = [u for u in case_uuids if u not in uuid_to_case]
    if missing:
        print(f"[annotate] Missing case_name for UUIDs: {missing}")

    for node in nodes:
        if node.get("label") == "CaseNode":
            node["case_name"] = uuid_to_case.get(node["uuid"], "")


def _connect_isolated_nodes(rag, nodes, edges, edge_set):
    """
    Ensure every node in the list has at least one edge so it appears in the
    graph visualization.  Three-pass approach:

    Pass 1 — Find real Neo4j edges between isolated nodes and connected nodes.
    Pass 2 — For still-isolated CaseNodes, find their case_master and add a
             virtual CONTEXT_OF edge.  Also add the case_master node if needed.
    Pass 3 — For any remaining orphans, connect them to the nearest node of
             the same case via a CONTEXT_OF edge.
    """
    if not nodes:
        return

    all_uuids = [n["uuid"] for n in nodes]

    def _connected_uuids():
        s = set()
        for e in edges:
            s.add(e["source"])
            s.add(e["target"])
        return s

    # --- Pass 1: find real edges for isolated nodes ---
    connected = _connected_uuids()
    isolated_uuids = [u for u in all_uuids if u not in connected]

    if isolated_uuids:
        with rag.driver.session() as session:
            # Find ANY edge between an isolated node and a connected node
            result = session.run(
                """
                MATCH (a)-[r]->(b)
                WHERE a.uuid IN $isolated AND b.uuid IN $all
                  AND type(r) IN ['RAISES_FACT','RAISES_RULE','INTERPRETS',
                                  'APPLIES_RULE','USES_FACT','BASED_ON','REFERENCES',
                                  'HAS_NODE','HAS_CHILD']
                RETURN a.uuid AS src, b.uuid AS tgt, type(r) AS rel
                LIMIT 300
                """,
                isolated=isolated_uuids,
                all=all_uuids,
            )
            for rec in result:
                key = (rec["src"], rec["tgt"], rec["rel"])
                if key not in edge_set:
                    edge_set.add(key)
                    edges.append({"source": rec["src"], "target": rec["tgt"],
                                  "relationship": rec["rel"]})

            # Also check reverse direction
            result = session.run(
                """
                MATCH (a)-[r]->(b)
                WHERE b.uuid IN $isolated AND a.uuid IN $all
                  AND type(r) IN ['RAISES_FACT','RAISES_RULE','INTERPRETS',
                                  'APPLIES_RULE','USES_FACT','BASED_ON','REFERENCES',
                                  'HAS_NODE','HAS_CHILD']
                RETURN a.uuid AS src, b.uuid AS tgt, type(r) AS rel
                LIMIT 300
                """,
                isolated=isolated_uuids,
                all=all_uuids,
            )
            for rec in result:
                key = (rec["src"], rec["tgt"], rec["rel"])
                if key not in edge_set:
                    edge_set.add(key)
                    edges.append({"source": rec["src"], "target": rec["tgt"],
                                  "relationship": rec["rel"]})

    # --- Pass 2: connect still-isolated CaseNodes to their case_master ---
    connected = _connected_uuids()
    still_isolated = [u for u in all_uuids if u not in connected]

    if still_isolated:
        seen_node_uuids = {n["uuid"] for n in nodes}
        with rag.driver.session() as session:
            result = session.run(
                """
                MATCH (master:CaseNode {type: 'case_master'})-[:HAS_NODE]->(n:CaseNode)
                WHERE n.uuid IN $uuids
                RETURN n.uuid AS node_uuid, master.uuid AS master_uuid,
                       master.name AS master_name, master.type AS master_type
                """,
                uuids=still_isolated,
            )
            for rec in result:
                master_uuid = rec["master_uuid"]
                node_uuid = rec["node_uuid"]

                # Add the case_master node if not already present
                if master_uuid not in seen_node_uuids:
                    seen_node_uuids.add(master_uuid)
                    nodes.append({
                        "uuid": master_uuid,
                        "title": rec["master_name"] or "Case",
                        "content": "",
                        "type": "case_master",
                        "label": "CaseNode",
                    })

                key = (master_uuid, node_uuid, "CONTEXT_OF")
                if key not in edge_set:
                    edge_set.add(key)
                    edges.append({"source": master_uuid, "target": node_uuid,
                                  "relationship": "CONTEXT_OF"})

    # --- Pass 3: remaining orphans → connect to their case_master ---
    connected = _connected_uuids()
    final_orphans = [u for u in all_uuids if u not in connected]
    if final_orphans:
        seen_node_uuids = {n["uuid"] for n in nodes}
        with rag.driver.session() as session:
            # Query case_master for each orphan (covers CaseNodes not found in Pass 2)
            result = session.run(
                """
                MATCH (master:CaseNode {type: 'case_master'})-[:HAS_NODE]->(n)
                WHERE n.uuid IN $uuids
                RETURN n.uuid AS node_uuid, master.uuid AS master_uuid,
                       master.name AS master_name
                """,
                uuids=final_orphans,
            )
            for rec in result:
                master_uuid = rec["master_uuid"]
                node_uuid = rec["node_uuid"]

                # Add the case_master node if not already present
                if master_uuid not in seen_node_uuids:
                    seen_node_uuids.add(master_uuid)
                    nodes.append({
                        "uuid": master_uuid,
                        "title": rec["master_name"] or "Case",
                        "content": "",
                        "type": "case_master",
                        "label": "CaseNode",
                    })

                key = (master_uuid, node_uuid, "CONTEXT_OF")
                if key not in edge_set:
                    edge_set.add(key)
                    edges.append({"source": master_uuid, "target": node_uuid,
                                  "relationship": "CONTEXT_OF"})

    # --- Pass 4: add case_master ONLY for truly isolated nodes ---
    # Only show case_master hexagon for nodes that still have zero edges.
    # Nodes already connected via solid IRAC edges don't need a case_master.

    all_uuids = [n["uuid"] for n in nodes]
    connected = _connected_uuids()
    isolated_case_uuids = [u for u in all_uuids
                           if u not in connected
                           and {n["uuid"]: n for n in nodes}.get(u, {}).get("label") == "CaseNode"
                           and {n["uuid"]: n for n in nodes}.get(u, {}).get("type") != "case_master"]

    print(f"[Pass4] Total nodes: {len(nodes)}, edges: {len(edges)}, "
          f"isolated CaseNodes needing case_master: {len(isolated_case_uuids)}")

    if isolated_case_uuids:
        seen_node_uuids = {n["uuid"] for n in nodes}

        with rag.driver.session() as session:
            result = session.run(
                """
                MATCH (master:CaseNode {type: 'case_master'})-[:HAS_NODE]->(n:CaseNode)
                WHERE n.uuid IN $uuids
                RETURN n.uuid AS node_uuid, master.uuid AS master_uuid,
                       master.name AS master_name
                """,
                uuids=isolated_case_uuids,
            )

            for rec in result:
                master_uuid = rec["master_uuid"]
                node_uuid = rec["node_uuid"]

                # Add the case_master node if not already present
                if master_uuid not in seen_node_uuids:
                    seen_node_uuids.add(master_uuid)
                    nodes.append({
                        "uuid": master_uuid,
                        "title": rec["master_name"] or "Case",
                        "content": "",
                        "type": "case_master",
                        "label": "CaseNode",
                    })
                    print(f"[Pass4]   -> Added case_master node {master_uuid[:8]}")

                key = (master_uuid, node_uuid, "HAS_NODE")
                if key not in edge_set:
                    edge_set.add(key)
                    edges.append({"source": master_uuid, "target": node_uuid,
                                  "relationship": "HAS_NODE"})
                    print(f"[Pass4]   -> Added HAS_NODE edge to isolated node {node_uuid[:8]}")
    else:
        print("[Pass4] No isolated CaseNodes — skipping case_master addition")

    # Handle peripheral LawNodes — connect to a CaseNode that REFERENCES them
    uuid_to_node = {n["uuid"]: n for n in nodes}
    connected_for_law = _connected_uuids()
    peripheral_law = [u for u in all_uuids
                      if u not in connected_for_law
                      and uuid_to_node.get(u, {}).get("label") == "LawNode"]
    if peripheral_law:
        with rag.driver.session() as session:
            result = session.run(
                """
                MATCH (c:CaseNode)-[:REFERENCES]->(law:LawNode)
                WHERE law.uuid IN $law_uuids AND c.uuid IN $all_uuids
                RETURN law.uuid AS law_uuid, c.uuid AS case_uuid
                """,
                law_uuids=peripheral_law,
                all_uuids=all_uuids,
            )
            for rec in result:
                key = (rec["case_uuid"], rec["law_uuid"], "REFERENCES")
                if key not in edge_set:
                    edge_set.add(key)
                    edges.append({"source": rec["case_uuid"],
                                  "target": rec["law_uuid"],
                                  "relationship": "REFERENCES"})


def _add_case_masters_for_all(rag, nodes, edges, edge_set):
    """
    Add case_master nodes and HAS_NODE edges for ALL CaseNodes in the graph.

    Unlike _connect_isolated_nodes (which only handles orphans), this ensures
    every CaseNode is visually grouped under its case_master hexagon.
    Used by strategies like find_similar_cases, find_from_law, law_tree_explorer.
    """
    case_uuids = [
        n["uuid"] for n in nodes
        if n.get("label") == "CaseNode" and n.get("type") != "case_master"
    ]
    if not case_uuids:
        return

    seen_node_uuids = {n["uuid"] for n in nodes}

    with rag.driver.session() as session:
        result = session.run(
            """
            MATCH (master:CaseNode {type: 'case_master'})-[:HAS_NODE]->(n:CaseNode)
            WHERE n.uuid IN $uuids
            RETURN n.uuid AS node_uuid, master.uuid AS master_uuid,
                   master.name AS master_name
            """,
            uuids=case_uuids,
        )

        masters_added = set()
        edges_added = 0
        for rec in result:
            master_uuid = rec["master_uuid"]
            node_uuid = rec["node_uuid"]

            # Add the case_master node if not already present
            if master_uuid not in seen_node_uuids:
                seen_node_uuids.add(master_uuid)
                nodes.append({
                    "uuid": master_uuid,
                    "title": rec["master_name"] or "Case",
                    "content": "",
                    "type": "case_master",
                    "label": "CaseNode",
                })
                masters_added.add(master_uuid)

            # Add HAS_NODE edge (case_master → node)
            key = (master_uuid, node_uuid, "HAS_NODE")
            if key not in edge_set:
                edge_set.add(key)
                edges.append({
                    "source": master_uuid,
                    "target": node_uuid,
                    "relationship": "HAS_NODE",
                })
                edges_added += 1

    print(f"[case_masters] Added {len(masters_added)} case_master node(s), "
          f"{edges_added} HAS_NODE edge(s) for {len(case_uuids)} CaseNodes")


# ---------------------------------------------------------------------------
# Canonical relationship directions (source_type → target_type)
# Used to correct edges that were traversed backwards by undirected queries.
# ---------------------------------------------------------------------------
_REL_CANONICAL_DIR = {
    "RAISES_FACT":  {"source": "issue",          "target": "fact"},
    "RAISES_RULE":  {"source": "issue",          "target": "rule"},
    "INTERPRETS":   {"source": "interpretation", "target": "rule"},
    "REFERENCES":   {"source": "rule",           "target": None},       # target is LawNode (any type)
    "APPLIES_RULE": {"source": "application",     "target": "rule"},
    "USES_FACT":    {"source": "application",     "target": "fact"},
    "BASED_ON":     {"source": "conclusion",      "target": "application"},
    "HAS_NODE":     {"source": "case_master",     "target": None},
    "HAS_CHILD":    {"source": None,              "target": None},       # LawNode hierarchy, handled by label
    "CONTEXT_OF":   {"source": "case_master",     "target": None},
}


def _normalize_edge_directions(nodes, edges):
    """
    Fix edge directions so they always match the true Neo4j direction.

    When allShortestPaths traverses an edge backwards (e.g. fact←issue via
    RAISES_FACT), the serialized edge incorrectly shows fact→issue.  This
    function flips such edges using the canonical direction map above.
    """
    uuid_to_type = {n["uuid"]: n.get("type", "") for n in nodes}
    uuid_to_label = {n["uuid"]: n.get("label", "") for n in nodes}

    for edge in edges:
        rel = edge["relationship"]
        canon = _REL_CANONICAL_DIR.get(rel)
        if not canon:
            continue  # unknown relationship — leave as-is

        src_type = uuid_to_type.get(edge["source"], "")
        tgt_type = uuid_to_type.get(edge["target"], "")
        expected_src = canon["source"]
        expected_tgt = canon["target"]

        needs_flip = False

        # Check if source matches expected source type
        if expected_src and src_type != expected_src:
            # Maybe it's flipped — check if target is the expected source
            if tgt_type == expected_src:
                needs_flip = True

        # Double-check with target type if available
        if not needs_flip and expected_tgt and tgt_type != expected_tgt:
            if src_type == expected_tgt:
                needs_flip = True

        # Special case: REFERENCES (rule → LawNode)
        if rel == "REFERENCES" and not needs_flip:
            src_label = uuid_to_label.get(edge["source"], "")
            tgt_label = uuid_to_label.get(edge["target"], "")
            # If source is LawNode and target is CaseNode, flip
            if src_label == "LawNode" and tgt_label == "CaseNode":
                needs_flip = True

        # Special case: HAS_CHILD (parent LawNode → child LawNode)
        # Can't determine direction from type alone; skip.

        if needs_flip:
            edge["source"], edge["target"] = edge["target"], edge["source"]

    # Deduplicate after flipping (a flipped edge might now match an existing one)
    seen = set()
    deduped = []
    for edge in edges:
        key = (edge["source"], edge["target"], edge["relationship"])
        if key not in seen:
            seen.add(key)
            deduped.append(edge)
    edges[:] = deduped


def _extract_edges_from_neo4j(rag, nodes, edges, edge_set):
    """
    Query Neo4j for edges between the retrieved nodes so the graph
    visualization is connected even when reasoning chains are sparse.
    """
    uuids = [n["uuid"] for n in nodes]
    if not uuids:
        return

    with rag.driver.session() as session:
        # Edges between CaseNodes
        result = session.run(
            """
            MATCH (a:CaseNode)-[r]->(b:CaseNode)
            WHERE a.uuid IN $uuids AND b.uuid IN $uuids
              AND type(r) IN ['RAISES_FACT','RAISES_RULE','INTERPRETS','APPLIES_RULE','USES_FACT','BASED_ON']
            RETURN a.uuid AS src, b.uuid AS tgt, type(r) AS rel
            LIMIT 200
            """,
            uuids=uuids,
        )
        for rec in result:
            key = (rec["src"], rec["tgt"], rec["rel"])
            if key not in edge_set:
                edge_set.add(key)
                edges.append({
                    "source": rec["src"],
                    "target": rec["tgt"],
                    "relationship": rec["rel"],
                })

        # Edges from CaseNode to LawNode (REFERENCES)
        result = session.run(
            """
            MATCH (a:CaseNode)-[r:REFERENCES]->(b:LawNode)
            WHERE a.uuid IN $uuids AND b.uuid IN $uuids
            RETURN a.uuid AS src, b.uuid AS tgt, type(r) AS rel
            LIMIT 100
            """,
            uuids=uuids,
        )
        for rec in result:
            key = (rec["src"], rec["tgt"], rec["rel"])
            if key not in edge_set:
                edge_set.add(key)
                edges.append({
                    "source": rec["src"],
                    "target": rec["tgt"],
                    "relationship": rec["rel"],
                })

        # Edges between LawNodes (HAS_CHILD hierarchy)
        result = session.run(
            """
            MATCH (a:LawNode)-[r:HAS_CHILD]->(b:LawNode)
            WHERE a.uuid IN $uuids AND b.uuid IN $uuids
            RETURN a.uuid AS src, b.uuid AS tgt, type(r) AS rel
            LIMIT 100
            """,
            uuids=uuids,
        )
        for rec in result:
            key = (rec["src"], rec["tgt"], rec["rel"])
            if key not in edge_set:
                edge_set.add(key)
                edges.append({
                    "source": rec["src"],
                    "target": rec["tgt"],
                    "relationship": rec["rel"],
                })


# ---------------------------------------------------------------------------
# LLM-as-Judge Evaluation (async background task)
# ---------------------------------------------------------------------------
_judge_jobs = {}  # job_id -> { status, progress, message, ragas, deepeval, error, _cancelled }
_judge_lock = threading.Lock()
_active_judge_job_id = None  # Track the currently active judge job


def _create_judge_job():
    global _active_judge_job_id
    job_id = str(uuid_lib.uuid4())[:8]
    with _judge_lock:
        # Cancel any previously active job
        if _active_judge_job_id and _active_judge_job_id in _judge_jobs:
            prev = _judge_jobs[_active_judge_job_id]
            if prev["status"] == "running":
                prev["status"] = "cancelled"
                prev["_cancelled"] = True
                prev["message"] = "Cancelled (new evaluation started)"
                print(f"[llm-judge] Cancelled previous job {_active_judge_job_id}")
        _judge_jobs[job_id] = {
            "status": "running",
            "progress": 0,
            "message": "Starting evaluation...",
            "ragas": None,
            "deepeval": None,
            "error": None,
            "_cancelled": False,
        }
        _active_judge_job_id = job_id
    return job_id


def _cancel_judge_job(job_id=None):
    """Cancel a specific job or the currently active job."""
    global _active_judge_job_id
    with _judge_lock:
        target = job_id or _active_judge_job_id
        if target and target in _judge_jobs:
            job = _judge_jobs[target]
            if job["status"] == "running":
                job["status"] = "cancelled"
                job["_cancelled"] = True
                job["message"] = "Cancelled"
                print(f"[llm-judge] Cancelled job {target}")
        if target == _active_judge_job_id:
            _active_judge_job_id = None


def _is_judge_cancelled(job_id):
    """Check if a judge job has been cancelled."""
    with _judge_lock:
        job = _judge_jobs.get(job_id)
        return job.get("_cancelled", False) if job else True


def _update_judge_job(job_id, **kwargs):
    with _judge_lock:
        if job_id in _judge_jobs:
            # Don't update cancelled jobs (except to mark them cancelled)
            if _judge_jobs[job_id].get("_cancelled") and kwargs.get("status") != "cancelled":
                return
            _judge_jobs[job_id].update(kwargs)


def _get_judge_job(job_id):
    with _judge_lock:
        job = _judge_jobs.get(job_id, {"status": "not_found"})
        # Return a clean copy without internal fields
        result = dict(job)
        result.pop("_cancelled", None)
        return result


# Lazy-load evaluation libraries (they are heavy)
_ragas_loaded = False
_deepeval_loaded = False


def _try_load_ragas():
    global _ragas_loaded
    try:
        from ragas import SingleTurnSample  # noqa: F401
        from ragas.metrics import Faithfulness  # noqa: F401
        from ragas.llms import LangchainLLMWrapper  # noqa: F401
        from langchain_openai import ChatOpenAI  # noqa: F401
        _ragas_loaded = True
    except ImportError:
        _ragas_loaded = False
    return _ragas_loaded


def _try_load_deepeval():
    global _deepeval_loaded
    try:
        from deepeval.metrics import FaithfulnessMetric  # noqa: F401
        from deepeval.test_case import LLMTestCase  # noqa: F401
        _deepeval_loaded = True
    except ImportError:
        _deepeval_loaded = False
    return _deepeval_loaded


def _prepare_contexts_for_judge(contexts, max_chunks=15):
    """Deduplicate and limit contexts for the judge LLM."""
    if not contexts:
        return ["No context available."]
    unique = []
    sorted_by_len = sorted(contexts, key=len, reverse=True)
    for ctx in sorted_by_len:
        ctx_stripped = ctx.strip()
        if not ctx_stripped:
            continue
        is_dup = False
        for existing in unique:
            if ctx_stripped in existing or existing in ctx_stripped:
                is_dup = True
                break
        if not is_dup:
            unique.append(ctx_stripped)
    unique.sort(key=len, reverse=True)
    selected = unique[:max_chunks]
    merged = []
    buffer = ""
    for ctx in selected:
        if len(ctx) < 100:
            buffer += " " + ctx
        else:
            if buffer:
                merged.append(buffer.strip())
                buffer = ""
            merged.append(ctx)
    if buffer:
        if merged:
            merged[-1] += " " + buffer.strip()
        else:
            merged.append(buffer.strip())
    return merged if merged else ["No context available."]


def _run_judge_evaluation(job_id, question, answer, contexts, strategy):
    """Run RAGAS and DeepEval faithfulness evaluation in a background thread."""
    ragas_score = None
    deepeval_score = None

    prepared = _prepare_contexts_for_judge(contexts)

    # Check cancellation before starting
    if _is_judge_cancelled(job_id):
        print(f"[llm-judge] Job {job_id} cancelled before start")
        return

    # --- RAGAS ---
    if _try_load_ragas():
        try:
            if _is_judge_cancelled(job_id):
                print(f"[llm-judge] Job {job_id} cancelled before RAGAS")
                return
            _update_judge_job(job_id, progress=20, message="Running RAGAS faithfulness...")
            from ragas import SingleTurnSample
            from ragas.metrics import Faithfulness
            from ragas.llms import LangchainLLMWrapper
            from langchain_openai import ChatOpenAI

            evaluator_llm = LangchainLLMWrapper(
                ChatOpenAI(model="gpt-4o-mini", temperature=0)
            )
            metric = Faithfulness(llm=evaluator_llm)

            sample = SingleTurnSample(
                user_input=question,
                response=answer,
                retrieved_contexts=prepared,
            )
            ragas_score = float(asyncio.run(metric.single_turn_ascore(sample)))
            print(f"[llm-judge] RAGAS faithfulness: {ragas_score:.4f}")
        except Exception as e:
            print(f"[llm-judge] RAGAS error: {e}")
            traceback.print_exc()
    else:
        print("[llm-judge] RAGAS not installed, skipping")

    # Check cancellation between RAGAS and DeepEval
    if _is_judge_cancelled(job_id):
        print(f"[llm-judge] Job {job_id} cancelled after RAGAS")
        return

    # --- DeepEval ---
    if _try_load_deepeval():
        try:
            if _is_judge_cancelled(job_id):
                print(f"[llm-judge] Job {job_id} cancelled before DeepEval")
                return
            _update_judge_job(job_id, progress=60, message="Running DeepEval faithfulness...")
            from deepeval.metrics import FaithfulnessMetric
            from deepeval.test_case import LLMTestCase

            metric = FaithfulnessMetric(
                threshold=0.5,
                model="gpt-4o-mini",
                include_reason=True,
            )
            test_case = LLMTestCase(
                input=question,
                actual_output=answer,
                retrieval_context=prepared,
            )
            metric.measure(test_case)
            deepeval_score = float(metric.score)
            print(f"[llm-judge] DeepEval faithfulness: {deepeval_score:.4f}")
        except Exception as e:
            print(f"[llm-judge] DeepEval error: {e}")
            traceback.print_exc()
    else:
        print("[llm-judge] DeepEval not installed, skipping")

    # Final cancellation check before writing results
    if _is_judge_cancelled(job_id):
        print(f"[llm-judge] Job {job_id} cancelled before writing results")
        return

    if ragas_score is None and deepeval_score is None:
        _update_judge_job(
            job_id, status="error", progress=100,
            message="Neither RAGAS nor DeepEval is installed.",
            error="Install ragas and/or deepeval to enable LLM-as-judge evaluation.",
        )
    else:
        _update_judge_job(
            job_id, status="done", progress=100,
            message="Evaluation complete",
            ragas=ragas_score,
            deepeval=deepeval_score,
        )


@app.route("/api/llm-judge", methods=["POST"])
def trigger_llm_judge():
    """
    Trigger an async LLM-as-judge faithfulness evaluation.

    Request JSON:
        { "question": "...", "answer": "...", "contexts": [...], "strategy": "..." }

    Response JSON:
        { "job_id": "abc123" }
    """
    data = request.get_json(force=True)
    question = data.get("question", "")
    answer = data.get("answer", "")
    contexts = data.get("contexts", [])
    strategy = data.get("strategy", "")

    if not answer:
        return jsonify({"error": "No answer to evaluate"}), 400

    job_id = _create_judge_job()

    thread = threading.Thread(
        target=_run_judge_evaluation,
        args=(job_id, question, answer, contexts, strategy),
        daemon=True,
    )
    thread.start()

    return jsonify({"job_id": job_id})


@app.route("/api/llm-judge/cancel", methods=["POST"])
def cancel_llm_judge():
    """Cancel the currently active LLM-as-judge evaluation job."""
    data = request.get_json(force=True) if request.is_json else {}
    job_id = data.get("job_id")  # Optional: cancel a specific job
    _cancel_judge_job(job_id)
    return jsonify({"ok": True})


@app.route("/api/llm-judge/status/<job_id>", methods=["GET"])
def llm_judge_status(job_id):
    """Poll the status of an LLM-as-judge evaluation job."""
    return jsonify(_get_judge_job(job_id))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  Legal GraphRAG Web Platform")
    print("  http://localhost:5050")
    print("=" * 60 + "\n")
    app.run(host="0.0.0.0", port=5050, debug=True)
