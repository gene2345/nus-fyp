# Legal GraphRAG

A Graph Retrieval-Augmented Generation system for legal knowledge. It builds a knowledge graph from legislation (e.g. GDPR) and case law, then answers legal questions by traversing the graph with multiple search strategies.

Built as an NUS FYP project.

## What it does

1. **Law Insertion** — Parses a legal PDF (like the GDPR), breaks it into hierarchical nodes (Act → Chapter → Section → Article → ...), and inserts them into Neo4j + LanceDB.
2. **Case Insertion** — Takes structured case analysis from Excel (6 IRAC node types: Facts, Rules, Issues, Interpretations, Applications, Conclusions), inserts them into the graph, and links rule nodes to the relevant law provisions.
3. **Graph-RAG Search** — Given a legal question, performs vector search + graph traversal using one of 6 strategies, then feeds the retrieved context to an LLM for answer generation.
4. **Web Platform** — A Flask app with a UI for querying, uploading documents, and visualising the graph exploration path.

## Project structure

```
nus-fyp/
├── .env                          # API keys and DB config (not committed)
├── requirements.txt
│
├── law-insertion/                 # Module 1: Legal document → graph
│   ├── config.py                 # All configurable params
│   ├── insertion.py              # Main pipeline (LawNodeInserter class)
│   ├── core/                     # Internal modules
│   │   ├── models.py             # Pydantic models + hierarchy schema
│   │   ├── pdf_parser.py         # PDF text extraction + chunking
│   │   ├── llm_chains.py         # LLM chains (structure parser, parent decider)
│   │   ├── vector_db.py          # LanceDB operations + duplicate detection
│   │   └── graph_db.py           # Neo4j operations + neighbourhood fetching
│   ├── evaluation/               # Eval scripts (structural, content, parent-child)
│   └── visualisation/            # Neo4j tree visualisation + eval result plots
│
├── case-insertion/                # Module 2: Case analysis → graph
│   ├── config.py
│   ├── case_insertion.py         # Single-file pipeline (all 6 node types)
│   ├── cases_excel/              # Input: structured case analysis spreadsheets
│   └── cases_pdf/                # Reference: original case PDFs
│
├── search-visualisation/          # Module 3: GraphRAG query engine
│   ├── graph_rag.py              # Core LegalGraphRAG class
│   ├── models.py                 # Shared data models (GraphNode, SearchStrategy, etc.)
│   ├── run_query.py              # CLI runner — run any strategy from terminal
│   ├── strategies/               # 6 search strategies
│   │   ├── strategy_find_best_path.py
│   │   ├── strategy_issue_hub.py
│   │   ├── strategy_reasoning_chain.py
│   │   ├── strategy_find_similar_cases.py
│   │   ├── strategy_find_from_law.py
│   │   └── strategy_law_tree_explorer.py
│   ├── question_bank/            # Evaluation question set
│   ├── evaluation_strategies/    # Eval scripts (ablation, LLM judge, baseline, XAI)
│   └── platform/                 # Flask web app
│       ├── app.py                # Backend (API routes, upload handling)
│       ├── templates/
│       └── static/
│
└── db/                           # LanceDB data (gitignored, regeneratable)
    ├── law_nodes/
    └── case_nodes/
```

## Setup

### Prerequisites

- Python 3.10+
- Neo4j (running locally or remote)
- OpenAI API key

### Install

```bash
pip install -r requirements.txt
```

### Environment variables

Copy `.env.example` or create a `.env` in the project root:

```env
# Required
OPENAI_API_KEY=sk-...
NEO4J_URI=neo4j://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your-password

# Optional (defaults are fine for most cases)
GEMINI_API_KEY=your-gemini-key
LAW_LANCEDB_PATH=db/law_nodes
LAW_LANCEDB_TABLE=law_nodes_gdpr
CASE_LANCEDB_PATH=db/case_nodes
```

## Running

### 1. Insert law document

```bash
cd law-insertion
python insertion.py
```

It will show you all the config values and ask you to confirm before running. The pipeline:
- Extracts text from the PDF and chunks it
- Uses GPT-4o to classify each chunk into the legal hierarchy
- Detects duplicates via embedding similarity
- Finds the correct parent node using vector search + LLM
- Inserts into Neo4j and LanceDB

### 2. Insert case

```bash
cd case-insertion
python case_insertion.py
```

Same deal — confirms config first. It reads the Excel file, creates all 6 IRAC node types, and links rule nodes to existing GDPR provisions (or creates new law nodes if the rule references something outside GDPR).

### 3. Run a strategy from the terminal

```bash
cd search-visualisation

# Basic usage (defaults to issue_hub strategy)
python run_query.py "What is the right to erasure under GDPR?"

# Pick a strategy and number of paths
python run_query.py "Compare data breach cases" --strategy find_similar_cases --top-paths 2

# Save full result as JSON
python run_query.py "Article 17" --strategy law_tree_explorer -o result.json

# List all available strategies
python run_query.py --list-strategies
```

It will show you the config and ask to confirm before connecting to anything.

### 4. Run the platform

```bash
cd search-visualisation/platform
python app.py
```

Opens at `http://localhost:5001`. From the UI you can:
- Ask legal questions and pick a search strategy
- Upload new law PDFs or case Excel files
- View the graph exploration path for each query

### 5. Run evaluations

Law insertion evals:
```bash
cd law-insertion/evaluation
python eval_structural_integrity.py
python eval_content_completeness.py
python eval_parent_child.py
```

Search strategy evals:
```bash
cd search-visualisation/evaluation_strategies
python eval_ablation_weights.py
python eval_grounding_llm_judge.py
python eval_normal_rag_baseline.py
python eval_xai_path_analysis.py
```

## Search strategies

| Strategy | What it does |
|---|---|
| **Find Best Path** | Multi-source multi-target shortest path between relevant nodes |
| **Issue Hub** | Starts from an Issue node, expands all connected IRAC nodes |
| **Reasoning Chain** | Walks the full IRAC chain from Application nodes |
| **Find Similar Cases** | Cross-case comparison via shared law provisions |
| **Find From Law** | Starts from a law provision, finds all citing cases |
| **Law Tree Explorer** | Walks up/down the law hierarchy + shows citing issues |

## Graph schema

Two node labels in Neo4j:

**LawNode** — hierarchical: `Act → Chapter → Section → Article → Paragraph/Explanations/Illustrations/Exceptions`
- Connected by `HAS_CHILD` relationships

**CaseNode** — 6 IRAC types: `fact, rule, issue, interpretation, application, conclusion`
- Connected to a master case node via `HAS_NODE`
- Internal edges: `RAISES_FACT`, `RAISES_RULE`, `INTERPRETS`, `APPLIES`, etc.
- Rules link to LawNodes via `REFERENCES`

## Notes

- The `db/` directory is gitignored. LanceDB tables are regenerated when you run the insertion scripts.
- Both insertion scripts will ask you to confirm config before touching any database. If you're not sure, just say `n`.
- The platform's upload feature runs insertion in a background thread — it patches config values from `.env` at runtime, so the `config.py` defaults don't matter when using the web UI.
