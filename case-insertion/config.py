"""Configuration for Case Insertion System

Supports 6 case node types for graph insertion:
- Facts, Rules, Issue-Spotting, Interpretation, Rule-Application, Rule-Conclusion

NOTE: When running via the web platform (app.py), these values get monkey-patched
at runtime with the platform's .env values. These defaults only matter when running
case_insertion.py directly from the command line.
"""

import os
from dotenv import load_dotenv

# Load environment variables from root .env file
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

# API Keys
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# LanceDB Configuration - separate tables for each case node type
_ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LANCEDB_PATH = os.path.join(_ROOT_DIR, "db", "case_nodes")
LANCEDB_TABLE_FACTS = "case_nodes_facts"
LANCEDB_TABLE_RULES = "case_nodes_rules"
LANCEDB_TABLE_ISSUES = "case_nodes_issues"
LANCEDB_TABLE_INTERPRETATIONS = "case_nodes_interpretations"
LANCEDB_TABLE_MASTERS = "case_nodes_masters"
LANCEDB_TABLE_APPLICATIONS = "case_nodes_applications"
LANCEDB_TABLE_CONCLUSIONS = "case_nodes_conclusions"

# Law nodes database (for linking rules to GDPR)
LAW_LANCEDB_PATH = os.path.normpath(os.path.join(_ROOT_DIR, os.getenv("LAW_LANCEDB_PATH", "db/law_nodes")))
LAW_LANCEDB_TABLE = os.getenv("LAW_LANCEDB_TABLE", "law_nodes_gdpr")

# Neo4j Configuration (same graph as law nodes)
NEO4J_URI = os.getenv("NEO4J_URI", "neo4j://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")

# Model Configuration
OPENAI_MODEL = "gpt-4o"
OPENAI_TEMPERATURE = 0
EMBEDDING_MODEL = "all-mpnet-base-v2"
EMBEDDING_DEVICE = "cpu"

# Search Configuration
TOP_K_MATCHES = 5
