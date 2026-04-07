"""
Configuration for Law Insertion System.

Loads environment variables from the project root .env file and provides
all configurable parameters for the law insertion pipeline.

NOTE: When running via the web platform (app.py), these values are overridden
by the platform's own .env loading. These defaults only matter when running
insertion.py directly from the command line.
"""

import os
from dotenv import load_dotenv

# Load environment variables from root .env file
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

_ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


# ============================================================================
# API Keys
# ============================================================================

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")


# ============================================================================
# Database — LanceDB
# ============================================================================

LANCEDB_PATH = os.path.join(_ROOT_DIR, "db", "law_nodes")
LANCEDB_TABLE = os.getenv("LAW_LANCEDB_TABLE", "law_nodes_gdpr")


# ============================================================================
# Database — Neo4j
# ============================================================================

NEO4J_URI = os.getenv("NEO4J_URI", "neo4j://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")


# ============================================================================
# PDF Processing
# ============================================================================

PDF_FILE_PATH = "gdpr.pdf"
START_PAGE = 32
END_PAGE = 87
MIN_CHUNK_SIZE = 6500


# ============================================================================
# Model Configuration
# ============================================================================

OPENAI_MODEL = "gpt-4o"
OPENAI_TEMPERATURE = 0

GEMINI_MODEL = "gemini-2.0-flash-exp"

EMBEDDING_MODEL = "all-mpnet-base-v2"
EMBEDDING_DEVICE = "cpu"


# ============================================================================
# Search Configuration
# ============================================================================

TOP_K_MATCHES = 5
DUPLICATE_THRESHOLD = 0.92
