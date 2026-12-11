"""Central configuration for the Image-to-Text RAG pipeline."""

from pathlib import Path
import os
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
PDF_PATH = DATA_DIR / "cloud_ai_security_handbook.pdf"
GOLDEN_TEST_SET_PATH = DATA_DIR / "golden_test_set.csv"
CHROMA_DIR = BASE_DIR / "chroma_db"
RESULTS_PATH = BASE_DIR / "results.csv"
TERMINAL_OUTPUT_PATH = BASE_DIR / "terminal_output.txt"

CHROMA_COLLECTION_NAME = "handbook_rag_chunks"
SBERT_MODEL_NAME = "all-MiniLM-L6-v2"

# Retrieval parameters (per assignment diagram: Top K = 3)
TOP_K = 3
RRF_K = 60

# Semantic chunking parameters
SEMANTIC_SIMILARITY_PERCENTILE = 25
MIN_CHUNK_SENTENCES = 2
MAX_CHUNK_SENTENCES = 8

# Gemini LLM settings
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()

REFUSAL_MESSAGE = (
    "I cannot answer this question because the provided document does not contain "
    "sufficient information to support an answer."
)

DEMO_QUESTIONS = [
    "Within how many hours must a critical CVSS >= 9.0 vulnerability in production be patched, and what error code does the API gateway return for blocked AI prompts?",
    "What exact cryptographic algorithms and rotation intervals are mandated for service-to-service encryption and root signing keys?",
    "What is the mandatory SLA for revoking compromised IAM credentials after an incident alert is triggered?",
]
