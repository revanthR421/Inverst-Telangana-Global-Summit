"""Central configuration and environment-variable loading."""
import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
VECTORSTORE_DIR = PROJECT_DIR / "vectorstore"
PDF_PATH = DATA_DIR / "data.pdf"
FAISS_INDEX_DIR = VECTORSTORE_DIR / "faiss_index"
CHUNKS_PATH = VECTORSTORE_DIR / "chunks.pkl"

load_dotenv(PROJECT_DIR / ".env")

def get_google_api_key() -> str:
    """Return the Gemini API key, accepting either supported variable name."""
    return (
        os.getenv("GEMINI_API_KEY", "").strip()
        or os.getenv("GOOGLE_API_KEY", "").strip()
    )

def get_gemini_model() -> str:
    return os.getenv("GEMINI_GEN_MODEL", "gemini-2.5-flash").strip()
