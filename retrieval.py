"""Load the FAISS + BM25 hybrid retriever."""
import logging
import pickle
from functools import lru_cache

from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_huggingface import HuggingFaceEmbeddings

from config import CHUNKS_PATH, FAISS_INDEX_DIR

logger = logging.getLogger(__name__)
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

@lru_cache(maxsize=1)
def _get_embeddings():
    """Reuse the embedding model rather than loading it for every query."""
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

def load_hybrid_retriever(top_k: int = 3, dense_weight: float = 0.5):
    if not 1 <= top_k <= 20:
        raise ValueError("top_k must be between 1 and 20.")
    if not 0.0 <= dense_weight <= 1.0:
        raise ValueError("dense_weight must be between 0.0 and 1.0.")
    if not FAISS_INDEX_DIR.is_dir():
        raise FileNotFoundError(
            f"FAISS index not found at {FAISS_INDEX_DIR}. Run `python ingestion.py` first."
        )
    if not CHUNKS_PATH.is_file():
        raise FileNotFoundError(
            f"Chunk file not found at {CHUNKS_PATH}. Run `python ingestion.py` first."
        )

    try:
        vector_db = FAISS.load_local(
            str(FAISS_INDEX_DIR),
            _get_embeddings(),
            allow_dangerous_deserialization=True,
        )
        with CHUNKS_PATH.open("rb") as file:
            chunks = pickle.load(file)
    except Exception:
        logger.exception("Could not load the local vector index or chunks")
        raise

    if not chunks:
        raise ValueError("The saved chunk file is empty. Rebuild the index.")

    dense_retriever = vector_db.as_retriever(search_kwargs={"k": top_k})
    sparse_retriever = BM25Retriever.from_documents(chunks)
    sparse_retriever.k = top_k
    sparse_weight = 1.0 - dense_weight

    return EnsembleRetriever(
        retrievers=[dense_retriever, sparse_retriever],
        weights=[dense_weight, sparse_weight],
    )

if __name__ == "__main__":
    retriever = load_hybrid_retriever()
    question = input("Enter your question: ").strip()
    if not question:
        raise SystemExit("Please enter a non-empty question.")
    for doc in retriever.invoke(question):
        print("\nRetrieved Content:\n", doc.page_content)
        print("Page:", doc.metadata.get("page", "Unknown"))
