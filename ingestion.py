"""Build the local FAISS index and BM25 source chunks from the PDF."""
import argparse
import logging
import pickle

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from config import DATA_DIR, PDF_PATH, VECTORSTORE_DIR, FAISS_INDEX_DIR, CHUNKS_PATH

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

def run_ingestion(pdf_path=PDF_PATH, chunk_size=1000, chunk_overlap=200):
    pdf_path = pdf_path.resolve()
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("The input file must be a PDF.")
    if chunk_size < 100:
        raise ValueError("chunk_size must be at least 100 characters.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size.")

    logger.info("Loading PDF: %s", pdf_path)
    documents = PyPDFLoader(str(pdf_path)).load()
    if not documents:
        raise ValueError("No pages could be extracted from the PDF.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(documents)
    if not chunks:
        raise ValueError("No text chunks were extracted. Check whether the PDF contains selectable text.")

    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with CHUNKS_PATH.open("wb") as file:
        pickle.dump(chunks, file)

    logger.info("Creating embeddings for %d chunks", len(chunks))
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vector_db = FAISS.from_documents(chunks, embeddings)
    vector_db.save_local(str(FAISS_INDEX_DIR))
    logger.info("Ingestion completed: %d pages, %d chunks", len(documents), len(chunks))
    return len(documents), len(chunks)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create the Telangana Summit FAISS/BM25 index.")
    parser.add_argument("--pdf", type=str, default=str(PDF_PATH), help="Path to the source PDF")
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--chunk-overlap", type=int, default=200)
    args = parser.parse_args()
    try:
        run_ingestion(
            pdf_path=__import__("pathlib").Path(args.pdf),
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
        )
    except Exception:
        logger.exception("PDF ingestion failed")
        raise SystemExit("Ingestion failed. See the log output above for details.")
