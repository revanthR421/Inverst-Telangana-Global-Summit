"""Streamlit chat interface for the Telangana Summit Hybrid RAG assistant."""
import logging
import streamlit as st

from config import get_google_api_key
from rag_pipeline import answer_question
from retrieval import load_hybrid_retriever

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="Telangana Summit RAG",
    page_icon="🏛️",
    layout="wide",
)

st.title("🏛️ Telangana Summit AI Assistant")
st.caption("Ask questions about Telangana Global Summit 2026 using hybrid document retrieval.")
st.divider()

@st.cache_resource(show_spinner="Loading the FAISS + BM25 document index...")
def get_retriever():
    return load_hybrid_retriever(top_k=3, dense_weight=0.5)

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("About Project")
    st.write("This application answers questions using the indexed Telangana Summit PDF.")
    st.subheader("Technology Stack")
    st.markdown("- Python and Streamlit\n- Google Gemini\n- HuggingFace Embeddings\n- FAISS and BM25\n- Hybrid Retrieval with RRF")
    api_key_input = st.text_input(
        "Google Gemini API Key (optional)",
        type="password",
        placeholder="Uses GEMINI_API_KEY from .env if blank",
        help="The key is used only for this session. Prefer configuring it in .env locally.",
    )
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()
    st.caption("Index files must be created with `python ingestion.py` before asking questions.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            st.caption("Source pages: " + ", ".join(map(str, message["sources"])))

question = st.chat_input("Ask about Telangana Summit investments, sectors, projects...")
if question is not None:
    question = question.strip()
    if not question:
        st.warning("Please enter a question before submitting.")
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            try:
                api_key = api_key_input.strip() or get_google_api_key()
                if not api_key:
                    raise ValueError("Gemini API key is missing. Add GEMINI_API_KEY to .env or enter it in the sidebar.")
                retriever = get_retriever()
                with st.spinner("Searching documents and generating an answer..."):
                    answer, sources = answer_question(
                        question,
                        retriever=retriever,
                        api_key=api_key,
                    )
                st.markdown(answer)
                if sources:
                    st.caption("Source pages: " + ", ".join(map(str, sources)))
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                })
            except ValueError as exc:
                logger.warning("Input/configuration issue: %s", exc)
                message = str(exc)
                st.error(message)
                st.session_state.messages.append({"role": "assistant", "content": message})
            except FileNotFoundError:
                logger.exception("Required index files are missing")
                message = "The document index is missing. Run `python ingestion.py` and restart the app."
                st.error(message)
                st.session_state.messages.append({"role": "assistant", "content": message})
            except Exception:
                logger.exception("Unexpected error while answering question")
                message = "Sorry, the answer could not be generated. Check the API key, index files, internet connection and application logs, then try again."
                st.error(message)
                st.session_state.messages.append({"role": "assistant", "content": message})
