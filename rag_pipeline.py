"""Gemini answer generation grounded in retrieved document chunks."""
import logging
from google import genai

from config import get_gemini_model, get_google_api_key
from retrieval import load_hybrid_retriever

logger = logging.getLogger(__name__)

def answer_question(question: str, retriever=None, api_key: str | None = None):
    question = (question or "").strip()
    if not question:
        raise ValueError("Please enter a question.")

    key = (api_key or get_google_api_key()).strip()
    if not key:
        raise ValueError(
            "Gemini API key is missing. Add GEMINI_API_KEY to your .env file."
        )

    active_retriever = retriever or load_hybrid_retriever()
    try:
        documents = active_retriever.invoke(question)
    except Exception:
        logger.exception("Hybrid document retrieval failed")
        raise RuntimeError(
            "Document retrieval failed. Check that the FAISS index and chunk file are valid."
        ) from None

    if not documents:
        return "No relevant information was found in the indexed document.", []

    context_parts, sources = [], []
    for doc in documents:
        page = doc.metadata.get("page", "Unknown")
        page_number = page + 1 if isinstance(page, int) else page
        context_parts.append(f"[Source: Page {page_number}]\n{doc.page_content}")
        if page_number not in sources:
            sources.append(page_number)

    prompt = f"""
You are a helpful Telangana Summit research assistant.
Answer using ONLY the provided context. Do not invent facts or figures.
If the context does not contain the answer, say that the information is unavailable.
Use simple English, organize the response clearly, and distinguish investment
pledges from actual investments. Cite source page numbers where useful.

CONTEXT:
{"\n\n".join(context_parts)}

USER QUESTION:
{question}

ANSWER:
"""
    try:
        client = genai.Client(api_key=key)
        response = client.models.generate_content(
            model=get_gemini_model(),
            contents=prompt,
        )
        answer = (response.text or "").strip()
        if not answer:
            raise RuntimeError("Gemini returned an empty response.")
        return answer, sources
    except Exception:
        logger.exception("Gemini answer generation failed")
        raise RuntimeError(
            "Gemini could not generate an answer. Check your API key, model name, "
            "internet connection, and API quota."
        ) from None

if __name__ == "__main__":
    print("Telangana Summit RAG Chatbot")
    while True:
        question = input("\nEnter a question (or type exit): ").strip()
        if question.lower() == "exit":
            break
        if not question:
            print("Please enter a question.")
            continue
        try:
            answer, pages = answer_question(question)
            print("\n", answer)
            print("Source pages:", ", ".join(map(str, pages)) or "None")
        except Exception as exc:
            print("Error:", exc)
