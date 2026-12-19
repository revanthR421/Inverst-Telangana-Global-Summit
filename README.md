# Telangana Summit Hybrid RAG Assistant

An AI-powered document question-answering application for the Invest Telangana Global Summit 2026 report. It combines FAISS semantic retrieval, BM25 keyword retrieval, Reciprocal Rank Fusion (RRF), and Google Gemini answer generation.

## Features
- PDF text extraction and fixed-size chunking
- HuggingFace sentence embeddings
- FAISS vector similarity search
- BM25 keyword retrieval
- Hybrid retrieval with Reciprocal Rank Fusion
- Gemini answers grounded in retrieved document context
- Source page references and Streamlit chat history
- Clear configuration, validation, and application logging

## Project structure
```text
telangana_summit_rag/
├── data/
│   └── data.pdf
├── vectorstore/
│   ├── chunks.pkl
│   └── faiss_index/
├── app.py
├── config.py
├── ingestion.py
├── query.py
├── rag_pipeline.py
├── retrieval.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Requirements
- Python 3.10 or newer
- A Google Gemini API key

## Setup (Windows PowerShell)
```powershell
git clone YOUR_GITHUB_REPOSITORY_URL
cd telangana_summit_rag
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` and replace the placeholder with your key:
```env
GEMINI_API_KEY=your_actual_api_key
GEMINI_GEN_MODEL=gemini-2.5-flash
```
You can obtain a key from Google AI Studio. Keep `.env` private; never commit it to GitHub. The app also accepts a key entered in the sidebar for the current session.

## Build or rebuild the index
Place the source PDF at `data/data.pdf`, then run:
```powershell
python ingestion.py
```
Optional chunk settings:
```powershell
python ingestion.py --chunk-size 1000 --chunk-overlap 200
```
The command writes the chunk file and FAISS index under `vectorstore/`.

## Run the application
```powershell
streamlit run app.py
```
Open the local URL printed by Streamlit and ask questions about the report. The vector index must exist before the assistant can answer questions.

## Notes
- The first run may download the HuggingFace embedding model.
- If the source PDF changes, rerun ingestion to rebuild both FAISS and BM25 source chunks.
- The local FAISS index uses LangChain's local pickle deserialization. Only load index files that you created yourself or otherwise trust.
- Do not upload `.env`, virtual environments, Python cache folders, or log files.
- `query.py` is a small standalone FAISS search utility; the Streamlit application uses the hybrid retriever.

## Troubleshooting
- **Missing API key:** Set `GEMINI_API_KEY` in `.env` or enter it in the sidebar.
- **Missing index:** Run `python ingestion.py`.
- **PDF not found:** Confirm `data/data.pdf` exists.
- **Gemini errors:** Verify the key, model name, network connection, and API quota.
