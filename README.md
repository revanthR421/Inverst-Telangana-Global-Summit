# 🏛️ Telangana Summit Hybrid RAG Assistant
### AI-Powered Document Question Answering System | Invest Telangana Global Summit 2026

An intelligent document-based question-answering system built using **Retrieval-Augmented Generation (RAG)** to extract, retrieve, and generate accurate answers from the Invest Telangana Global Summit 2026 report.

The application combines semantic search, keyword-based retrieval, and advanced AI-powered response generation to provide relevant, context-aware answers with source page references.

---

## 🚀 Project Overview

The Telangana Summit Hybrid RAG Assistant allows users to interact with a large PDF document through a conversational AI interface.

Instead of manually searching through hundreds of pages, users can simply ask questions in natural language and receive relevant answers based on the information available in the report.

The system uses a **Hybrid Retrieval-Augmented Generation architecture**, combining FAISS vector search and BM25 keyword search. Reciprocal Rank Fusion (RRF) combines the results from both retrieval methods to improve search relevance.

Google Gemini processes the retrieved context and generates clear, informative responses grounded in the source document.

---

## ✨ Key Features

- 📄 **PDF Document Processing** – Extracts text from the Invest Telangana Summit report.
- ✂️ **Intelligent Text Chunking** – Divides large documents into manageable text segments.
- 🧠 **Semantic Search** – Uses HuggingFace sentence embeddings to understand the meaning of queries.
- ⚡ **FAISS Vector Search** – Retrieves semantically relevant document chunks efficiently.
- 🔍 **BM25 Keyword Search** – Finds relevant content through keyword-based matching.
- 🔗 **Hybrid Retrieval** – Combines semantic and keyword search results.
- 🎯 **Reciprocal Rank Fusion (RRF)** – Merges multiple retrieval rankings to improve relevance.
- 🤖 **Google Gemini Integration** – Generates natural-language answers using retrieved document context.
- 📚 **Source References** – Provides page references to help users verify answers.
- 💬 **Interactive Chat Interface** – Allows users to ask follow-up questions through Streamlit.
- 📝 **Chat History** – Maintains conversation history during the application session.
- 🛡️ **Error Handling & Logging** – Includes configuration validation and application logging.

---

## 🏗️ System Architecture

The project follows a Hybrid RAG pipeline with two major stages: document ingestion and question answering.

### 1. Document Ingestion Pipeline

1. Load the source PDF document.
2. Extract text and page information.
3. Split the extracted content into smaller chunks.
4. Generate embeddings using HuggingFace.
5. Store embeddings in the FAISS vector database.
6. Save document chunks for keyword-based retrieval.

### 2. Question Answering Pipeline

1. User submits a question through the Streamlit interface.
2. The question is processed by the hybrid retrieval system.
3. FAISS retrieves semantically similar chunks.
4. BM25 retrieves keyword-relevant chunks.
5. Reciprocal Rank Fusion combines both result sets.
6. Relevant document context is passed to Google Gemini.
7. Gemini generates an answer grounded in the retrieved information.
8. The answer and source page references are displayed to the user.

### 🔄 RAG Workflow

```text
          PDF Document
                |
                v
        Text Extraction
                |
                v
          Text Chunking
                |
          +-----+------+
          |            |
          v            v
    HuggingFace     BM25 Index
    Embeddings
          |
          v
     FAISS Index
          |
          +------------+
                       |
                 User Question
                       |
                       v
               Hybrid Retrieval
                       |
                       v
             Reciprocal Rank Fusion
                       |
                       v
             Relevant Document Chunks
                       |
                       v
                Google Gemini
                       |
                       v
               Generated Answer
                       |
                       v
             Streamlit Chat Interface
```

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web application |
| LangChain | RAG and document processing framework |
| Google Gemini | AI-powered answer generation |
| HuggingFace | Sentence embedding generation |
| FAISS | Vector similarity search |
| BM25 | Keyword-based document retrieval |
| Reciprocal Rank Fusion | Hybrid result ranking |
| PyPDF | PDF text extraction |
| Python Logging | Application monitoring |

---

## 📂 Project Structure

```text
telangana_summit_rag/
│
├── data/
│   └── data.pdf
│
├── vectorstore/
│   ├── chunks.pkl
│   └── faiss_index/
│
├── app.py
├── config.py
├── ingestion.py
├── query.py
├── rag_pipeline.py
├── retrieval.py
│
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

### File Description

| File / Folder | Description |
|---|---|
| `app.py` | Main Streamlit application |
| `config.py` | Application configuration and settings |
| `ingestion.py` | PDF extraction, chunking, and vector index creation |
| `query.py` | Standalone FAISS search utility |
| `rag_pipeline.py` | Main RAG question-answering pipeline |
| `retrieval.py` | FAISS, BM25, and hybrid retrieval logic |
| `data/` | Contains the source PDF document |
| `vectorstore/` | Stores document chunks and FAISS index |
| `requirements.txt` | Python dependencies |
| `.env.example` | Example environment configuration |
| `.gitignore` | Files excluded from Git tracking |

---

## ⚙️ Installation and Setup

### Prerequisites

Make sure you have installed:

- Python 3.10 or higher
- Git
- Visual Studio Code (recommended)
- Google Gemini API Key

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate to the project directory:

```bash
cd telangana_summit_rag
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment using Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```bash
python -m pip install --upgrade pip
```

```bash
python -m pip install -r requirements.txt
```

### Step 4: Configure Environment Variables

Create your environment file:

```powershell
Copy-Item .env.example .env
```

Add your Google Gemini API key to the `.env` file:

```env
GEMINI_API_KEY=your_actual_api_key
GEMINI_GEN_MODEL=gemini-2.5-flash
```

Get your API key from:

🔗 https://aistudio.google.com/apikey

**Important:** Never upload your actual `.env` file or API key to GitHub.

---

## 📥 Document Ingestion

Place the Invest Telangana Global Summit 2026 PDF report inside the `data` directory.

Ensure the filename is:

```text
data/data.pdf
```

Run the ingestion script:

```bash
python ingestion.py
```

The ingestion process will:

- Read the PDF document.
- Extract text from individual pages.
- Split text into chunks.
- Generate HuggingFace embeddings.
- Create the FAISS vector index.
- Save processed chunks and index files.

### Optional Chunk Configuration

```bash
python ingestion.py --chunk-size 1000 --chunk-overlap 200
```

The generated files are stored inside the `vectorstore` directory.

---

## ▶️ Run the Application

After successfully building the vector index, start the Streamlit application:

```bash
python -m streamlit run app.py
```

The application will start on your local machine.

Open the URL displayed in your terminal, usually:

```text
http://localhost:8501
```

You can now ask questions about the Invest Telangana Global Summit 2026 report.

---

## 💡 Example Questions

Users can ask questions such as:

- What is the main objective of the Invest Telangana Global Summit 2026?
- What are the major investment opportunities discussed in the report?
- Which industries are highlighted for development in Telangana?
- What are the key infrastructure development initiatives?
- What are the major announcements mentioned in the summit?
- Summarize the important investment proposals.
- What initiatives are mentioned for employment generation?

The assistant retrieves relevant information from the report and generates answers with source references.

---

## 🔍 Hybrid Retrieval Explained

This project uses three important retrieval techniques:

**1. FAISS – Semantic Retrieval**

FAISS searches for document chunks based on vector similarity. It helps identify relevant information even when the user's question uses different words from the source document.

**2. BM25 – Keyword Retrieval**

BM25 identifies relevant document chunks using keyword matching. It is particularly useful for retrieving exact names, terms, organizations, and specific phrases.

**3. Reciprocal Rank Fusion (RRF)**

RRF combines the rankings generated by FAISS and BM25 into a unified ranking.

This hybrid approach helps improve the relevance of retrieved document context compared with relying on only one retrieval method.

---

## ⚠️ Troubleshooting

| Issue | Solution |
|---|---|
| Streamlit command not recognized | Run `python -m streamlit run app.py` |
| Missing Gemini API key | Check the `.env` file or enter the key in the sidebar |
| PDF file not found | Verify that `data/data.pdf` exists |
| FAISS index missing | Run `python ingestion.py` |
| Module not found | Install dependencies using `python -m pip install -r requirements.txt` |
| Gemini API error | Verify the API key, model name, internet connection, and quota |
| PowerShell activation error | Check your virtual environment activation permissions |

---

## 🔐 Security and Best Practices

- Never expose your Gemini API key publicly.
- Keep `.env` excluded from GitHub.
- Do not upload virtual environments or Python cache files.
- Rebuild the vector index whenever the source PDF changes.
- Only load trusted FAISS index files because local index loading may involve pickle deserialization.
- Ensure the PDF contains extractable text for successful ingestion.

---

## 🔮 Future Enhancements

- Support multiple PDF documents.
- Add document upload functionality.
- Improve retrieval using metadata filtering.
- Add conversation memory across sessions.
- Implement downloadable chat history.
- Add support for multilingual questions.
- Deploy the application to a cloud platform.
- Improve source citations with clickable page references.

---

## 🎯 Project Objective

The primary objective of this project is to make large and information-rich summit reports easier to explore through conversational AI.

By integrating semantic retrieval, keyword search, hybrid ranking, and Large Language Models, the system provides an efficient and user-friendly way to access important information from the Invest Telangana Global Summit 2026 report.

---

## 👨‍💻 Developer

**Developed by: Revanth**

**Project:** Telangana Summit Hybrid RAG Assistant

**Domain:** Artificial Intelligence | Generative AI | Retrieval-Augmented Generation

---

⭐ If you find this project useful, consider giving the repository a star on GitHub.

**Built with Python, Streamlit, FAISS, HuggingFace, and Google Gemini.**
