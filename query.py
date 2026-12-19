import pickle
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# Load embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load FAISS database
vector_db = FAISS.load_local(
    "vectorstore/faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)

# Ask question
question = input("Enter your question: ")

# Search relevant documents
results = vector_db.similarity_search(question, k=3)

for result in results:
    print("\nAnswer context:")
    print(result.page_content)