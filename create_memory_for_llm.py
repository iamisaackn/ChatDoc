"""
PDF Text Embedding and Storage using FAISS
Author: Isaac Kinyanjui Ngugi
"""

from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

DATA_PATH = "data/"
DB_FAISS_PATH = "vectorstore/db_faiss"


def load_pdf_files(path: str):
    """Load all PDF files from a given directory."""
    loader = DirectoryLoader(path, glob="*.pdf", loader_cls=PyPDFLoader)
    return loader.load()


def split_text(docs):
    """Split text into smaller overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    return splitter.split_documents(docs)


def get_embeddings():
    """Initialize the Hugging Face embedding model."""
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def build_faiss_index(chunks, embed_model, save_path: str):
    """Build and save FAISS index from text chunks."""
    db = FAISS.from_documents(chunks, embed_model)
    db.save_local(save_path)
    return db


# --- Execution Pipeline ---
if __name__ == "__main__":
    documents = load_pdf_files(DATA_PATH)
    chunks = split_text(documents)
    embeddings = get_embeddings()
    db = build_faiss_index(chunks, embeddings, DB_FAISS_PATH)
    print("FAISS vector store successfully saved at:", DB_FAISS_PATH)