from typing import List, Optional

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document


DEFAULT_CHROMA_DIR = "chroma_db"
DEFAULT_COLLECTION_NAME = "pdf_documents"


def get_huggingface_embeddings(
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> HuggingFaceEmbeddings:
    """Create a HuggingFace embeddings model for vectorization."""
    return HuggingFaceEmbeddings(model_name=model_name)


def create_chroma_vector_store(
    documents: List[Document],
    persist_directory: str = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    embeddings: Optional[HuggingFaceEmbeddings] = None,
) -> Chroma:
    """Create a Chroma vector store from document chunks."""
    embeddings = embeddings or get_huggingface_embeddings()
    return Chroma.from_documents(
        documents,
        embeddings,
        collection_name=collection_name,
        persist_directory=persist_directory,
    )


def load_chroma_vector_store(
    persist_directory: str = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    embeddings: Optional[HuggingFaceEmbeddings] = None,
) -> Chroma:
    """Load an existing Chroma vector store from disk."""
    embeddings = embeddings or get_huggingface_embeddings()
    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=persist_directory,
    )