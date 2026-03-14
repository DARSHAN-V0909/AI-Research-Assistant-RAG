"""
vector_store.py
---------------
Manages the FAISS vector database for storing and querying document
embeddings. Uses HuggingFace's sentence-transformers for generating
embeddings locally (no API key required).
"""

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from typing import List, Tuple


# ---------------------------------------------------------------------------
# Embedding model configuration
# ---------------------------------------------------------------------------
# "all-MiniLM-L6-v2" is a compact, fast, and accurate model for
# semantic similarity — ideal for local RAG applications.
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


def get_embedding_model() -> HuggingFaceEmbeddings:
    """
    Initialize and return the HuggingFace embedding model.

    Returns:
        A HuggingFaceEmbeddings instance ready to encode text.
    """
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"},  # Use CPU for broad compatibility
        encode_kwargs={"normalize_embeddings": True},  # L2-normalize for cosine sim
    )
    return embeddings


def create_vector_store(documents: List[Document]) -> FAISS:
    """
    Create a FAISS vector store from a list of Document chunks.

    Args:
        documents: List of LangChain Document objects to embed and index.

    Returns:
        A FAISS vector store containing the embedded documents.

    Raises:
        ValueError: If the documents list is empty.
        RuntimeError: If vector store creation fails.
    """
    if not documents:
        raise ValueError("No documents provided to create the vector store.")

    try:
        embeddings = get_embedding_model()
        vector_store = FAISS.from_documents(
            documents=documents,
            embedding=embeddings,
        )
        return vector_store

    except Exception as e:
        raise RuntimeError(f"Failed to create vector store: {str(e)}")


def query_vector_store(
    vector_store: FAISS,
    query: str,
    k: int = 4
) -> List[Tuple[Document, float]]:
    """
    Query the FAISS vector store for the most relevant document chunks.

    Args:
        vector_store: The FAISS vector store to search.
        query: The user's question or search query.
        k: Number of top results to return (default: 4).

    Returns:
        A list of (Document, score) tuples, ranked by relevance.

    Raises:
        ValueError: If the query is empty.
    """
    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    results = vector_store.similarity_search_with_score(query, k=k)
    return results
