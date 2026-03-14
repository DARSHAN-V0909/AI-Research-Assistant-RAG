"""
rag_pipeline.py
---------------
Orchestrates the Retrieval Augmented Generation (RAG) pipeline.
Uses LangChain Expression Language (LCEL) to combine the vector store
retriever with the LLM. The custom prompt constrains the model to
answer ONLY from the provided document context.
"""

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_community.vectorstores import FAISS


# ---------------------------------------------------------------------------
# Custom prompt template
# ---------------------------------------------------------------------------
# This prompt is critical — it instructs the LLM to answer strictly from
# the retrieved context and to admit when the answer is not available.

RAG_PROMPT_TEMPLATE = """You are a helpful research assistant. Use ONLY the following context extracted from the uploaded documents to answer the question. Do not use any prior knowledge.

If the answer is not found in the context, respond with: "I could not find the answer in the uploaded documents. Please try rephrasing your question or upload additional relevant documents."

Context:
{context}

Question: {question}

Answer:"""


def get_rag_prompt() -> PromptTemplate:
    """
    Create and return the prompt template for the RAG chain.

    Returns:
        A LangChain PromptTemplate configured for document-grounded Q&A.
    """
    prompt = PromptTemplate(
        template=RAG_PROMPT_TEMPLATE,
        input_variables=["context", "question"],
    )
    return prompt


def _format_docs(docs):
    """
    Format a list of retrieved Document objects into a single context string.

    Args:
        docs: List of LangChain Document objects.

    Returns:
        A single string with all document contents joined by double newlines.
    """
    return "\n\n".join(doc.page_content for doc in docs)


def get_rag_chain(vector_store: FAISS, llm):
    """
    Build an LCEL RAG chain from the vector store and LLM.

    The chain performs:
      1. Retrieve top-k relevant document chunks from FAISS.
      2. Format the chunks into a context string.
      3. Inject the context into the prompt alongside the user question.
      4. Send the augmented prompt to the LLM.
      5. Parse and return the generated answer.

    Args:
        vector_store: A FAISS vector store containing embedded document chunks.
        llm: A LangChain-compatible LLM instance.

    Returns:
        A dict with:
          - "chain": the LCEL runnable chain
          - "retriever": the retriever (used to fetch source docs separately)
    """
    # Create a retriever from the vector store (top 4 results by default)
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4},
    )

    # Build the LCEL chain
    chain = (
        {
            "context": retriever | _format_docs,
            "question": RunnablePassthrough(),
        }
        | get_rag_prompt()
        | llm
        | StrOutputParser()
    )

    return {"chain": chain, "retriever": retriever}


def ask_question(rag_components: dict, query: str) -> dict:
    """
    Run a question through the RAG chain and return the answer.

    Args:
        rag_components: A dict with "chain" and "retriever" keys
                        (returned by get_rag_chain).
        query: The user's question.

    Returns:
        A dictionary with:
          - "answer": The generated answer string.
          - "source_documents": The retrieved source Document objects.

    Raises:
        ValueError: If the query is empty.
        RuntimeError: If the chain execution fails.
    """
    if not query or not query.strip():
        raise ValueError("Question cannot be empty. Please enter a valid question.")

    try:
        chain = rag_components["chain"]
        retriever = rag_components["retriever"]

        # Get the answer from the chain
        answer = chain.invoke(query)

        # Retrieve source documents separately for display
        source_documents = retriever.invoke(query)

        return {
            "answer": answer,
            "source_documents": source_documents,
        }

    except Exception as e:
        raise RuntimeError(f"Failed to generate answer: {str(e)}")
