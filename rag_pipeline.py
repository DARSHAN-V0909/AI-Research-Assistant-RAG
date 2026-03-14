"""
rag_pipeline.py
---------------
Orchestrates the Retrieval Augmented Generation (RAG) pipeline.
Combines the vector store retriever with the LLM using a LangChain
RetrievalQA chain and a custom prompt template that constrains the
model to answer ONLY from the provided document context.
"""

from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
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


def get_rag_chain(vector_store: FAISS, llm) -> RetrievalQA:
    """
    Build a RetrievalQA chain from the vector store and LLM.

    The chain performs:
      1. Retrieve top-k relevant document chunks from FAISS.
      2. Inject the chunks as context into the prompt.
      3. Send the augmented prompt to the LLM.
      4. Return the generated answer.

    Args:
        vector_store: A FAISS vector store containing embedded document chunks.
        llm: A LangChain-compatible LLM instance.

    Returns:
        A RetrievalQA chain ready to answer questions.
    """
    # Create a retriever from the vector store (top 4 results by default)
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4},
    )

    # Build the chain with the custom prompt
    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",  # "stuff" = concatenate all retrieved docs into context
        retriever=retriever,
        return_source_documents=True,  # Include source docs in the response
        chain_type_kwargs={
            "prompt": get_rag_prompt(),
        },
    )

    return chain


def ask_question(chain: RetrievalQA, query: str) -> dict:
    """
    Run a question through the RAG chain and return the answer.

    Args:
        chain: A configured RetrievalQA chain.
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
        # Invoke the chain (LangChain v0.2+ uses invoke instead of __call__)
        result = chain.invoke({"query": query})

        return {
            "answer": result.get("result", "No answer generated."),
            "source_documents": result.get("source_documents", []),
        }

    except Exception as e:
        raise RuntimeError(f"Failed to generate answer: {str(e)}")
