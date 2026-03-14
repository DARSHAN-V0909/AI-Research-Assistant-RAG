"""
app.py
------
Streamlit application for the AI Research Assistant.
Provides a clean chat interface for uploading PDFs and asking
questions answered by the RAG pipeline.
"""

import streamlit as st
from document_loader import load_multiple_pdfs
from utils.text_splitter import split_text_into_chunks
from vector_store import create_vector_store
from llm_model import get_llm
from rag_pipeline import get_rag_chain, ask_question


# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Custom CSS for a polished UI
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    /* Main header styling */
    .main-header {
        text-align: center;
        padding: 1rem 0;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.5rem;
        font-weight: 800;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        text-align: center;
        color: #6b7280;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }

    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    }
    [data-testid="stSidebar"] .stMarkdown {
        color: #e0e0e0;
    }

    /* Status badges */
    .status-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 1rem;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .status-ready {
        background-color: #d1fae5;
        color: #065f46;
    }
    .status-waiting {
        background-color: #fef3c7;
        color: #92400e;
    }

    /* Source document expander */
    .source-doc {
        background-color: #f8fafc;
        border-left: 3px solid #667eea;
        padding: 0.75rem;
        margin: 0.5rem 0;
        border-radius: 0 0.5rem 0.5rem 0;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------
def init_session_state():
    """Initialize all session state variables."""
    defaults = {
        "vector_store": None,
        "rag_chain": None,
        "chat_history": [],
        "documents_processed": False,
        "processing": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🔬 AI Research Assistant")
    st.markdown("---")

    # LLM provider selection
    st.markdown("### ⚙️ LLM Configuration")
    llm_provider = st.selectbox(
        "Select LLM Provider",
        options=["huggingface", "ollama"],
        index=0,
        help=(
            "**HuggingFace**: Downloads and runs flan-t5-base locally. "
            "No setup required.\n\n"
            "**Ollama**: Connects to a local Ollama server. "
            "Requires Ollama installed + model pulled."
        ),
    )

    st.markdown("---")

    # PDF upload section
    st.markdown("### 📄 Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload one or more PDF files to build the knowledge base.",
    )

    # Show upload status
    if uploaded_files:
        st.success(f"📎 {len(uploaded_files)} file(s) uploaded")
        for f in uploaded_files:
            st.caption(f"  • {f.name}")
    else:
        st.info("👆 Upload PDFs to get started")

    st.markdown("---")

    # Process documents button
    process_btn = st.button(
        "🚀 Process Documents",
        type="primary",
        use_container_width=True,
        disabled=not uploaded_files,
    )

    # Processing logic
    if process_btn and uploaded_files:
        st.session_state.processing = True

        with st.status("Processing documents...", expanded=True) as status:
            try:
                # Step 1: Extract text from PDFs
                st.write("📖 Extracting text from PDFs...")
                raw_text = load_multiple_pdfs(uploaded_files)
                st.write(f"✅ Extracted {len(raw_text):,} characters")

                # Step 2: Split text into chunks
                st.write("✂️ Splitting text into chunks...")
                chunks = split_text_into_chunks(raw_text)
                st.write(f"✅ Created {len(chunks)} chunks")

                # Step 3: Create vector store
                st.write("🧮 Creating embeddings & vector store...")
                st.session_state.vector_store = create_vector_store(chunks)
                st.write("✅ Vector store ready")

                # Step 4: Initialize LLM and RAG chain
                st.write(f"🤖 Loading LLM ({llm_provider})...")
                llm = get_llm(provider=llm_provider)
                st.session_state.rag_chain = get_rag_chain(
                    st.session_state.vector_store, llm
                )
                st.write("✅ RAG chain initialized")

                st.session_state.documents_processed = True
                status.update(
                    label="✅ Documents processed successfully!",
                    state="complete",
                    expanded=False,
                )

            except Exception as e:
                status.update(label="❌ Processing failed", state="error")
                st.error(f"Error: {str(e)}")
                st.session_state.documents_processed = False

        st.session_state.processing = False

    # Status indicator
    st.markdown("---")
    if st.session_state.documents_processed:
        st.markdown(
            '<span class="status-badge status-ready">● Ready to chat</span>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<span class="status-badge status-waiting">● Waiting for documents</span>',
            unsafe_allow_html=True,
        )

    # Clear chat button
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()


# ---------------------------------------------------------------------------
# Main chat area
# ---------------------------------------------------------------------------
st.markdown('<h1 class="main-header">AI Research Assistant</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">'
    "Upload your research papers and ask questions — answers are grounded in your documents."
    "</p>",
    unsafe_allow_html=True,
)

# Display chat history
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        # Show source documents if available
        if message["role"] == "assistant" and "sources" in message:
            with st.expander("📚 View Source Documents", expanded=False):
                for i, doc in enumerate(message["sources"], 1):
                    st.markdown(
                        f'<div class="source-doc">'
                        f"<strong>Source {i}:</strong><br>"
                        f"{doc[:500]}{'...' if len(doc) > 500 else ''}"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

# Chat input
if prompt := st.chat_input(
    "Ask a question about your documents...",
    disabled=not st.session_state.documents_processed,
):
    # Validate input
    if not prompt.strip():
        st.warning("⚠️ Please enter a valid question.")
    elif not st.session_state.rag_chain:
        st.warning("⚠️ Please upload and process documents first.")
    else:
        # Add user message to chat history
        st.session_state.chat_history.append({"role": "user", "content": prompt})

        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate answer
        with st.chat_message("assistant"):
            with st.spinner("🔍 Searching documents and generating answer..."):
                try:
                    result = ask_question(st.session_state.rag_chain, prompt)
                    answer = result["answer"]
                    source_docs = result.get("source_documents", [])

                    # Display answer
                    st.markdown(answer)

                    # Display source documents
                    source_texts = []
                    if source_docs:
                        with st.expander("📚 View Source Documents", expanded=False):
                            for i, doc in enumerate(source_docs, 1):
                                doc_content = doc.page_content
                                source_texts.append(doc_content)
                                st.markdown(
                                    f'<div class="source-doc">'
                                    f"<strong>Source {i}:</strong><br>"
                                    f"{doc_content[:500]}"
                                    f"{'...' if len(doc_content) > 500 else ''}"
                                    f"</div>",
                                    unsafe_allow_html=True,
                                )

                    # Save to chat history
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": source_texts,
                    })

                except Exception as e:
                    error_msg = f"❌ Error generating answer: {str(e)}"
                    st.error(error_msg)
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": error_msg,
                    })


# ---------------------------------------------------------------------------
# Welcome message when no documents are loaded
# ---------------------------------------------------------------------------
if not st.session_state.documents_processed and not st.session_state.chat_history:
    st.markdown("---")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 📤 Step 1")
        st.markdown("Upload your PDF research papers using the sidebar.")

    with col2:
        st.markdown("### ⚡ Step 2")
        st.markdown("Click **Process Documents** to build the knowledge base.")

    with col3:
        st.markdown("### 💬 Step 3")
        st.markdown("Ask questions and get answers grounded in your documents.")
