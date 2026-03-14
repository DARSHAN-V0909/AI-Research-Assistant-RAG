# 🔬 AI Research Assistant (RAG)

An AI-powered research assistant that answers questions from uploaded PDF documents using **Retrieval Augmented Generation (RAG)**. All answers are grounded strictly in the content of your uploaded documents.

---

## 🏗️ Architecture

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  PDF Upload  │────▶│ Text Extract │────▶│  Chunking    │
│  (Streamlit) │     │  (PyPDF2)    │     │ (LangChain)  │
└──────────────┘     └──────────────┘     └──────┬───────┘
                                                 │
                                                 ▼
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│   Answer     │◀────│  LLM Chain   │◀────│ FAISS Vector │
│  (Streamlit) │     │ (LangChain)  │     │    Store     │
└──────────────┘     └──────────────┘     └──────────────┘
```

**Pipeline Flow:**
1. **Upload** — PDFs are uploaded via the Streamlit sidebar.
2. **Extract** — Text is extracted from each PDF using PyPDF2.
3. **Chunk** — Text is split into overlapping chunks for better retrieval.
4. **Embed** — Chunks are converted to vector embeddings using HuggingFace (`all-MiniLM-L6-v2`).
5. **Store** — Embeddings are indexed in a FAISS vector database.
6. **Query** — User questions trigger a similarity search over the vector store.
7. **Generate** — Retrieved context is sent to the LLM, which generates an answer grounded in the documents.

---

## 🛠️ Tech Stack

| Component       | Technology                             |
|----------------|----------------------------------------|
| UI             | Streamlit                              |
| RAG Pipeline   | LangChain                              |
| Vector Store   | FAISS                                  |
| Embeddings     | HuggingFace (`all-MiniLM-L6-v2`)      |
| LLM (Option 1) | HuggingFace (`google/flan-t5-base`)   |
| LLM (Option 2) | Ollama (`llama3`)                     |
| PDF Parsing    | PyPDF2                                 |

---

## 📂 Project Structure

```
AI-Research-Assistant-RAG/
│
├── app.py                  # Streamlit UI — chat interface & controls
├── rag_pipeline.py         # RAG chain — retrieval + generation
├── document_loader.py      # PDF text extraction
├── vector_store.py         # FAISS vector database management
├── llm_model.py            # LLM initialization (HuggingFace / Ollama)
│
├── utils/
│   ├── __init__.py
│   └── text_splitter.py    # Text chunking with LangChain
│
├── data/                   # (gitignored) working directory for data
│
├── requirements.txt        # Python dependencies
├── README.md               # This file
└── .gitignore
```

---

## 🚀 Installation

### Prerequisites

- Python 3.9 or higher
- (Optional) [Ollama](https://ollama.ai) if using the Ollama LLM backend

### Steps

1. **Clone the repository**
   ```bash
   git clone https://github.com/your-username/AI-Research-Assistant-RAG.git
   cd AI-Research-Assistant-RAG
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate        # Linux / macOS
   venv\Scripts\activate           # Windows
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **(Optional) Set up Ollama**
   ```bash
   # Install Ollama from https://ollama.ai
   ollama pull llama3
   ```

---

## 💡 Usage

### Start the application

```bash
streamlit run app.py
```

### Using the app

1. **Select LLM Provider** — Choose between HuggingFace (no setup needed) or Ollama (requires local server).
2. **Upload PDFs** — Use the sidebar file uploader to add one or more PDF research papers.
3. **Process Documents** — Click the "🚀 Process Documents" button to extract text, create embeddings, and initialize the RAG chain.
4. **Ask Questions** — Type your question in the chat input. The assistant will answer strictly based on the uploaded document content.
5. **View Sources** — Expand the "📚 View Source Documents" section under each answer to see the retrieved context.

---

## ⚠️ Notes

- **First Run**: The first time you use HuggingFace mode, the embedding model and LLM will be downloaded automatically (~1 GB). Subsequent runs use the cached models.
- **Ollama Mode**: Ensure the Ollama server is running (`ollama serve`) before selecting the Ollama provider.
- **Memory**: Processing large PDFs requires adequate RAM. For best results, use PDFs under 100 pages each.
- **Scanned PDFs**: This tool extracts text-based content only. Scanned / image-based PDFs will not work without OCR preprocessing.

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).