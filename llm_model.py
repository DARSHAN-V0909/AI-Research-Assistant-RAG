"""
llm_model.py
------------
Provides LLM (Large Language Model) initialization for the RAG pipeline.
Supports two backends:
  1. Ollama  — for locally-hosted models (e.g., llama3, mistral).
  2. HuggingFace — for transformer models run via the transformers library.
"""

from langchain_huggingface import HuggingFacePipeline
from langchain_ollama import OllamaLLM


# ---------------------------------------------------------------------------
# Default model identifiers
# ---------------------------------------------------------------------------
OLLAMA_MODEL = "llama3"
HUGGINGFACE_MODEL = "google/flan-t5-base"


def get_llm(provider: str = "huggingface"):
    """
    Initialize and return an LLM based on the chosen provider.

    Args:
        provider: Either "ollama" or "huggingface".
            - "ollama": Connects to a locally running Ollama server.
                        Requires Ollama to be installed and the model pulled.
            - "huggingface": Loads a HuggingFace model locally using the
                             transformers pipeline. No API key required.

    Returns:
        A LangChain-compatible LLM instance.

    Raises:
        ValueError: If an unsupported provider is specified.
        ConnectionError: If Ollama server is not reachable.
    """
    provider = provider.lower().strip()

    if provider == "ollama":
        return _get_ollama_llm()
    elif provider == "huggingface":
        return _get_huggingface_llm()
    else:
        raise ValueError(
            f"Unsupported LLM provider: '{provider}'. "
            "Choose either 'ollama' or 'huggingface'."
        )


def _get_ollama_llm():
    """
    Initialize an Ollama-backed LLM.

    Requires:
        - Ollama installed and running locally (https://ollama.ai)
        - The model pulled: `ollama pull llama3`

    Returns:
        An OllamaLLM instance.
    """
    try:
        llm = OllamaLLM(
            model=OLLAMA_MODEL,
            temperature=0.3,        # Low temperature for factual answers
            num_predict=512,         # Max tokens to generate
        )
        return llm

    except Exception as e:
        raise ConnectionError(
            f"Failed to connect to Ollama. Make sure Ollama is running "
            f"and the model '{OLLAMA_MODEL}' is pulled.\n"
            f"Install Ollama: https://ollama.ai\n"
            f"Pull model: ollama pull {OLLAMA_MODEL}\n"
            f"Error: {str(e)}"
        )


def _get_huggingface_llm():
    """
    Initialize a HuggingFace pipeline-backed LLM.

    Uses google/flan-t5-base — a lightweight, instruction-tuned model
    that runs well on CPU and produces decent answers for RAG tasks.

    Returns:
        A HuggingFacePipeline instance.
    """
    try:
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

        tokenizer = AutoTokenizer.from_pretrained(HUGGINGFACE_MODEL)
        model = AutoModelForSeq2SeqLM.from_pretrained(HUGGINGFACE_MODEL)

        pipe = pipeline(
            "text2text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=256,
            do_sample=False,
        )

        llm = HuggingFacePipeline(pipeline=pipe)
        return llm

    except Exception as e:
        raise RuntimeError(
            f"Failed to load HuggingFace model '{HUGGINGFACE_MODEL}'. "
            f"Ensure you have enough memory and the model is accessible.\n"
            f"Error: {str(e)}"
        )
