# Local Engineering Spec & QA RAG Assistant

A privacy-first Retrieval-Augmented Generation (RAG) web application that answers questions strictly from uploaded technical specifications and QA guidelines using local LLMs.

## Tech Stack
- Frontend UI: Streamlit
- Orchestration & Chunking: LangChain
- Vector Database & Embeddings: FAISS + nomic-embed-text (via Ollama)
- Local LLM Inference: Llama 3.2 1B (via Ollama)

## How to Run Locally
    ollama pull llama3.2:1b
    ollama pull nomic-embed-text
    pip install streamlit langchain-ollama langchain-community langchain-text-splitters faiss-cpu
    streamlit run app.py
