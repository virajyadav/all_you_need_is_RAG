# All You Need Is RAG

A small Python project for experimenting with retrieval-augmented generation (RAG). It loads local text or PDF documents, splits them into chunks, creates sentence-transformer embeddings, stores them in ChromaDB, retrieves relevant context, and uses Groq-hosted chat models to generate answers.

## Features

- Load text files and PDFs with LangChain community loaders.
- Split PDF content into overlapping chunks.
- Generate embeddings with `sentence-transformers`.
- Persist and query vectors with ChromaDB.
- Retrieve relevant chunks for a question.
- Generate final answers with Groq via `langchain-groq`.

## Project Structure

```text
.
├── document.py        # Example text and PDF loading
├── embedding.py       # SentenceTransformer embedding manager
├── vector.py          # ChromaDB vector store wrapper
├── pdf_loader.py      # PDF ingestion, chunking, embedding, and indexing
├── rag_retriver.py    # Query retrieval from the vector store
├── llm_retriver.py    # Groq LLM wrapper
├── simple_rag.py      # End-to-end RAG example
├── data/
│   ├── text_files/    # Example text documents
│   ├── pdf/           # Put local PDFs here
│   └── vector_store/  # Generated ChromaDB files, ignored by git
└── requirements.txt
```

## Requirements

- Python 3.10 or newer
- A Groq API key for answer generation

## Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a local `.env` file:

```bash
GROQ_API_KEY=your_groq_api_key_here
```

The `.env` file is intentionally ignored by git.

## Usage

Add PDF files to `data/pdf/`, then build the vector store:

```bash
python pdf_loader.py
```

Run retrieval:

```bash
python rag_retriver.py
```

Run the simple end-to-end RAG example:

```bash
python simple_rag.py
```

## Notes

- `data/vector_store/` is generated locally by ChromaDB and is not committed.
- PDF files in `data/pdf/` are ignored so large or private documents are not published by mistake.
- Keep API keys and other secrets in `.env`, never in source files.
