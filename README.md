# GenAI RAG Pipeline

This repository implements a modular Retrieval-Augmented Generation (RAG) pipeline for PDF documents using LangChain and Chroma.

## Features

- Parse PDF files and split them into embedding-friendly chunks
- Store embeddings in a persistent Chroma database
- Use a LangChain retrieval chain to answer questions against PDF content
- Modular design with separate parser, vector store, and QA pipeline modules

## Requirements

- Python 3.12+
- `python-dotenv` for loading credentials from `.env`
- `GROQ_API_KEY` for Groq model usage
- `OPENAI_API_KEY` for OpenAI model fallback

## Installation

Install or update dependencies in your virtual environment:

```bash
python -m ensurepip --upgrade
python -m pip install -r requirements.txt
```

Or install directly from the project:

```bash
python -m pip install .
```

## Usage

Set your API keys in `.env` first:

```bash
GROQ_API_KEY=your_groq_api_key
OPENAI_API_KEY=your_openai_api_key
PERSIST_DIR=./chroma_db
CHAT_MODEL_NAME=groq
EMBEDDINGS_MODEL_NAME=sentence-transformers/all-MiniLM-L6-v2
```

Ingest a PDF into Chroma:

```bash
python main.py --pdf path/to/document.pdf
```

Run a query against the stored PDF embeddings:

```bash
python main.py --query "What is the main topic of the document?"
```

Ingest and query in a single command:

```bash
python main.py --pdf path/to/document.pdf --query "Summarize the document."
```

## Configuration

- `--persist-dir`: directory for Chroma data storage (default: `chroma_db`)
- `--collection-name`: Chroma collection name (default: `pdf_documents`)
- `--embeddings-model-name`: HuggingFace embeddings model name
- `--chat-model-name`: chat model name for the RAG step (default: `groq`)

You can also configure defaults with `.env`:

```bash
GROQ_API_KEY=your_groq_api_key
OPENAI_API_KEY=your_openai_api_key
PERSIST_DIR=./chroma_db
CHAT_MODEL_NAME=groq
EMBEDDINGS_MODEL_NAME=sentence-transformers/all-MiniLM-L6-v2
```
