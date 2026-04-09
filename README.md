# AI Document Chatbot

An AI-powered document chatbot that enables natural language querying over uploaded documents using Retrieval-Augmented Generation (RAG) and Google Gemini.

## Features

- **Conversational QA** — Ask questions about your documents in plain English
- **RAG Pipeline** — Retrieves the most relevant document chunks before generating answers
- **Semantic Search** — Uses vector embeddings and FAISS for similarity-based retrieval
- **Prompt Engineering** — Optimized prompts for accurate, context-aware responses
- **Document Automation** — Automated extraction and retrieval from uploaded files

## Tech Stack

| Layer | Technology |
|---|---|
| LLM | Google Gemini API |
| Embeddings | Sentence Transformers |
| Vector Store | FAISS |
| NLP | LangChain / custom pipeline |
| Language | Python |

## How It Works

1. **Ingest** — Upload a document (PDF, TXT, etc.)
2. **Embed** — Document is chunked and converted to vector embeddings
3. **Index** — Embeddings are stored in a FAISS vector index
4. **Query** — User asks a question; the query is embedded and matched against the index
5. **Generate** — Top-k relevant chunks are passed to Gemini with a prompt to generate the answer

## Getting Started

### Prerequisites

```bash
Python 3.9+
Google Gemini API key
```

### Installation

```bash
git clone https://github.com/your-username/ai-document-chatbot.git
cd ai-document-chatbot
pip install -r requirements.txt
```


### Run

```bash
python app.py
```

## Project Structure

```
ai-document-chatbot/
├── app.py               # Main application entry point
├── embedder.py          # Document embedding logic
├── retriever.py         # FAISS-based semantic search
├── chatbot.py           # Gemini LLM integration & prompt engineering
├── requirements.txt
└── README.md
```

## Future Improvements

- Support for multi-document querying
- Chat history / memory across sessions
- Web UI with file upload support
- Support for additional LLMs (OpenAI, Claude)
