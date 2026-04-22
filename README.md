# PDF Q&A with Groq (Multi-step RAG)

A simple AI application that lets you upload a PDF and ask questions about it.

The app uses a multi-step pipeline:
1. Retrieve relevant chunks from the PDF
2. Summarise the content
3. Generate answers using an LLM

## Tech Stack

- LangChain (LCEL)
- Groq (LLM)
- FAISS (vector store)
- Streamlit (UI)

---

## Features

- Upload PDF and chat with it
- Retrieval-based answers (RAG)
- Multi-step pipeline (retrieve → summarise → answer)
- Fast responses using Groq

---

## Installation

```bash
pip install -r requirements.txt