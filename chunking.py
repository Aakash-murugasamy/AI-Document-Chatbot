"""
THIS FILE: chunking.py

WHAT THIS FILE DOES:
- Splits long text into smaller chunks

WHY:
- LLMs cannot handle very long text at once
- Smaller chunks improve search accuracy
"""

def chunk_text(text, chunk_size=500, overlap=100):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap

    return chunks
