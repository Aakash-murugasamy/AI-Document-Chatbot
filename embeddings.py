"""
THIS FILE: embeddings.py

WHAT THIS FILE DOES:
- Converts text into numerical vectors (embeddings)

WHY:
- Computers cannot compare text directly
- Embeddings allow semantic similarity search
"""

from sentence_transformers import SentenceTransformer

def load_embedding_model(model_name):
    return SentenceTransformer(model_name)

def embed_texts(model, texts):
    return model.encode(texts)
