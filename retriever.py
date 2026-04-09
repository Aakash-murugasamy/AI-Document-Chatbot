"""
THIS FILE: retriever.py

WHAT THIS FILE DOES:
- Stores embeddings in FAISS
- Searches similar document chunks

WHY:
- Enables fast semantic search
"""

import faiss
import numpy as np
import os
import pickle

def create_faiss_index(embeddings):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    return index

def save_index(index, chunks, path):
    os.makedirs(path, exist_ok=True)
    faiss.write_index(index, f"{path}/index.faiss")
    with open(f"{path}/chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)

def load_index(path):
    index = faiss.read_index(f"{path}/index.faiss")
    with open(f"{path}/chunks.pkl", "rb") as f:
        chunks = pickle.load(f)
    return index, chunks

def search(index, chunks, query_embedding, top_k=3):
    distances, indices = index.search(
        np.array([query_embedding]), top_k
    )
    return [chunks[i] for i in indices[0]]
