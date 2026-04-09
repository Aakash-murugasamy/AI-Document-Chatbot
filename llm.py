"""
FILE: models/llm.py
========================================
Local LLM using HuggingFace (Long Answers)

WHY THIS MODEL:
- flan-t5-large gives MUCH longer explanations
- Free
- No API key
- Good for education & RAG
"""

from transformers import pipeline

# Load a stronger model for detailed answers
generator = pipeline(
    "text2text-generation",
    model="google/flan-t5-large",
    max_length=1024,   # allows long output
    temperature=0.7
)

def ask_llm(prompt: str) -> str:
    """
    Generate a detailed answer from the local LLM
    """
    response = generator(prompt)
    return response[0]["generated_text"]
