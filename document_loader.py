"""
THIS FILE: document_loader.py

WHAT THIS FILE DOES:
- Reads PDF and DOCX files
- Extracts raw text

WHY:
- Chatbot must understand user documents
"""

import os
from pypdf import PdfReader
import docx

def load_documents(folder_path):
    documents = []

    for file in os.listdir(folder_path):
        file_path = os.path.join(folder_path, file)

        if file.endswith(".pdf"):
            reader = PdfReader(file_path)
            text = ""
            for page in reader.pages:
                text += page.extract_text()
            documents.append(text)

        elif file.endswith(".docx"):
            doc = docx.Document(file_path)
            text = " ".join([para.text for para in doc.paragraphs])
            documents.append(text)

    return documents
