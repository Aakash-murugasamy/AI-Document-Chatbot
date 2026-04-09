import os
import streamlit as st
import faiss
import numpy as np
import google.generativeai as genai
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
import docx

# ==========================================
# 1. DIRECT CONFIGURATION
# ==========================================
st.set_page_config(page_title="ChatBot", layout="wide")

# !!! PASTE YOUR API KEY HERE !!!
api_key = "AIzaSyCBHBjw1c7P4buo3iPcg_uuj5DzFEwSP6w"

os.environ["GOOGLE_API_KEY"] = api_key
genai.configure(api_key=api_key)

st.markdown("<h1 style='text-align:center;'>🤖 AI Assistant Chatbot</h1>", unsafe_allow_html=True)

# ==========================================
# 2. INSTANT MODEL LOADER (No scanning, no waiting)
# ==========================================
@st.cache_resource
def load_llm():
    print("--- 1. ATTEMPTING CONNECTION ---")
    try:
        # We go DIRECTLY to the model we know exists. 
        # No searching. No listing. Just connect.
        model = genai.GenerativeModel('gemini-2.5-flash')
        
        print("--- 2. CONNECTED. SENDING TEST ---")
        # Quick ping to ensure it's alive
        model.generate_content("Hi") 
        
        print("--- 3. SUCCESS! ---")
        return model
    except Exception as e:
        # If the 2.5 model fails, we try the 2.0 fallback instantly
        print(f"--- ERROR: {e} ---")
        print("--- TRYING FALLBACK MODEL ---")
        try:
            return genai.GenerativeModel('gemini-2.0-flash-exp')
        except:
            st.error(f"Connection Error: {e}")
            st.stop()

llm = load_llm()

# ==========================================
# 3. FAST DOCUMENT LOADER
# ==========================================
DATA_FOLDER = "data/raw_documents"

@st.cache_resource(show_spinner="📂 Reading Files...")
def setup_vector_store():
    texts = []
    if not os.path.exists(DATA_FOLDER):
        os.makedirs(DATA_FOLDER)
        return None, None, None

    # Only look for files, don't do complex checks
    files = os.listdir(DATA_FOLDER)
    
    print(f"--- READING {len(files)} FILES ---")
    
    for file in files:
        path = os.path.join(DATA_FOLDER, file)
        try:
            if file.lower().endswith(".pdf"):
                reader = PdfReader(path)
                text = ""
                for page in reader.pages:
                    t = page.extract_text()
                    if t: text += t + "\n"
                if text: texts.append(text)
            elif file.lower().endswith(".docx"):
                doc = docx.Document(path)
                text = "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
                if text: texts.append(text)
        except:
            continue # Skip bad files silently to prevent hangs

    if not texts: return None, None, None

    print("--- BUILDING BRAIN ---")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = embedder.encode(texts, show_progress_bar=False)
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(np.array(embeddings).astype('float32'))
    
    print("--- DONE ---")
    return index, texts, embedder

index, documents, embedder = setup_vector_store()

if documents:
    st.success(f"✅ Ready: {len(documents)} documents active.")

# ==========================================
# 4. CHAT
# ==========================================
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask about your project..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Processing..."):
            if not index:
                answer = "⚠️ System Empty. Add PDFs."
            else:
                q_emb = embedder.encode([prompt])
                D, I = index.search(np.array(q_emb).astype('float32'), k=3)
                context = "\n".join([documents[i] for i in I[0] if i < len(documents)])
                
                try:
                    response = llm.generate_content(f"Context: {context[:5000]} \n Question: {prompt}")
                    answer = response.text
                except Exception as e:
                    if "429" in str(e):
                        answer = "⚠️ **Daily Limit Reached.** (Reset tomorrow or use backup key)."
                    else:
                        answer = "⚠️ Error generating response."

            st.markdown(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})