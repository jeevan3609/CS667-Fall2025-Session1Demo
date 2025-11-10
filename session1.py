import os
import sys
import json
from typing import List, Tuple
import math

def ensure_packages():
    try:
        import importlib
        importlib.import_module("streamlit")
        importlib.import_module("requests")
    except Exception:
        print("Installing required packages...")
        os.system("pip install --quiet streamlit sentence-transformers numpy scikit-learn requests")

SAMPLE_DOCS = [
    {"id": "d1", "text": "Practical Data Science covers reproducible workflows, GitHub, and cloud notebooks."},
    {"id": "d2", "text": "Streamlit is a simple way to build a web UI around Python functions for demos."},
    {"id": "d3", "text": "Observability for ML includes metrics, traces, and logs. Keep latency and error monitoring."},
    {"id": "d4", "text": "Retrieval-Augmented Generation (RAG) mixes a retriever with a generative model to ground outputs."},
]

def embed_texts(texts: List[str]):
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        vecs = model.encode(texts, convert_to_numpy=True)
        return vecs.tolist()
    except Exception:
        import numpy as np
        vecs = []
        for t in texts:
            a = [ord(c) for c in t[:200]]
            vec = np.zeros(128)
            for i, v in enumerate(a):
                vec[i % 128] += (v % 97)
            if vec.sum() != 0:
                vec = vec / (np.linalg.norm(vec) + 1e-9)
            vecs.append(vec.tolist())
        return vecs

def cosine_sim(a, b):
    import numpy as np
    a = np.array(a); b = np.array(b)
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
    return float((a @ b) / denom)

class SimpleVectorStore:
    def __init__(self, docs):
        self.ids = [d["id"] for d in docs]
        self.texts = [d["text"] for d in docs]
        self.embs = embed_texts(self.texts)
    def query(self, q_text, top_k=2):
        q_emb = embed_texts([q_text])[0]
        sims = [cosine_sim(q_emb, e) for e in self.embs]
        ranked = sorted(zip(self.ids, self.texts, sims), key=lambda x: x[2], reverse=True)
        return ranked[:top_k]

def call_openai_completion(prompt: str):
    import os, requests
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        return "OPENAI_API_KEY not set. Please set it in environment and re-run."
    url = "https://api.openai.com/v1/chat/completions"
    headers = {"Authorization": f"Bearer {key}"}
    body = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 256,
        "temperature": 0.2,
    }
    r = requests.post(url, headers=headers, json=body, timeout=20)
    if r.status_code != 200:
        return f"OpenAI API error {r.status_code}: {r.text}"
    data = r.json()
    return data["choices"][0]["message"]["content"].strip()

def run_streamlit_app():
    import streamlit as st
    st.title("Mini RAG demo — Streamlit (Colab friendly)")
    st.write("This demo runs a tiny in-memory retriever + optional OpenAI completion.")
    store = SimpleVectorStore(SAMPLE_DOCS)
    query = st.text_input("Ask a question", "What is RAG?")
    k = st.slider("Top-k retrieved docs", 1, 4, 2)
    if st.button("Retrieve + Answer"):
        with st.spinner("Retrieving..."):
            hits = store.query(query, top_k=k)
            st.subheader("Retrieved docs:")
            for hid, txt, sim in hits:
                st.markdown(f"- **{hid}** (score {sim:.3f}): {txt}")
            context = "\n\n".join([f"{hid}: {txt}" for hid, txt, _ in hits])
            prompt = f"Context:\n{context}\n\nQuestion: {query}\nAnswer concisely."
            st.subheader("Generated answer:")
            ans = call_openai_completion(prompt)
            st.write(ans)

if __name__ == "__main__":
    ensure_packages()
    run_streamlit_app()
