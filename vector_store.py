import numpy as np
import faiss
import time
import os
import pickle
import hashlib
import streamlit as st
from google import genai
from dotenv import load_dotenv

load_dotenv()


def get_client():
    api_key = os.getenv("GEMINI_API_KEY") or st.secrets["GEMINI_API_KEY"]
    return genai.Client(api_key=api_key)


class VectorStore:
    def __init__(self):
        self.index = None
        self.chunks = []

    def _get_hash(self, chunks):
        return hashlib.md5("".join(chunks).encode()).hexdigest()

    def embed_texts(self, texts):
        client = get_client()

        texts = [t for t in texts if t and len(t.strip()) > 10]

        embeddings = []
        batch_size = 20  # 🔥 bigger batch = fewer calls

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]

            for attempt in range(3):
                try:
                    res = client.models.embed_content(
                        model="gemini-embedding-001",
                        contents=batch
                    )

                    for emb in res.embeddings:
                        embeddings.append(emb.values)

                    break

                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(2)

            time.sleep(1.5)  # 🔥 prevent rate limit

        return np.array(embeddings).astype("float32")

    def create_index(self, chunks):
        self.chunks = chunks

        cache_file = "embeddings_cache.pkl"
        current_hash = self._get_hash(chunks)

        if os.path.exists(cache_file):
            with open(cache_file, "rb") as f:
                data = pickle.load(f)

            if data["hash"] == current_hash:
                embeddings = data["embeddings"]
            else:
                embeddings = self.embed_texts(chunks)
                with open(cache_file, "wb") as f:
                    pickle.dump({"hash": current_hash, "embeddings": embeddings}, f)
        else:
            embeddings = self.embed_texts(chunks)
            with open(cache_file, "wb") as f:
                pickle.dump({"hash": current_hash, "embeddings": embeddings}, f)

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(embeddings)

    def search(self, query, k=3):
        query_vec = self.embed_texts([query])

        D, I = self.index.search(query_vec, k)

        results = []
        for idx, i in enumerate(I[0]):
            score = float(1 / (1 + D[0][idx]))
            results.append((self.chunks[i], score))

        return results
