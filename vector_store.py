from google import genai
import numpy as np
import faiss
import time
import os
import pickle
import hashlib
from dotenv import load_dotenv
load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

class VectorStore:
    def __init__(self):
        self.index = None
        self.chunks = []

    def _get_hash(self, chunks):
        return hashlib.md5("".join(chunks).encode()).hexdigest()

    def embed_texts(self, texts):
        texts = [t for t in texts if t and len(t.strip()) > 10]

        embeddings = []
        batch_size = 5

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]

            res = client.models.embed_content(
                model="gemini-embedding-001",
                contents=batch
            )

            for emb in res.embeddings:
                embeddings.append(emb.values)

            time.sleep(1.2)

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
