import fitz
import re
import numpy as np
import os
from google import genai
from dotenv import load_dotenv
load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


class PDFProcessor:
    def __init__(self, similarity_threshold=0.75, max_chunk_size=500):
        self.similarity_threshold = similarity_threshold
        self.max_chunk_size = max_chunk_size

    # ---------- CLEAN ----------
    def clean_text(self, text):
        text = re.sub(r'(\w)-\s+(\w)', r'\1\2', text)
        text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
        text = re.sub(r'([.,!?])([A-Za-z])', r'\1 \2', text)
        text = text.replace("ﬁ", "fi").replace("ﬂ", "fl")
        text = re.sub(r'\[\d+\]', '', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

    # ---------- EXTRACT ----------
    def extract_text(self, file):
        text = ""
        pdf = fitz.open(stream=file.read(), filetype="pdf")

        for page in pdf:
            text += page.get_text()

        return self.clean_text(text)

    # ---------- SENTENCES ----------
    def split_sentences(self, text):
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if len(s.strip()) > 20]

    # ---------- EMBEDDINGS ----------
    def embed_sentences(self, sentences):
        embeddings = []

        for i in range(0, len(sentences), 5):
            batch = sentences[i:i+5]

            res = client.models.embed_content(
                model="gemini-embedding-001",
                contents=batch
            )

            for emb in res.embeddings:
                embeddings.append(emb.values)

        return np.array(embeddings)

    # ---------- COSINE SIM ----------
    def cosine_sim(self, a, b):
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

    # ---------- SEMANTIC CHUNKING ----------
    def chunk_text(self, text):
        sentences = self.split_sentences(text)

        if not sentences:
            return []

        embeddings = self.embed_sentences(sentences)

        chunks = []
        current_chunk = [sentences[0]]
        current_vec = embeddings[0]

        for i in range(1, len(sentences)):
            sim = self.cosine_sim(current_vec, embeddings[i])

            # 🔥 if meaning shifts → new chunk
            if sim < self.similarity_threshold or len(" ".join(current_chunk)) > self.max_chunk_size:
                chunks.append(" ".join(current_chunk))
                current_chunk = [sentences[i]]
                current_vec = embeddings[i]
            else:
                current_chunk.append(sentences[i])
                current_vec = (current_vec + embeddings[i]) / 2

        if current_chunk:
            chunks.append(" ".join(current_chunk))

        # Final clean
        chunks = [c for c in chunks if len(c) > 80]

        return chunks[:50]
