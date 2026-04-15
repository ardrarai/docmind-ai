from google import genai
import os
from dotenv import load_dotenv
load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

class RAGEngine:
    def __init__(self, vector_store):
        self.vector_store = vector_store

    def answer_question(self, query):
        results = self.vector_store.search(query)
        chunks = [r[0] for r in results]

        context = "\n\n".join(chunks)

        prompt = f"""
You are a document-based assistant.

Answer ONLY using the provided context.

Context:
{context}

Question:
{query}

Rules:
- No external knowledge
- If unsure: say "Not found in document"
- Provide a clear 2–4 sentence explanation
- Be informative, not just keywords
"""

        response = client.models.generate_content(
            model="gemini-flash-latest",
            contents=prompt
        )

        if not response.text:
            return "Not found in document", []

        return response.text, results
