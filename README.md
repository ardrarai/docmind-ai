# 🧠 DocMind AI

Turn your documents into something you can actually talk to.

DocMind AI lets you upload a PDF and ask questions about it — and get answers that are grounded in the document, not made up.

---

## 🚀 What it does

- Upload any PDF
- Ask questions in plain language
- Get clear, accurate answers
- See exactly where the answer came from

No digging through pages. No guessing.

---

## 🎯 Who it's for

- Students working with notes or research papers
- Anyone dealing with large documents
- People who want quick answers instead of scrolling endlessly

---

## 🧩 How it works (simple idea)

1. Your document is broken into meaningful chunks
2. The system finds the most relevant parts
3. The answer is generated only from those parts

This keeps responses grounded and reliable.

---

## ⚙️ Tech (kept minimal on purpose)

- Python
- Streamlit
- FAISS (vector search)
- Google Gemini (LLM + embeddings)

---

## 💻 Run locally

```bash
git clone https://github.com/YOUR_USERNAME/docmind-ai.git
cd docmind-ai
pip install -r requirements.txt
streamlit run app.py
```
