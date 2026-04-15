import streamlit as st
from pdf_processor import PDFProcessor
from vector_store import VectorStore
from rag_engine import RAGEngine
from dotenv import load_dotenv
load_dotenv()

st.set_page_config(page_title="DocMind AI", layout="wide")

st.title("🧠 DocMind AI")
st.caption("AI-powered document intelligence — grounded, clean, and reliable.")

# Session
if "store" not in st.session_state:
    st.session_state.store = None
if "loaded" not in st.session_state:
    st.session_state.loaded = False
if "history" not in st.session_state:
    st.session_state.history = []

# Clean display
def clean_display(text):
    text = text.replace("- ", "")
    return " ".join(text.split())

# Sidebar
with st.sidebar:
    st.header("📂 Upload")

    file = st.file_uploader("Upload PDF", type="pdf")

    if file and not st.session_state.loaded:
        with st.spinner("Processing..."):
            processor = PDFProcessor()
            text = processor.extract_text(file)
            chunks = processor.chunk_text(text)

            store = VectorStore()
            store.create_index(chunks)

            st.session_state.store = store
            st.session_state.loaded = True
            st.session_state.history = []

            st.success(f"{len(chunks)} chunks created")

    if st.button("Reset"):
        st.session_state.store = None
        st.session_state.loaded = False
        st.session_state.history = []

# Chat
query = st.chat_input("Ask something about your document...")

if query and st.session_state.store:
    rag = RAGEngine(st.session_state.store)

    with st.spinner("Analyzing document..."):
        answer, sources = rag.answer_question(query)

    st.chat_message("user").write(query)
    st.chat_message("assistant").write(answer)

    # 🔥 Show only BEST source
    if sources:
        best_chunk, best_score = sources[0]
        clean_chunk = clean_display(best_chunk)

        with st.expander("🔍 Top Source"):
            st.markdown(f"**Confidence: {best_score:.2f}**")
            st.write(clean_chunk[:300] + "...")

    st.session_state.history.append((query, answer))

# History
if st.session_state.history:
    st.markdown("---")
    st.subheader("Recent Queries")

    for q, a in reversed(st.session_state.history[-3:]):
        st.write(f"**Q:** {q}")
        st.write(f"**A:** {a}")

# Empty state
if not st.session_state.loaded:
    st.info("Upload a PDF to begin.")
