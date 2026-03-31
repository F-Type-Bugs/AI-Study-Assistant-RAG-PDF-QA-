import re
import numpy as np
import streamlit as st
import PyPDF2

from sentence_transformers import SentenceTransformer
from transformers import pipeline

# -------------------------
# Page config
# -------------------------
st.set_page_config(
    page_title="AI Study Assistant",
    page_icon="📘",
    layout="wide"
)

# -------------------------
# CSS
# -------------------------
st.markdown("""
<style>
.stApp {
    background:
        radial-gradient(circle at top left, rgba(59,130,246,0.16), transparent 30%),
        radial-gradient(circle at top right, rgba(168,85,247,0.14), transparent 28%),
        linear-gradient(135deg, #020617 0%, #081226 45%, #030712 100%);
    color: #e5e7eb;
}
.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}
[data-testid="stHeader"] {
    background: transparent;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(15,23,42,0.95), rgba(2,6,23,0.98));
    border-right: 1px solid rgba(255,255,255,0.08);
}
[data-testid="stSidebar"] * {
    color: #e5e7eb !important;
}
.hero-box {
    background: linear-gradient(135deg, rgba(37,99,235,0.95), rgba(124,58,237,0.95));
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 28px;
    padding: 34px 36px;
    box-shadow: 0 20px 60px rgba(0,0,0,0.35);
    margin-bottom: 26px;
}
.hero-title {
    font-size: 2.9rem;
    font-weight: 800;
    color: white;
    margin: 0 0 8px 0;
}
.hero-subtitle {
    font-size: 1.05rem;
    color: #e0e7ff;
    margin: 0;
}
.stat-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 14px;
    margin-bottom: 22px;
}
.stat-card {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.09);
    border-radius: 18px;
    padding: 16px 18px;
    backdrop-filter: blur(10px);
    box-shadow: 0 10px 30px rgba(0,0,0,0.20);
}
.stat-label {
    color: #94a3b8;
    font-size: 0.83rem;
    margin-bottom: 4px;
}
.stat-value {
    color: #f8fafc;
    font-size: 1rem;
    font-weight: 700;
}
.glass-card {
    background: rgba(255,255,255,0.055);
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 22px;
    padding: 22px;
    box-shadow: 0 12px 35px rgba(0,0,0,0.25);
    backdrop-filter: blur(10px);
    margin-bottom: 18px;
}
.section-title {
    font-size: 1.1rem;
    font-weight: 700;
    color: #f8fafc;
    margin-bottom: 14px;
}
label, .stMarkdown p, .stFileUploader label, .stTextInput label {
    color: #cbd5e1 !important;
}
[data-testid="stFileUploaderDropzone"] {
    background: rgba(255,255,255,0.04) !important;
    border: 1px dashed rgba(255,255,255,0.18) !important;
    border-radius: 18px !important;
    padding: 8px !important;
}
[data-testid="stFileUploader"] * {
    color: #e5e7eb !important;
}
.stTextInput input {
    background: rgba(15,23,42,0.85) !important;
    color: #f8fafc !important;
    border-radius: 14px !important;
    border: 1px solid rgba(148,163,184,0.35) !important;
    padding: 0.8rem 1rem !important;
}
.stTextInput input::placeholder {
    color: #94a3b8 !important;
}
.stButton > button {
    width: 100%;
    border-radius: 14px;
    border: none;
    color: white;
    font-weight: 700;
    padding: 0.78rem 1rem;
    background: linear-gradient(135deg, #2563eb, #7c3aed);
    box-shadow: 0 10px 28px rgba(37,99,235,0.25);
}
.stButton > button:hover {
    color: white;
    background: linear-gradient(135deg, #1d4ed8, #6d28d9);
}
.answer-card {
    background: linear-gradient(135deg, rgba(16,185,129,0.95), rgba(5,150,105,0.95));
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 20px;
    padding: 22px;
    color: white;
    line-height: 1.75;
    box-shadow: 0 14px 36px rgba(0,0,0,0.28);
}
.context-card {
    background: rgba(15,23,42,0.70);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 18px;
    padding: 18px;
    color: #dbeafe;
    line-height: 1.7;
    white-space: pre-wrap;
}
.score-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 14px;
    padding: 12px 14px;
    color: #cbd5e1;
    margin-top: 10px;
}
[data-testid="stInfo"] {
    background: rgba(59,130,246,0.12) !important;
    border: 1px solid rgba(59,130,246,0.22) !important;
    border-radius: 16px !important;
    color: #dbeafe !important;
}
[data-testid="stError"] {
    border-radius: 16px !important;
}

[data-testid="stFileUploader"] button {
    background: #1e293b !important;
    color: #ffffff !important;
    border: 1px solid rgba(255,255,255,0.2) !important;
}

</style>
""", unsafe_allow_html=True)

# -------------------------
# Helpers
# -------------------------
def extract_text_from_pdf(uploaded_file) -> str:
    text = ""
    try:
        reader = PyPDF2.PdfReader(uploaded_file)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    except Exception:
        return ""
    return text

def clean_text(text: str) -> str:
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def split_sentences(text: str) -> list[str]:
    return re.split(r'(?<=[.!?])\s+', text)

def chunk_sentences(text: str, chunk_size: int = 4, overlap: int = 1) -> list[str]:
    sentences = [s.strip() for s in split_sentences(text) if s.strip()]
    chunks = []

    step = max(1, chunk_size - overlap)
    for i in range(0, len(sentences), step):
        chunk = " ".join(sentences[i:i + chunk_size]).strip()
        if chunk:
            chunks.append(chunk)

    return chunks

def cosine_similarity(query_vec: np.ndarray, doc_vecs: np.ndarray) -> np.ndarray:
    query_norm = np.linalg.norm(query_vec) + 1e-10
    doc_norms = np.linalg.norm(doc_vecs, axis=1) + 1e-10
    return np.dot(doc_vecs, query_vec) / (doc_norms * query_norm)

def retrieve_top_chunks(chunks: list[str], query: str, embedder, top_k: int = 3):
    if not chunks:
        return [], []

    chunk_embeddings = embedder.encode(
        chunks,
        convert_to_numpy=True,
        normalize_embeddings=False
    )
    query_embedding = embedder.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=False
    )[0]

    scores = cosine_similarity(query_embedding, chunk_embeddings)
    top_indices = np.argsort(scores)[::-1][:top_k]

    top_chunks = [chunks[i] for i in top_indices]
    top_scores = [float(scores[i]) for i in top_indices]

    return top_chunks, top_scores

def build_context(top_chunks: list[str], max_chars: int = 2000) -> str:
    context = "\n\n".join(top_chunks)
    return context[:max_chars].strip()

# -------------------------
# Cached models
# -------------------------
@st.cache_resource
def load_embedder():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

@st.cache_resource
def load_qa_pipeline():
    return pipeline(
        "question-answering",
        model="deepset/tinyroberta-squad2",
        tokenizer="deepset/tinyroberta-squad2"
    )

embedder = load_embedder()
qa_pipe = load_qa_pipeline()

# -------------------------
# Sidebar
# -------------------------
with st.sidebar:
    st.markdown("## 📚 About")
    st.write("**AI Study Assistant** lets students upload PDFs and ask grounded questions from the content.")
    st.markdown("### Workflow")
    st.write("1. Upload PDF")
    st.write("2. Extract & clean text")
    st.write("3. Split into chunks")
    st.write("4. Semantic retrieval")
    st.write("5. Extract answer")
    st.markdown("### Retrieval Model")
    # st.code("all-MiniLM-L6-v2")
    st.markdown(
    '<div style="background:#0f172a;padding:10px;border-radius:10px;color:white;">all-MiniLM-L6-v2</div>',
    unsafe_allow_html=True
)
    st.markdown("### QA Model")
    # st.code("deepset/tinyroberta-squad2")
    st.markdown(
    '<div style="background:#0f172a;padding:10px;border-radius:10px;color:white;">deepset/tinyroberta-squad2</div>',
    unsafe_allow_html=True
)
    st.markdown("### Type")
    st.write("Semantic RAG-style PDF QA")

# -------------------------
# Hero
# -------------------------
st.markdown("""
<div class="hero-box">
    <div class="hero-title">AI Study Assistant</div>
    <p class="hero-subtitle">Upload your PDF, ask smart questions, and get grounded answers from your study material.</p>
</div>
""", unsafe_allow_html=True)

# -------------------------
# Stats
# -------------------------
st.markdown("""
<div class="stat-grid">
    <div class="stat-card">
        <div class="stat-label">Mode</div>
        <div class="stat-value">PDF Question Answering</div>
    </div>
    <div class="stat-card">
        <div class="stat-label">Retrieval</div>
        <div class="stat-value">Semantic Embeddings</div>
    </div>
    <div class="stat-card">
        <div class="stat-label">Best For</div>
        <div class="stat-value">Notes, Books, Study PDFs</div>
    </div>
</div>
""", unsafe_allow_html=True)

# -------------------------
# Layout
# -------------------------
left_col, right_col = st.columns([1.08, 0.92], gap="large")

answer = None
context = None
top_chunks = []
top_scores = []
confidence = None

with left_col:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">📄 Upload Study PDF</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])
    st.caption("Use a text-based PDF for best results. Scanned PDFs may need OCR.")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">❓ Ask a Question</div>', unsafe_allow_html=True)
    user_question = st.text_input(
        "Type your question here...",
        placeholder="e.g. What are the three principles of the CIA triad?"
    )
    ask_btn = st.button("Ask AI")
    st.markdown('</div>', unsafe_allow_html=True)

    if ask_btn:
        if not uploaded_file:
            st.error("Please upload a PDF first.")
        elif not user_question.strip():
            st.error("Please enter a question.")
        else:
            with st.spinner("Reading PDF, retrieving relevant context, and extracting answer..."):
                pdf_text = extract_text_from_pdf(uploaded_file)
                pdf_text = clean_text(pdf_text)

                if not pdf_text:
                    st.error("Could not extract readable text from this PDF.")
                else:
                    chunks = chunk_sentences(pdf_text, chunk_size=4, overlap=1)

                    if not chunks:
                        st.error("No valid text chunks were created from the PDF.")
                    else:
                        top_chunks, top_scores = retrieve_top_chunks(
                            chunks,
                            user_question,
                            embedder,
                            top_k=3
                        )
                        context = build_context(top_chunks, max_chars=2200)

                        if not context:
                            answer = "Could not find enough relevant context in the PDF."
                            confidence = 0.0
                        else:
                            try:
                                qa_result = qa_pipe(
                                    question=user_question,
                                    context=context
                                )
                                answer = qa_result.get("answer", "").strip()
                                confidence = float(qa_result.get("score", 0.0))

                                if not answer or answer.lower() == "[cls]":
                                    answer = "Not found in context."
                            except Exception as e:
                                st.error(f"QA model error: {e}")

with right_col:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">✨ AI Answer</div>', unsafe_allow_html=True)

    if answer:
        st.markdown(f'<div class="answer-card">{answer}</div>', unsafe_allow_html=True)
        if confidence is not None:
            st.markdown(
                f'<div class="score-card"><b>Confidence:</b> {confidence:.3f}</div>',
                unsafe_allow_html=True
            )
    else:
        st.info("Upload a PDF and ask a question to get started.")

    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">🧠 Context Used</div>', unsafe_allow_html=True)

    if context:
        st.markdown(f'<div class="context-card">{context}</div>', unsafe_allow_html=True)
        if top_scores:
            st.write("Top retrieval scores:")
            for i, score in enumerate(top_scores, start=1):
                st.write(f"{i}. {score:.3f}")
    else:
        st.write("Relevant context from the PDF will appear here.")

    st.markdown('</div>', unsafe_allow_html=True)