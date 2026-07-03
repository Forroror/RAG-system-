"""
╔══════════════════════════════════════════════════════════════════════════════╗
║         Enterprise RAG Document Intelligence Engine                         ║
║         Built with: Streamlit · LangChain · FAISS · OpenAI / Gemini        ║
╚══════════════════════════════════════════════════════════════════════════════╝

Usage:
    streamlit run rag_engine.py

Dependencies:
    pip install streamlit langchain langchain-community langchain-openai \
                langchain-google-genai faiss-cpu PyPDF2 openai \
                google-generativeai tiktoken
"""

# ──────────────────────────────────────────────────────────────────────────────
# Standard Library
# ──────────────────────────────────────────────────────────────────────────────
import io
import os
import time
import traceback
from typing import Optional

# ──────────────────────────────────────────────────────────────────────────────
# Third-Party: UI
# ──────────────────────────────────────────────────────────────────────────────
import streamlit as st

# ──────────────────────────────────────────────────────────────────────────────
# Third-Party: PDF Parsing
# ──────────────────────────────────────────────────────────────────────────────
import PyPDF2


# ──────────────────────────────────────────────────────────────────────────────
# Third-Party: LangChain Core (MODERN LCEL IMPORTS)
# ──────────────────────────────────────────────────────────────────────────────
# ──────────────────────────────────────────────────────────────────────────────
# Third-Party: LangChain Core (PURE LCEL IMPORTS)
# ──────────────────────────────────────────────────────────────────────────────
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
# ──────────────────────────────────────────────────────────────────────────────
# Third-Party: FAISS Vector Store
# ──────────────────────────────────────────────────────────────────────────────
from langchain_community.vectorstores import FAISS

# ──────────────────────────────────────────────────────────────────────────────
# Third-Party: LLM / Embedding Providers
# ──────────────────────────────────────────────────────────────────────────────
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI


# ══════════════════════════════════════════════════════════════════════════════
# CONSTANTS & CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

APP_TITLE       = "📄 RAG Document Intelligence Engine"
APP_SUBTITLE    = "Enterprise-grade Q&A powered by LangChain + FAISS"
CHUNK_SIZE      = 1000       # Characters per text chunk
CHUNK_OVERLAP   = 200        # Overlap between consecutive chunks
TOP_K_RESULTS   = 3          # Number of similar chunks to retrieve

# Custom prompt template that instructs the LLM to stay grounded in context
RAG_PROMPT_TEMPLATE = """
You are an expert document analyst. Use ONLY the following retrieved context
to answer the user's question. If the answer is not contained in the context,
say "I couldn't find this information in the document." — do not hallucinate.

Context:
──────────────────────────────────────────────────────────────────────────────
{context}
──────────────────────────────────────────────────────────────────────────────

Question: {input}

Answer (be concise and precise):
"""


# ══════════════════════════════════════════════════════════════════════════════
# STREAMLIT PAGE CONFIG  (must be the very first Streamlit call)
# ══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="RAG Engine",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ══════════════════════════════════════════════════════════════════════════════
# CUSTOM CSS  — gives the app a polished, enterprise feel
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<style>
    /* ── Global font & background ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* ── Header banner ── */
    .app-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(255,255,255,0.08);
    }
    .app-header h1 { color: #e2e8f0; font-size: 2rem; font-weight: 700; margin: 0; }
    .app-header p  { color: #94a3b8; font-size: 1rem; margin: 0.4rem 0 0; }

    /* ── Metric cards ── */
    .metric-card {
        background: linear-gradient(135deg, #1e293b, #0f172a);
        border: 1px solid rgba(99,102,241,0.3);
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        text-align: center;
    }
    .metric-card .value { font-size: 2rem; font-weight: 700; color: #818cf8; }
    .metric-card .label { font-size: 0.8rem; color: #64748b; letter-spacing: 0.05em; text-transform: uppercase; }

    /* ── Chat bubbles ── */
    .chat-user {
        background: linear-gradient(135deg, #3730a3, #4f46e5);
        color: white;
        padding: 0.9rem 1.2rem;
        border-radius: 18px 18px 4px 18px;
        margin: 0.6rem 0;
        max-width: 80%;
        margin-left: auto;
    }
    .chat-assistant {
        background: linear-gradient(135deg, #1e293b, #0f172a);
        color: #e2e8f0;
        padding: 0.9rem 1.2rem;
        border-radius: 18px 18px 18px 4px;
        border: 1px solid rgba(99,102,241,0.25);
        margin: 0.6rem 0;
        max-width: 85%;
    }

    /* ── Source chunk expander ── */
    .source-chunk {
        background: #0f172a;
        border-left: 3px solid #4f46e5;
        padding: 0.7rem 1rem;
        border-radius: 0 8px 8px 0;
        font-size: 0.82rem;
        color: #94a3b8;
        margin-bottom: 0.5rem;
        font-family: 'Courier New', monospace;
    }

    /* ── Status badges ── */
    .badge-success { background:#065f46; color:#6ee7b7; padding:3px 10px; border-radius:20px; font-size:0.78rem; font-weight:600; }
    .badge-warning { background:#78350f; color:#fcd34d; padding:3px 10px; border-radius:20px; font-size:0.78rem; font-weight:600; }
    .badge-info    { background:#1e3a5f; color:#93c5fd; padding:3px 10px; border-radius:20px; font-size:0.78rem; font-weight:600; }

    /* ── Sidebar tweaks ── */
    section[data-testid="stSidebar"] { background: #0f172a; }
    section[data-testid="stSidebar"] .stMarkdown h3 { color: #818cf8; }

    /* ── Hide default Streamlit branding ── */
    #MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SESSION STATE INITIALISATION
# ══════════════════════════════════════════════════════════════════════════════

def init_session_state() -> None:
    """Initialise all Streamlit session-state keys on first run."""
    defaults = {
        "vector_store":   None,   # In-memory FAISS index
        "chat_history":   [],     # List of {"role": ..., "content": ...}
        "doc_metadata":   {},     # PDF stats (pages, chunks, file name)
        "processing_done": False, # Flag: PDF has been indexed
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# ══════════════════════════════════════════════════════════════════════════════
# PDF PROCESSING HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def extract_text_from_pdf(uploaded_file) -> tuple[str, int]:
    """
    Extract raw text from an uploaded PDF file using PyPDF2.

    Args:
        uploaded_file: Streamlit UploadedFile object.

    Returns:
        Tuple of (full_text: str, page_count: int).

    Raises:
        ValueError: If the PDF is encrypted or contains no extractable text.
        RuntimeError: If PyPDF2 fails to parse the file.
    """
    try:
        pdf_bytes = io.BytesIO(uploaded_file.read())
        reader    = PyPDF2.PdfReader(pdf_bytes)

        if reader.is_encrypted:
            raise ValueError("The uploaded PDF is password-protected. Please provide an unlocked file.")

        pages     = []
        for page_num, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            if page_text.strip():
                pages.append(page_text)

        if not pages:
            raise ValueError("No extractable text found. The PDF may be a scanned image — OCR is required.")

        full_text = "\n\n".join(pages)
        return full_text, len(reader.pages)

    except (PyPDF2.errors.PdfReadError, Exception) as exc:
        raise RuntimeError(f"PDF parsing failed: {exc}") from exc


def split_text_into_chunks(raw_text: str) -> list[Document]:
    """
    Split raw text into overlapping LangChain Document chunks.

    Uses RecursiveCharacterTextSplitter which tries to split on paragraphs,
    then sentences, then words — preserving semantic coherence.

    Args:
        raw_text: The full extracted text string.

    Returns:
        List of LangChain Document objects, each holding one chunk.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],  # Hierarchy of split points
    )
    chunks = splitter.create_documents([raw_text])
    return chunks


# ══════════════════════════════════════════════════════════════════════════════
# VECTOR STORE BUILDER
# ══════════════════════════════════════════════════════════════════════════════

def build_vector_store(
    chunks: list[Document],
    provider: str,
    api_key: str,
) -> FAISS:
    """
    Embed text chunks and build an in-memory FAISS vector store.

    Args:
        chunks:   List of LangChain Document chunks.
        provider: "OpenAI" or "Google Gemini".
        api_key:  The API key for the chosen provider.

    Returns:
        An in-memory FAISS VectorStore instance.

    Raises:
        ValueError: If the provider string is unrecognised.
        Exception:  Re-raised embedding or FAISS errors.
    """
    if provider == "OpenAI":
        embeddings = OpenAIEmbeddings(
            openai_api_key=api_key,
            model="text-embedding-3-small",  # Cost-efficient; swap to 'large' for precision
        )
    elif provider == "Google Gemini":
        embeddings = GoogleGenerativeAIEmbeddings(
            google_api_key=api_key,
            model="models/gemini-embedding-001",   
        )
    else:
        raise ValueError(f"Unknown provider: {provider}")

    vector_store = FAISS.from_documents(chunks, embeddings)
    return vector_store


# ══════════════════════════════════════════════════════════════════════════════
# LLM FACTORY
# ══════════════════════════════════════════════════════════════════════════════

def get_llm(provider: str, api_key: str):
    """
    Instantiate the chat LLM for the selected provider.

    Args:
        provider: "OpenAI" or "Google Gemini".
        api_key:  The API key for the chosen provider.

    Returns:
        A LangChain chat model instance.
    """
    if provider == "OpenAI":
        return ChatOpenAI(
            openai_api_key=api_key,
            model_name="gpt-4o-mini",      # Fast + affordable; swap to gpt-4o for power
            temperature=0,                  # Deterministic answers from documents
            max_tokens=1024,
        )
    elif provider == "Google Gemini":
        return ChatGoogleGenerativeAI(
            google_api_key=api_key,
            model="gemini-2.5-flash",       # <-- Updated to active chat model
            temperature=0
        )
    else:
        raise ValueError(f"Unknown provider: {provider}")


# ══════════════════════════════════════════════════════════════════════════════
# RAG QUERY ENGINE
# ══════════════════════════════════════════════════════════════════════════════

def answer_question(
    question: str,
    vector_store: FAISS,
    provider: str,
    api_key: str,
) -> tuple[str, list[Document]]:
    """
    Execute the full RAG pipeline using Pure LCEL architecture.
    """
    llm = get_llm(provider, api_key)
    prompt = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)

    # 1. Setup the Retriever
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K_RESULTS}
    )

    # 2. Helper function to format the retrieved documents into a single string
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # 3. Build the Pure LCEL Pipeline
    rag_chain = (
        {"context": retriever | format_docs, "input": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    # 4. Execute the pipeline
    answer = rag_chain.invoke(question)

    # 5. Retrieve sources separately to display in the UI
    sources = retriever.invoke(question)

    return answer, sources


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR — Configuration Panel
# ══════════════════════════════════════════════════════════════════════════════

def render_sidebar() -> tuple[Optional[object], str, str]:
    """
    Render the sidebar and return (uploaded_file, provider, api_key).
    """
    with st.sidebar:
        st.markdown("### ⚙️ Configuration")
        st.divider()

        # ── Provider selection ──
        provider = st.selectbox(
            "🤖 LLM Provider",
            options=["OpenAI", "Google Gemini"],
            help="Select the API provider for both embeddings and generation.",
        )

        # ── API Key ──
        api_key_label = (
            "OpenAI API Key" if provider == "OpenAI" else "Google Gemini API Key"
        )
        api_key_placeholder = (
            "sk-..." if provider == "OpenAI" else "AIza..."
        )
        api_key = st.text_input(
            f"🔑 {api_key_label}",
            type="password",
            placeholder=api_key_placeholder,
            help="Your key is only held in memory and never persisted to disk.",
        )

        st.divider()
        st.markdown("### 📂 Document Upload")

        # ── File uploader ──
        uploaded_file = st.file_uploader(
            "Upload a PDF",
            type=["pdf"],
            help="Max recommended size: ~50MB. Scanned PDFs require OCR (not supported here).",
        )

        # ── Process button ──
        process_clicked = False
        if uploaded_file and api_key:
            process_clicked = st.button(
                "⚡ Index Document",
                use_container_width=True,
                type="primary",
            )
        elif uploaded_file and not api_key:
            st.warning("⚠️ Please enter your API key to index the document.", icon="🔑")
        elif not uploaded_file:
            st.info("Upload a PDF to get started.", icon="👆")

        # ── Document stats (after processing) ──
        if st.session_state.processing_done:
            st.divider()
            st.markdown("### 📊 Document Stats")
            meta = st.session_state.doc_metadata
            col1, col2 = st.columns(2)
            col1.metric("Pages",  meta.get("pages",  "—"))
            col2.metric("Chunks", meta.get("chunks", "—"))
            st.markdown(
                f'<span class="badge-success">✓ Indexed</span> '
                f'<span style="font-size:0.8rem;color:#94a3b8;">{meta.get("filename","")}</span>',
                unsafe_allow_html=True,
            )

        st.divider()
        st.markdown(
            "<p style='color:#475569;font-size:0.75rem;text-align:center;'>"
            "RAG Engine v1.0 · Built with LangChain + FAISS</p>",
            unsafe_allow_html=True,
        )

    return uploaded_file, provider, api_key, process_clicked


# ══════════════════════════════════════════════════════════════════════════════
# MAIN APPLICATION
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    """Entry point: renders the full Streamlit application."""

    init_session_state()

    # ── Header ──
    st.markdown("""
    <div class="app-header">
        <h1>🧠 Enterprise RAG Document Intelligence Engine</h1>
        <p>Upload any PDF · Ask natural language questions · Get grounded, cited answers</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Sidebar ──
    uploaded_file, provider, api_key, process_clicked = render_sidebar()

    # ══════════════════════════════════════════════════════════════════════════
    # DOCUMENT PROCESSING PIPELINE
    # ══════════════════════════════════════════════════════════════════════════
    if process_clicked and uploaded_file and api_key:
        with st.spinner("🔄 Processing document — extracting, chunking, embedding…"):
            try:
                # Step 1: Extract text from PDF
                progress = st.progress(0, text="📖 Extracting text from PDF…")
                raw_text, page_count = extract_text_from_pdf(uploaded_file)
                progress.progress(33, text="✂️ Splitting into semantic chunks…")

                # Step 2: Chunk the text
                chunks = split_text_into_chunks(raw_text)
                progress.progress(66, text="🔢 Generating embeddings & building FAISS index…")

                # Step 3: Embed and store in FAISS
                vector_store = build_vector_store(chunks, provider, api_key)
                progress.progress(100, text="✅ Document indexed successfully!")
                time.sleep(0.5)
                progress.empty()

                # Persist to session state
                st.session_state.vector_store    = vector_store
                st.session_state.processing_done = True
                st.session_state.chat_history    = []   # Reset chat on new doc
                st.session_state.doc_metadata    = {
                    "filename": uploaded_file.name,
                    "pages":    page_count,
                    "chunks":   len(chunks),
                }

                st.success(
                    f"✅ **{uploaded_file.name}** indexed — "
                    f"{page_count} pages · {len(chunks)} chunks · ready for Q&A!",
                    icon="🎉",
                )

            except ValueError as ve:
                st.error(f"❌ Document Error: {ve}", icon="🚫")
            except RuntimeError as re:
                st.error(f"❌ Processing Error: {re}", icon="⚠️")
            except Exception as exc:
                st.error(
                    f"❌ Unexpected error during indexing:\n\n```\n{traceback.format_exc()}\n```",
                    icon="🔥",
                )

    # ══════════════════════════════════════════════════════════════════════════
    # METRICS ROW  (shown once a document is indexed)
    # ══════════════════════════════════════════════════════════════════════════
    if st.session_state.processing_done:
        meta = st.session_state.doc_metadata
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="value">{meta.get("pages","—")}</div>
                <div class="label">PDF Pages</div>
            </div>""", unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="value">{meta.get("chunks","—")}</div>
                <div class="label">Text Chunks</div>
            </div>""", unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="value">{CHUNK_SIZE}</div>
                <div class="label">Chunk Size</div>
            </div>""", unsafe_allow_html=True)
        with col4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="value">{TOP_K_RESULTS}</div>
                <div class="label">Retrieved Chunks</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════════════════════════
    # CHAT INTERFACE
    # ══════════════════════════════════════════════════════════════════════════

    # ── Render chat history ──
    chat_container = st.container()
    with chat_container:
        if not st.session_state.chat_history:
            if st.session_state.processing_done:
                st.markdown("""
                <div style="text-align:center;padding:3rem;color:#475569;">
                    <div style="font-size:3rem;">💬</div>
                    <p>Document indexed! Ask your first question below.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div style="text-align:center;padding:4rem;color:#334155;">
                    <div style="font-size:4rem;">📄</div>
                    <h3 style="color:#64748b;">No document loaded</h3>
                    <p>Upload a PDF in the sidebar and click <strong>Index Document</strong> to begin.</p>
                </div>
                """, unsafe_allow_html=True)

        # Render each turn in the conversation
        for turn in st.session_state.chat_history:
            if turn["role"] == "user":
                st.markdown(
                    f'<div class="chat-user">🙋 {turn["content"]}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="chat-assistant">🤖 {turn["content"]}</div>',
                    unsafe_allow_html=True,
                )
                # Show retrieved source chunks in a collapsible section
                if turn.get("sources"):
                    with st.expander(
                        f"📎 {len(turn['sources'])} Source Chunk(s) Retrieved", expanded=False
                    ):
                        for i, doc in enumerate(turn["sources"], start=1):
                            snippet = doc.page_content[:400].replace("\n", " ")
                            st.markdown(
                                f'<div class="source-chunk">'
                                f'<strong style="color:#818cf8;">Chunk {i}:</strong> {snippet}…'
                                f'</div>',
                                unsafe_allow_html=True,
                            )

    # ── Chat input ──
    question = st.chat_input(
        placeholder="Ask a question about your document…",
        disabled=not st.session_state.processing_done,
    )

    if question:
        # Guard: must have vector store
        if not st.session_state.vector_store:
            st.warning("⚠️ Please index a document first.", icon="📄")
            st.stop()

        # Guard: must have API key still in sidebar
        if not api_key:
            st.error("❌ API key is missing. Please re-enter it in the sidebar.", icon="🔑")
            st.stop()

        # Append user turn to history
        st.session_state.chat_history.append({"role": "user", "content": question})

        # Generate answer with spinner
        with st.spinner("🔍 Searching document & generating answer…"):
            try:
                answer, sources = answer_question(
                    question=question,
                    vector_store=st.session_state.vector_store,
                    provider=provider,
                    api_key=api_key,
                )
            except Exception as exc:
                answer  = f"⚠️ Error generating answer: {exc}"
                sources = []

        # Append assistant turn to history
        st.session_state.chat_history.append({
            "role":    "assistant",
            "content": answer,
            "sources": sources,
        })

        # Rerun to refresh the chat display
        st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# ENTRYPOINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    main()
