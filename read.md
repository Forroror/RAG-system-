Enterprise RAG Document Intelligence Engine
An enterprise-grade, high-performance Retrieval-Augmented Generation (RAG) system designed to extract, index, and query unstructured text from large PDF documents. This system bypasses legacy LangChain wrappers in favor of a modern, pure LangChain Expression Language (LCEL) pipeline, ensuring optimal processing speeds and complete alignment with current production standards.

🚀 Key Features
Advanced PDF Parsing & Text Chunking: Seamlessly extracts text using PyPDF2 and processes it via hierarchical, overlapping character splitting (RecursiveCharacterTextSplitter) to preserve contextual continuity.

Pure LCEL Architecture: Fully rewritten using modern LangChain | pipe syntax for deterministic, predictable data flows, removing buggy, deprecated high-level chains.

Dual-Provider Flexibility: Production-ready support for both Google Gemini (utilizing the newest gemini-2.5-flash model and gemini-embedding-001) and OpenAI (gpt-4o-mini and text-embedding-3-small).

High-Speed Vector Database: Leverages an in-memory FAISS vector store for ultra-fast, local similarity matching.

Polished Dashboard Interface: Built with a clean, fully customized Streamlit frontend featuring asynchronous processing bars, responsive dark-themed metric cards, and collapsible source-citation tracking modules.

🛠️ System Requirements & Tech Stack
Language: Python 3.11, 3.12, or 3.13

Core Frameworks: Streamlit, LangChain Core (@langchain/core)

Vector Management: FAISS (CPU variant)

LLM API Clients: google-genai, openai, langchain-google-genai, langchain-openai

⚙️ Step-by-Step Installation & Setup Guide
To protect your system from global library corruption and package clashing, this project must be run inside an isolated Python Virtual Environment.

1. Initialize the Environment
Open your terminal inside Visual Studio Code and run the following command to spin up a dedicated virtual environment:

PowerShell
python -m venv venv_rag
2. Activate the Isolated Environment
Tell your system to step inside the safe development zone.

On Windows (PowerShell):

.\venv_rag\Scripts\activate

  *(Note: If PowerShell throws a restriction policy warning, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` first, then try activating again).*

Once activated, you will see a green **`(venv_rag)`** badge appear at the beginning of your command line prompt.

### 3. Install Core Dependencies
With the environment activated, copy and run this unified installation script to download the stable core stack:
```bash
pip install streamlit langchain langchain-core langchain-community langchain-text-splitters langchain-google-genai langchain-openai faiss-cpu PyPDF2 google-generativeai openai tiktoken
🏃 How to Run the Application
Because you are utilizing an isolated workplace environment, you do not need complex absolute folder paths. Simply ensure your terminal is activated (venv_rag) and execute the application through the python module launcher:

Bash
python -m streamlit run rag_engine.py
Your system will automatically deploy a local webserver and launch the interactive dashboard in your default browser at http://localhost:8501.

💡 Production Architecture Details
The RAG Data Flow Pipeline
The engine executes your text-retrieval pipeline via the following deterministic mathematical stream:

Plaintext
[User Input Question] 
        │
        ▼
[FAISS Vector Store Retrieval] ──> Extracts Top K Contextual Chunks
        │
        ▼
[ChatPromptTemplate] ─────────────> Binds System Prompt + Context + Question
        │
        ▼
[LLM (Gemini / OpenAI)] ─────────> Processes Grounded Analysis
        │
        ▼
[StrOutputParser] ───────────────> Sanitizes String Response to Streamlit UI
🔒 Enterprise Guardrails Against Hallucination
The core prompt engineering block inside this engine is completely strict. It strips the language model of its standard conversational assumptions and forces it to operate exclusively under a closed-book protocol:

"Use ONLY the following retrieved context to answer the user's question. If the answer is not contained in the context, say 'I couldn't find this information in the document.' — do not hallucinate."