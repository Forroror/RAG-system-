RAG Document Intelligence Engine

This app lets you upload a PDF document and ask questions about it. It reads the document, breaks it into smaller parts, stores those parts in a search index, and uses a language model to answer your questions based on the document content

Requirements

Python 3 11 or newer
A virtual environment
Internet access
An OpenAI or Google Gemini API key
The required Python packages for Streamlit LangChain FAISS and PDF reading

Installation

Open the project folder in a terminal
Create a virtual environment with this command:
python -m venv venv_rag
Activate the virtual environment with this command:
venv_rag\Scripts\activate
Install the required Python packages with this command:
pip install streamlit langchain langchain-core langchain-community langchain-text-splitters langchain-google-genai langchain-openai faiss-cpu PyPDF2 google-generativeai openai tiktoken

How to run

Make sure the virtual environment is active
Start the app with this command:
python -m streamlit run rag_engine.py
Open the local address shown in the terminal, usually http://localhost:8501

How to use

Upload a PDF file from the app interface
Choose the language model provider
Enter your API key
Wait for the document to be processed
Ask questions about the uploaded document
Review the answer and the related source sections
