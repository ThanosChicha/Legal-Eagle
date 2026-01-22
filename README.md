# 🦅 Legal Eagle: AI-Powered Financial Document Analyst

**A Retrieval-Augmented Generation (RAG) pipeline for automated financial analysis and data extraction.**

## 🚀 The Problem
Financial Analysts spend ~40% of their time manually extracting data from unstructured PDFs (Annual Reports, Contracts). "Ctrl+F" is insufficient for complex queries like *"Compare Net Profit trends across consolidated vs. standalone statements."*

## 💡 The Solution
Legal Eagle is a local, privacy-focused AI tool that:
1.  **Ingests** complex PDF documents (100+ pages).
2.  **Vectorizes** content using Google Gemini Embeddings & FAISS.
3.  **Synthesizes** answers using a "Reasoning Agent" approach (Gemini 2.5 Flash).
4.  **Extracts** structured data (Tables) directly to CSV/Markdown.

## 🛠️ Tech Stack
* **LLM:** Google Gemini 2.5 Flash (via API)
* **Vector Database:** FAISS (Local CPU optimization)
* **Orchestration:** LangChain
* **Frontend:** Streamlit
* **Language:** Python 3.10+

## ✨ Key Features
* **Context-Aware Analysis:** Distinguishes between Consolidated and Standalone financial figures automatically.
* **Evidence Citation:** Every answer provides direct "Source Chunks" to prevent hallucinations.
* **Table Extraction:** Converts locked PDF tables into clean, analysis-ready Markdown/CSV formats.

## 📸 Usage
1. Upload an Annual Report (PDF).
2. Click "Process & Learn".
3. Ask complex questions: *"Extract the expense breakdown for FY24 vs FY23."*