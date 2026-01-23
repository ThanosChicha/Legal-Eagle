import streamlit as st
import os
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
import google.generativeai as genai

# 1. PAGE CONFIG
st.set_page_config(page_title="Legal Eagle AI", page_icon="🦅", layout="wide")

# 2. LOAD SECRETS
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")
genai.configure(api_key=api_key)

# 3. INITIALIZE SESSION STATE (THE MEMORY)
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! I am your AI Financial Consultant. You can upload a document OR just tell me about your finances directly."}
    ]

# --- HELPER FUNCTIONS ---
def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            text += page.extract_text()
    return text

def get_text_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.split_text(text)
    return chunks

def get_vector_store(text_chunks):
    embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004", google_api_key=api_key)
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
    vector_store.save_local("faiss_index")
    return vector_store

# --- MAIN APP UI ---
st.title("🦅 Legal Eagle: AI Financial Assistant")

# SIDEBAR
with st.sidebar:
    st.header("📂 Document Center")
    pdf_docs = st.file_uploader("Upload PDFs (Optional)", accept_multiple_files=True)
    
    if st.button("Process & Learn"):
        if pdf_docs:
            with st.spinner("Analyzing Financial Data..."):
                raw_text = get_pdf_text(pdf_docs)
                text_chunks = get_text_chunks(raw_text)
                get_vector_store(text_chunks)
                st.success("Analysis Complete! I am ready.")
        else:
            st.warning("Please upload a PDF first.")

    st.markdown("---")
    st.header("⚙️ Modes")
    tax_mode = st.toggle("🇮🇳 ITR / Tax Assistant Mode")
    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

# --- CHAT INTERFACE (WhatsApp Style) ---

# 1. Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 2. Handle User Input
if user_input := st.chat_input("Describe your situation (e.g., 'I earn 12LPA...') or ask a question"):
    
    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # 3. GENERATE RESPONSE
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            
            # CHECK: Do we have a PDF loaded?
            context_text = ""
            if os.path.exists("faiss_index") and pdf_docs:
                embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004", google_api_key=api_key)
                new_db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
                docs = new_db.similarity_search(user_input, k=5)
                context_text = "\n\n".join([doc.page_content for doc in docs])
            
            # PREPARE CHAT HISTORY FOR CONTEXT
            # We combine the last 5 messages so the AI remembers the conversation flow
            history_text = "\n".join([f"{msg['role']}: {msg['content']}" for msg in st.session_state.messages[-5:]])
            
            # DYNAMIC PROMPT
            prompt = f"""
            You are a Senior Financial Consultant & Tax Planner.
            
            CURRENT CONTEXT (From Uploaded Docs):
            {context_text if context_text else "No documents uploaded."}
            
            CONVERSATION HISTORY:
            {history_text}
            
            USER'S LATEST QUESTION:
            {user_input}
            
            INSTRUCTIONS:
            1. **Memory:** Use the 'Conversation History' to remember numbers the user provided earlier (e.g., salary, rent).
            2. **Consultant Mode:** If the user describes a situation (e.g., "I spend 20k on rent"), acknowledge it and ask relevant follow-ups to help them (e.g., "Do you pay this rent to a landlord with a PAN card? This affects your HRA.").
            3. **Hybrid Logic:** Combine data from the PDF (if available) with what the user says in chat.
            4. **Tax Mode:** If Tax Mode is ON, proactively suggest deductions (80C, 80D) based on their spending.
            """
            
            model = genai.GenerativeModel('models/gemini-flash-latest')
            response = model.generate_content(prompt)
            
            st.markdown(response.text)
            
            # Save AI response to history
            st.session_state.messages.append({"role": "assistant", "content": response.text})