import streamlit as st
import os
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
import google.generativeai as genai

# 1. PAGE CONFIG
st.set_page_config(page_title="Legal Eagle", page_icon="🦅", layout="wide")

# 2. LOAD SECRETS
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")
genai.configure(api_key=api_key)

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
    vector_store.save_local("faiss_index") # Save to disk
    return vector_store

# --- MAIN APP UI ---

st.title("🦅 Legal Eagle: Intelligent Document Analyst")

# SIDEBAR: File Upload
with st.sidebar:
    st.header("📂 Document Center")
    pdf_docs = st.file_uploader("Upload your PDF Reports", accept_multiple_files=True)
    
    if st.button("Process & Learn"):
        if pdf_docs:
            with st.spinner("Reading PDF... Chunking... Embedding..."):
                # 1. Read
                raw_text = get_pdf_text(pdf_docs)
                # 2. Chunk
                text_chunks = get_text_chunks(raw_text)
                # 3. Build Vector DB
                get_vector_store(text_chunks)
                st.success("Done! I have memorized the document.")
        else:
            st.warning("Please upload a PDF first.")

    st.markdown("---")
    st.caption("Powered by Gemini 2.5 Flash & FAISS")

# MAIN CHAT AREA
user_question = st.text_input("Ask a question about the uploaded document:")

if user_question:
    # Check if DB exists
    if not os.path.exists("faiss_index"):
        st.error("⚠️ No knowledge base found. Please upload a PDF in the sidebar first!")
    else:
        # Load the DB
        embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004", google_api_key=api_key)
        new_db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
        
        # Search relevant chunks
        # Increase k to 10 so it reads more pages
        docs = new_db.similarity_search(user_question, k=10)
        
        # Create Prompt
        context_text = "\n\n".join([doc.page_content for doc in docs])
        
        # --- PASTE THIS NEW BLOCK ---
        prompt = f"""
        You are a Senior Financial Analyst reviewing a document.
        Your goal is not just to find facts, but to EVALUATE them.
        
        USER QUESTION: 
        {user_question}
        
        CONTEXT FROM DOCUMENT:
        {context_text}
        
        ANALYSIS INSTRUCTIONS:
        1. **Think Step-by-Step:** First, scan the context for keywords. Then, connect related numbers or statements.
        2. **Synthesize:** If the answer is split across two pages (e.g., Revenue on page 5, Expenses on page 6), combine them to answer.
        3. **Evaluate Trends:** If asked about performance, don't just list numbers. Calculate the difference (Growth/Decline) and judge if it's good or bad based on the text.
        4. **Be Honest:** If the specific data isn't there, say "The document lacks specific data on X, but it mentions Y..."
        
        FORMATTING:
        - Use Bullet points for distinct facts.
        - Use **Bold** for key financial figures.
        - If the user asks for a table, format it strictly as a Markdown table.
        """
        # ----------------------------
        
        # Generate Answer
        with st.spinner("Analyzing..."):
            model = genai.GenerativeModel('models/gemini-2.5-flash')
            response = model.generate_content(prompt)
            
            st.markdown("### 💡 Analysis")
            st.write(response.text)
            
            # Evidence
            with st.expander("🔍 View Source Evidence"):
                for doc in docs:
                    st.info(doc.page_content[:400] + "...")