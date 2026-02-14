import streamlit as st
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_classic.chains import RetrievalQA
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import dotenv
from dotenv import load_dotenv
# --- 1. CONFIGURATION ---
load_dotenv() # Load environment variables from .env file


api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    st.error("Missing Google API Key! Please check your .env file.")
    st.stop()

# Use the variable instead of a string
os.environ["GOOGLE_API_KEY"] = api_key

st.set_page_config(page_title="AI Doc Insight", page_icon="⚡", layout="wide")

# Custom UI Styling
st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stChatMessage { border-radius: 10px; border: 1px solid #ddd; }
    </style>
    """, unsafe_allow_html=True)

# --- 2. SIDEBAR: DOCUMENT UPLOAD ---
with st.sidebar:
    st.title("📂 Document Manager")
    uploaded_file = st.file_uploader("Upload a new PDF", type="pdf")
    
    if uploaded_file:
        with open("temp.pdf", "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        if st.button("Index Document"):
            with st.spinner("Processing PDF (Math Embeddings)..."):
                loader = PyPDFLoader("temp.pdf")
                pages = loader.load()
                text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
                chunks = text_splitter.split_documents(pages)
                
                embeddings = OllamaEmbeddings(model="llama3")
                # Create/Update Vector DB
                Chroma.from_documents(
                    documents=chunks, 
                    embedding=embeddings, 
                    persist_directory="./chroma_storage"
                )
                st.success(f"Indexed {len(chunks)} chunks!")

# --- 3. MAIN INTERFACE ---
st.title("Document Intelligence Chatbot")
st.caption("Privacy: Local Vector Store | Speed: Gemini 3 Flash Cloud")

@st.cache_resource
def get_qa_chain():
    if not os.path.exists("./chroma_storage"):
        return None
    
    embeddings = OllamaEmbeddings(model="llama3")
    vector_db = Chroma(persist_directory="./chroma_storage", embedding_function=embeddings)
    
    # 2026 Stable Model: gemini-3-flash-preview
    llm = ChatGoogleGenerativeAI(model="gemini-3-flash-preview", temperature=0)
    
    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vector_db.as_retriever(search_kwargs={"k": 5})
    )

qa_chain = get_qa_chain()

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display conversation
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat Input
if prompt := st.chat_input("Ask anything about your document..."):
    if not qa_chain:
        st.warning("Please upload and index a document first!")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching Intelligence..."):
                response = qa_chain.invoke({"query": prompt})
                answer = response["result"]
                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})