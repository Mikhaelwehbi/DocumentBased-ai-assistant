import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from tqdm import tqdm  # New: Progress bar

def process_document(pdf_name):
    loader = PyPDFLoader(pdf_name)
    pages = loader.load()
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.split_documents(pages)

    print(f"Creating math embeddings for {len(chunks)} chunks...")
    embeddings = OllamaEmbeddings(model="llama3")

    # We manually add chunks so we can see the progress
    vector_db = Chroma(
        persist_directory="./chroma_storage", 
        embedding_function=embeddings
    )

    # This loop shows you exactly what the AI is doing
    for chunk in tqdm(chunks, desc="AI is reading"):
        vector_db.add_documents([chunk])

    print("--- Success! Everything is saved locally. ---")

if __name__ == "__main__":
    process_document("Bell_Terms_of_Service.pdf")