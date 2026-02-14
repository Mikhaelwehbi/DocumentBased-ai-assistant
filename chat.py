from langchain_ollama import ChatOllama
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_classic.chains import RetrievalQA

# 1. Load the Memory
print("Connecting to your local database...")
embeddings = OllamaEmbeddings(model="llama3")
vector_db = Chroma(
    persist_directory="./chroma_storage", 
    embedding_function=embeddings
)

# 2. Setup the Brain
#llm = ChatOllama(model="llama3", temperature=0)
llm = ChatOllama(model="llama3", streaming=True)

# 3. Create the Question-Answering system
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=vector_db.as_retriever()
)

# 4. Interactive Chat
print("\n" + "="*50)
print("LOCAL AI READY: Ask questions about 'my_data.pdf'")
print("="*50 + "\n")

while True:
    user_query = input("User: ")
    if user_query.lower() in ["exit", "quit", "bye"]:
        break
        
    print("\nAI is thinking...")
    
    response = qa_chain.invoke({"query": user_query})
    
    print(f"\nAI Response: {response['result']}\n")
    print("-" * 30)