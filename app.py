from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_ollama import OllamaLLM
import os
import shutil

# Initialize FastAPI app
app = FastAPI()

# Set up embeddings and vector store
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")

CHROMA_DIR = "chroma_db_uploaded"
COLLECTION_NAME = "uploaded_collection"

# Ensure Chroma persistence
os.makedirs(CHROMA_DIR, exist_ok=True)

# Load LLM
llm = OllamaLLM(model="mistral")

# Initialize empty retriever and chain (to be reloaded after PDF upload)
vectorstore = Chroma(collection_name=COLLECTION_NAME, persist_directory=CHROMA_DIR, embedding_function=embedding_model)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

class QueryRequest(BaseModel):
    query: str

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    # Save uploaded PDF to temp
    temp_path = os.path.join("temp", file.filename)
    os.makedirs("temp", exist_ok=True)

    with open(temp_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Load and split PDF into chunks
    loader = PyPDFLoader(temp_path)
    docs = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = text_splitter.split_documents(docs)

    # ❗ Use a different collection name or temporary folder per upload
    new_collection = "uploaded_collection"
    new_persist_dir = "chroma_db_uploaded"

    # If previous exists, clean it first (after releasing all resources)
    if os.path.exists(new_persist_dir):
        try:
            shutil.rmtree(new_persist_dir)
        except PermissionError:
            return {"error": "Database is locked or in use. Please restart the server."}

    # Create a new vectorstore and persist it
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=new_persist_dir,
        collection_name=new_collection
    )
    vectorstore.persist()

    # Reload retriever and QA chain
    global retriever, qa_chain
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

    return {"message": "✅ Document uploaded and processed successfully."}

@app.post("/query")
def query_ai(request: QueryRequest):
    response = qa_chain.invoke(request.query)
    return {"query": request.query, "response": response}

@app.get("/")
def home():
    return {"message": "Mistral-powered RAG server is up and running!"}
