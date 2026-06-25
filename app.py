from fastapi import FastAPI, UploadFile, File
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA

import shutil
import os
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()

CHROMA_PATH = "chroma_db"

# LLM
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)

# Embeddings
embeddings = OpenAIEmbeddings()

# Text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

vectorstore = None


@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    global vectorstore

    file_path = f"uploads/{file.filename}"

    os.makedirs("uploads", exist_ok=True)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Load PDF
    loader = PyPDFLoader(file_path)
    documents = loader.load()

    # Split text
    docs = text_splitter.split_documents(documents)

    # Create vector DB
    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=CHROMA_PATH
    )

    return {"message": "PDF uploaded successfully"}


@app.post("/ask")
async def ask_question(question: str):
    global vectorstore

    if vectorstore is None:
        return {"error": "Please upload a PDF first"}

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 3}
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff"
    )

    response = qa_chain.run(question)

    return {
        "question": question,
        "answer": response
    }