import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
import tempfile
import os

st.set_page_config(
page_title="PDF RAG Chatbot",
page_icon="📄",
layout="wide"
)

st.title("📄 PDF RAG Chatbot")

CHROMA_PATH = "chroma_db"

if "vectorstore" not in st.session_state:
st.session_state.vectorstore = None

uploaded_file = st.file_uploader(
"Upload PDF",
type=["pdf"]
)

if uploaded_file:

```
with tempfile.NamedTemporaryFile(
    delete=False,
    suffix=".pdf"
) as tmp_file:

    tmp_file.write(uploaded_file.read())
    pdf_path = tmp_file.name

with st.spinner("Processing PDF..."):

    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    docs = text_splitter.split_documents(documents)

    embeddings = OpenAIEmbeddings()

    vectorstore = Chroma.from_documents(
        docs,
        embeddings,
        persist_directory=CHROMA_PATH
    )

    st.session_state.vectorstore = vectorstore

st.success("PDF processed successfully!")
```

if st.session_state.vectorstore:

```
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)

retriever = st.session_state.vectorstore.as_retriever(
    search_kwargs={"k": 3}
)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff"
)

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

question = st.chat_input(
    "Ask something from the PDF..."
)

if question:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            answer = qa_chain.run(question)

            st.write(answer)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )

