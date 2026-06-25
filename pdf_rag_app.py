import streamlit as st
import tempfile

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI

st.set_page_config(page_title="PDF RAG Chatbot")

st.title("📄 PDF RAG Chatbot")

# Session state
if "vector_db" not in st.session_state:
    st.session_state.vector_db = None

# Upload PDF
uploaded_file = st.file_uploader(
    "Upload PDF",
    type=["pdf"]
)

if uploaded_file is not None:

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".pdf"
    ) as temp_file:

        temp_file.write(uploaded_file.read())
        pdf_path = temp_file.name

    with st.spinner("Processing PDF..."):

        loader = PyPDFLoader(pdf_path)
        documents = loader.load()

        st.success(f"Loaded {len(documents)} pages")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        docs = splitter.split_documents(documents)

        st.success(f"Created {len(docs)} chunks")

        embeddings = OpenAIEmbeddings()

        vector_db = Chroma.from_documents(
            documents=docs,
            embedding=embeddings
        )

        st.session_state.vector_db = vector_db

    st.success("PDF indexed successfully!")

# Ask Questions
if st.session_state.vector_db is not None:

    question = st.text_input(
        "Ask a question about the PDF"
    )

    if st.button("Ask") and question:

        with st.spinner("Searching PDF..."):

            retrieved_docs = st.session_state.vector_db.similarity_search(
                question,
                k=3
            )

            if not retrieved_docs:
                st.error("No relevant content found in PDF")
                st.stop()

            context = "\n\n".join(
                [doc.page_content for doc in retrieved_docs]
            )

            llm = ChatOpenAI(
                model="gpt-4.1-mini",
                temperature=0
            )

            prompt = f"""
Answer ONLY using the context below.

If the answer is not present in the context, say:
'I could not find that information in the PDF.'

Context:
{context}

Question:
{question}
"""

            response = llm.invoke(prompt)

            st.subheader("Answer")
            st.write(response.content)

            with st.expander("Retrieved Context"):
                st.write(context[:3000])