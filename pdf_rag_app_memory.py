import streamlit as st
import tempfile

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

st.set_page_config(page_title="PDF Chat")
st.title("📄 Chat With Your PDF")

if "db" not in st.session_state:
    st.session_state.db = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

pdf = st.file_uploader(
    "Upload a PDF",
    type="pdf"
)

if pdf is not None and st.session_state.db is None:

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".pdf"
    ) as f:

        f.write(pdf.read())
        pdf_path = f.name

    with st.spinner("Processing PDF..."):

        loader = PyPDFLoader(pdf_path)
        pages = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        chunks = splitter.split_documents(pages)

        st.session_state.db = Chroma.from_documents(
            chunks,
            OpenAIEmbeddings()
        )

    st.success("PDF Ready!")

if st.session_state.db is not None:

    # Display previous conversation
    for chat in st.session_state.chat_history:

        with st.chat_message("user"):
            st.write(chat["question"])

        with st.chat_message("assistant"):
            st.write(chat["answer"])

    question = st.chat_input(
        "Ask something from the PDF..."
    )

    if question:

        docs = st.session_state.db.similarity_search(
            question,
            k=3
        )

        context = "\n\n".join(
            doc.page_content
            for doc in docs
        )

        history = ""

        for chat in st.session_state.chat_history[-5:]:
            history += f"""
User: {chat['question']}
Assistant: {chat['answer']}
"""

        llm = ChatOpenAI(
            model="gpt-4.1-mini",
            temperature=0
        )

        prompt = f"""
You are a helpful PDF assistant.

Use the conversation history and PDF context to answer.

Conversation History:
{history}

PDF Context:
{context}

Current Question:
{question}

Rules:
1. Answer from the PDF context whenever possible.
2. Use conversation history to understand follow-up questions.
3. If the answer is not present in the PDF, say:
   "I could not find that information in the PDF."
"""

        response = llm.invoke(prompt)

        answer = response.content

        st.session_state.chat_history.append(
            {
                "question": question,
                "answer": answer
            }
        )

        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            st.write(answer)