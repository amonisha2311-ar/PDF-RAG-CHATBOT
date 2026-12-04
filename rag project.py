import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma


st.title("📄 PDF Question Answering System")


# Load PDF
loader = PyPDFLoader("documents/notes.pdf")
documents = loader.load()


# Split PDF into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)


# Create embeddings
embeddings = OllamaEmbeddings(
    model="qwen3:8b"
)


# Store documents
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings
)


# Create retriever
retriever = vectorstore.as_retriever()


# Load Qwen
llm = ChatOllama(
    model="qwen3:8b"
)


question = st.text_input("Ask a question about the PDF:")


if question:
    docs = retriever.invoke(question)

    context = "\n\n".join(
        doc.page_content for doc in docs
    )

    prompt = f"""
    Answer the question using only the information
    provided in the context.

    Context:
    {context}

    Question:
    {question}
    """

    response = llm.invoke(prompt)

    st.write(response.content)