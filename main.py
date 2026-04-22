import os
import streamlit as st

from dotenv import load_dotenv
load_dotenv()

# ---------------------------
# LangChain imports
# ---------------------------
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

# Groq LLM
from langchain_groq import ChatGroq

# Local embeddings (free)
from langchain_community.embeddings import FakeEmbeddings

from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.runnables import RunnableLambda
from langchain_core.output_parsers import StrOutputParser

# ---------------------------
# UI
# ---------------------------
st.title("PDF Q&A with Groq")

uploaded_file = st.file_uploader("Upload PDF", type="pdf")

if uploaded_file:
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    st.success("PDF uploaded")

    # ---------------------------
    # Load PDF
    # ---------------------------
    loader = PyPDFLoader("temp.pdf")
    documents = loader.load()

    # ---------------------------
    # Split text
    # ---------------------------
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    docs = splitter.split_documents(documents)

    # ---------------------------
    # Embeddings (LOCAL, FREE)
    # ---------------------------
    embeddings = FakeEmbeddings(size=384)

    # ---------------------------
    # Vector DB
    # ---------------------------
    vectorstore = FAISS.from_documents(docs, embeddings)
    retriever = vectorstore.as_retriever()

    # ---------------------------
    # Groq LLM
    # ---------------------------
    model = ChatGroq(
        model_name="llama-3.1-8b-instant",  # fast + free tier
        temperature=0
    )

    # ---------------------------
    # Prompt
    # ---------------------------
    summary_prompt = ChatPromptTemplate.from_template(
    "Summarise the following context clearly:\n{context}"
    )

    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer using this summary:\n{context}"),
        ("human", "{input}")
    ])


    # ---------------------------
    # Chains
    # ---------------------------
    summary_chain = create_stuff_documents_chain(model, summary_prompt)
    qa_chain = qa_prompt | model | StrOutputParser()
    chain = (
        {
            "context": retriever,
            "input": RunnablePassthrough()
        }
        | RunnableLambda(lambda x: {
            "context": summary_chain.invoke({
                    "context":x["context"]
            }),
            "input": x["input"]
        })
        | qa_chain
    )


    # ---------------------------
    # Query
    # ---------------------------
    query = st.text_input("Ask a question")

    if query:
        response = chain.invoke({"input": query})
        st.write("### Answer:")
        st.write(response)