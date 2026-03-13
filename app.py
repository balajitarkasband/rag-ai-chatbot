import streamlit as st
from langchain.text_splitter import CharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain.llms import HuggingFacePipeline
from transformers import pipeline

with open("data/knowledge.txt", "r") as f:
    text = f.read()

text_splitter = CharacterTextSplitter(chunk_size=200, chunk_overlap=50)
texts = text_splitter.split_text(text)

embeddings = HuggingFaceEmbeddings()

vectorstore = FAISS.from_texts(texts, embeddings)

generator = pipeline(
    "text-generation",
    model="gpt2",
    max_new_tokens=150,
    temperature=0.7
)

llm = HuggingFacePipeline(pipeline=generator)

qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever()
)

st.title("🤖 RAG AI Chatbot")
st.write("Ask questions from the knowledge base.")

query = st.text_input("Enter your question:")

if query:
    answer = qa.run(query)
    st.write(answer)