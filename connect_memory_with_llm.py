"""
Retrieval-based Question Answering System
Author: Isaac Kinyanjui Ngugi
Description:
A Python script that uses a HuggingFace LLM, FAISS vector database, and LangChain
to create a context-aware Question Answering system.
"""

import os
from langchain_huggingface import HuggingFaceEndpoint, HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain_community.vectorstores import FAISS

# HuggingFace model and API key
HF_TOKEN = os.environ.get("HF_TOKEN")
MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.3"

def load_llm(model_id):
    return HuggingFaceEndpoint(
        repo_id=model_id,
        temperature=0.5,
        model_kwargs={"token": HF_TOKEN, "max_length": "512"}
    )

def custom_prompt():
    template = """
    Use the provided context to answer the user's question.
    If the answer is not in the context, say "I don't know."

    Context: {context}
    Question: {question}

    Answer:
    """
    return PromptTemplate(template=template, input_variables=["context", "question"])

# Load FAISS vector database
DB_PATH = "vectorstore/db_faiss"
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = FAISS.load_local(DB_PATH, embedding_model, allow_dangerous_deserialization=True)

# Build QA chain
qa_chain = RetrievalQA.from_chain_type(
    llm=load_llm(MODEL_ID),
    chain_type="stuff",
    retriever=db.as_retriever(search_kwargs={'k': 3}),
    return_source_documents=True,
    chain_type_kwargs={'prompt': custom_prompt()}
)

# Run user query
query = input("Enter your question: ")
response = qa_chain.invoke({'query': query})

print("\nAnswer:", response["result"])
print("\nSource Documents:", response["source_documents"])