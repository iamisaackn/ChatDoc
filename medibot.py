"""
Chatbot Application
Author: Isaac Kinyanjui Ngugi
Description: A Streamlit chatbot powered by FAISS vector search and Groq LLaMA model.
"""

import os
import streamlit as st
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint
from langchain.chains import RetrievalQA
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

DB_FAISS_PATH = "vectorstore/db_faiss"


@st.cache_resource
def get_vectorstore():
    """Load FAISS vector store with pre-computed embeddings."""
    embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
    db = FAISS.load_local(DB_FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
    return db


def set_custom_prompt():
    """Define a custom prompt for question answering."""
    template = """
    Use the provided context to answer the user's question accurately.
    If the answer is not available, respond with 'I don't know.'

    Context: {context}
    Question: {question}

    Begin your answer directly without greetings.
    """
    return PromptTemplate(template=template, input_variables=["context", "question"])


def main():
    st.title("Ask Chatbot (by Isaac Kinyanjui Ngugi)")

    if 'messages' not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        st.chat_message(msg['role']).markdown(msg['content'])

    user_input = st.chat_input("Enter your question...")

    if user_input:
        st.chat_message('user').markdown(user_input)
        st.session_state.messages.append({'role': 'user', 'content': user_input})

        try:
            vectorstore = get_vectorstore()
            retriever = vectorstore.as_retriever(search_kwargs={'k': 3})
            prompt = set_custom_prompt()

            llm = ChatGroq(
                model_name="meta-llama/llama-4-maverick-17b-128e-instruct",
                temperature=0.0,
                groq_api_key=os.environ["GROQ_API_KEY"]
            )

            qa_chain = RetrievalQA.from_chain_type(
                llm=llm,
                chain_type="stuff",
                retriever=retriever,
                return_source_documents=True,
                chain_type_kwargs={'prompt': prompt}
            )

            response = qa_chain.invoke({'query': user_input})
            answer = response["result"]
            sources = response["source_documents"]

            display_text = f"{answer}\n\n**Source Documents:**\n{sources}"
            st.chat_message('assistant').markdown(display_text)
            st.session_state.messages.append({'role': 'assistant', 'content': display_text})

        except Exception as e:
            st.error(f"An error occurred: {str(e)}")


if __name__ == "__main__":
    main()
