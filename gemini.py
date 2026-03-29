import streamlit as st
import google.generativeai as genai
import os
from dotenv import load_dotenv

# Import the logic we wrote in our other file!
from trans import load_embedding_model, create_vector_index, search_documents, DOCUMENTS

# --- Setup & Authentication ---
# Load the API key from the .env file
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    st.error("API Key not found! Please check your .env file.")
    st.stop()

genai.configure(api_key=GEMINI_API_KEY)

# --- Initialize Transformer & Vector DB (Cached) ---
@st.cache_resource
def setup_retriever():
    model = load_embedding_model()
    index = create_vector_index(DOCUMENTS, model)
    return model, index

embedder, vector_index = setup_retriever()

st.title("Modular RAG Bot")
st.write("UI & LLM handled by `gemini.py`, Search handled by `trans.py`!")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask a question about Gemini, Streamlit, or Transformers..."):
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    retrieved_context = search_documents(prompt, embedder, vector_index)

    gemini_prompt = f"""
    You are a helpful AI assistant. Use the following retrieved context to answer the user's question. 
    If the answer is not in the context, just use your general knowledge, but prioritize the context.
    
    Context:
    {retrieved_context}
    
    User Question: {prompt}
    """

    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        
        llm = genai.GenerativeModel('gemini-2.5-flash')
        response = llm.generate_content(gemini_prompt)
        
        full_response = response.text
        message_placeholder.markdown(full_response)
        
    st.session_state.messages.append({"role": "assistant", "content": full_response})