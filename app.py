import streamlit as st
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.memory import ConversationBufferMemory
from langchain.chains.conversational_retrieval.base import ConversationalRetrievalChain
from langchain_community.vectorstores import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
import google.generativeai as genai
import hashlib
import re
import json

load_dotenv(".env")

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    st.error("GOOGLE_API_KEY environment variable not set.")
    st.stop()

genai.configure(api_key=GOOGLE_API_KEY)

Chroma_Path = "chroma_data"
CACHE_DIR = "response_cache"
os.makedirs(CACHE_DIR, exist_ok=True)

#HASH QUERY & CHAT HISTORY
def hash_query(query, chat_history):
    combined_input = f"{query}{chat_history}"
    return hashlib.md5(combined_input.encode()).hexdigest()

#CASHING RESPONSES
def get_cached_response(query_hash):
    cache_file = os.path.join(CACHE_DIR, f"{query_hash}.json")
    if os.path.exists(cache_file):
        with open(cache_file, "r", encoding="utf-8") as f:
            return json.load(f)
    return None

def cache_response(query_hash, answer, source_docs):
    cache_file = os.path.join(CACHE_DIR, f"{query_hash}.json")
    # Only cache the source metadata and snippet, not the whole doc
    sources = [
        {
            "source": doc.metadata.get("source", "Unknown Source"),
            "snippet": doc.page_content[:50]
        }
        for doc in source_docs
    ]
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump({"answer": answer, "sources": sources}, f)

def initialize_embeddings():
    try:
        return GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=GOOGLE_API_KEY)
    except Exception as e:
        st.error(f"Error initializing embeddings: {e}")
        return None

def load_document(directory_path):
    files = [f for f in os.listdir(directory_path) if f.endswith(('.pdf', '.docx', '.txt'))]
    documents = []
    for file in files:
        file_path = os.path.join(directory_path, file)
        if file.endswith('.pdf'):
            loader = PyPDFLoader(file_path)
        elif file.endswith('.docx'):
            loader = Docx2txtLoader(file_path)
        elif file.endswith('.txt'):
            loader = TextLoader(file_path)
        else:
            continue
        docs = loader.load()
        for doc in docs:
            doc.metadata["source"] = file
        documents.extend(docs)
    return documents if documents else None

def load_document_from_upload(uploaded_file):
    if not uploaded_file:
        return None
    file_extension = uploaded_file.name.split('.')[-1].lower()
    filename = f"temp.{file_extension}"
    with open(filename, "wb") as f:
        f.write(uploaded_file.read())
    if file_extension == 'pdf':
        loader = PyPDFLoader(filename)
    elif file_extension == 'docx':
        loader = Docx2txtLoader(filename)
    elif file_extension == 'txt':
        loader = TextLoader(filename)
    else:
        return None
    docs = loader.load()
    for doc in docs:
        doc.metadata["source"] = uploaded_file.name
    return docs

def split_documents(documents):
    splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    return splitter.split_documents(documents)

def initialize_chroma(documents, embeddings):
    vector_store = Chroma.from_documents(documents, embedding=embeddings, persist_directory=Chroma_Path)
    return vector_store.as_retriever(search_kwargs={'k': 5})

def initialize_rag_model(retriever, memory):
    return ConversationalRetrievalChain.from_llm(
        llm=ChatGoogleGenerativeAI(model="gemini-2.0-flash", google_api_key=GOOGLE_API_KEY),
        retriever=retriever,
        memory=memory,
        return_source_documents=True,
        output_key="answer",
        get_chat_history=lambda h: h,
    )

def handle_special_queries(query):
    if query.lower() in ["who are you?", "what are you?", "are you a chatbot?"]:
        return "I am an agri chatbot, here to assist with your agriculture-related queries!"
    return None

def truncate_at_sentence_end(text, max_words=150):
    words = text.split()
    truncated = ' '.join(words[:max_words])
    sentences = re.split(r'(?<=[.!?])\s+', truncated)
    return ' '.join(sentences[:-1]) if len(sentences) > 1 else truncated

def generate_response_rag(query, qa_chain):
    instruction = (
        "If your answer contains steps, recommendations, or multiple items, "
        "please format them as a numbered or bulleted Markdown list."
    )
    full_query = f"{query}\n\n{instruction}"
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    recent_history = st.session_state.chat_history[-3:] if len(st.session_state.chat_history) > 3 else st.session_state.chat_history
    query_hash = hash_query(query, recent_history)
    cached = get_cached_response(query_hash)
    if cached:
        return cached["answer"], cached["sources"]

    result = qa_chain({"question": full_query, "chat_history": st.session_state.memory.chat_memory.messages})
    answer = result.get("answer")
    source_docs = result.get("source_documents", [])

    if answer:
        # No truncation here
        st.session_state.chat_history.append((query, answer))
        cache_response(query_hash, answer, source_docs)
        return answer, [
            {
                "source": doc.metadata.get("source", "Unknown Source"),
                "snippet": doc.page_content[:50]
            }
            for doc in source_docs
        ]
    return None, None

def main():
    st.title("Agriculture Assistant")

    uploaded_file = st.file_uploader("Upload a document (PDF, DOCX, or TXT)", type=["pdf", "docx", "txt"])

    if 'qa_chain' not in st.session_state or st.session_state.qa_chain is None:
        try:
            if uploaded_file:
                documents = load_document_from_upload(uploaded_file)
            else:
                documents = load_document('data')

            if not documents:
                st.error("No valid documents found.")
                return

            split_docs = split_documents(documents)
            embeddings = initialize_embeddings()
            retriever = initialize_chroma(split_docs, embeddings)

            if 'memory' not in st.session_state or st.session_state.memory is None:
                st.session_state.memory = ConversationBufferMemory(memory_key="chat_history", output_key="answer")

            st.session_state.qa_chain = initialize_rag_model(retriever, st.session_state.memory)

        except Exception as e:
            st.error(f"Initialization error: {e}")
            return

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    query = st.text_input("Enter your query:")

    spacer1, col1, col2, spacer2 = st.columns([2, 3, 3, 2])

    with col1:
        get_response = st.button("Get Response")

    with col2:
        clear_history = st.button("Clear Chat History")

    if clear_history:
        st.session_state.chat_history = []
        st.session_state.qa_chain = None
        st.session_state.memory = None
        st.info("Chat history cleared.")

    if get_response:
        if query:
            special_response = handle_special_queries(query)
            if special_response:
                st.write(special_response)
            else:
                answer, source_docs = generate_response_rag(query, st.session_state.qa_chain)
                st.subheader("Response:")
                if any(bullet in answer for bullet in ['\n- ', '\n• ', '\n1.', '\n1)']):
                    st.markdown(answer)
                else:
                    st.write(answer)

                st.markdown("<p style='color:green'>Please note, I am a bot and my responses should not be considered as a substitute for professional advice. Always consult experts for critical decisions.</p>", unsafe_allow_html=True)

                st.subheader("Source Documents Used:")
                unique_docs = set()
                # Now source_docs is always a list of dicts with 'source' and 'snippet'
                for doc in source_docs:
                    source = doc["source"]
                    if source.lower().startswith("pop"):
                        source = "Package of Practices Kerala Agricultural University 2016"
                    elif source.lower().startswith("kissan"):
                        source = "Kissan questions"
                    content_snippet = doc["snippet"]
                    if (source, content_snippet) not in unique_docs:
                        st.write(f"**Source:** {source} | **Snippet:** {content_snippet}...")
                        unique_docs.add((source, content_snippet))
        else:
            st.warning("Please enter a query.")



if __name__ == "__main__":
    main()
