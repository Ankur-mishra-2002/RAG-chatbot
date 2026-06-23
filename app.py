import streamlit as st
import tempfile, shutil
from pathlib import Path
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama

st.set_page_config(page_title="PDF Q&A with Ollama", page_icon="")
st.title(" PDF Q&A with Ollama + LlamaIndex")


@st.cache_resource(show_spinner=False)
def get_models():
    embed_model = OllamaEmbedding(
        model_name="nomic-embed-text",
        base_url="http://localhost:11434",
        request_timeout=300.0,
    )
    llm = Ollama(
        model="llama3.1:latest",
        base_url="http://localhost:11434",
        request_timeout=300.0,
        temperature=0.1,
    )
    Settings.embed_model = embed_model
    Settings.llm = llm
    return embed_model, llm

try:
    embed_model, llm = get_models()

    # Test the LLM
    response = llm.complete("Say hello")

    st.success("Successfully connected to Ollama!")
    st.write(response)

except Exception as e:
    st.exception(e)
    st.stop()


embed_model, llm = get_models()

# --- File uploader ---
uploaded_files = st.file_uploader(
    "Upload one or more PDF files", type=["pdf"], accept_multiple_files=True
)

if not uploaded_files:
    st.info("Please upload at least one PDF to get started.")
    st.stop()

# Build index from uploaded files (cached based on file contents)
@st.cache_resource(show_spinner=False)
def build_index_from_uploads(file_data):
    # file_data: list of (filename, bytes)
    tmpdir = tempfile.mkdtemp()
    for fname, fbytes in file_data:
        with open(Path(tmpdir) / fname, "wb") as f:
            f.write(fbytes)

    docs = SimpleDirectoryReader(tmpdir).load_data()
    if not docs:
        raise ValueError("No readable content found in uploaded PDFs.")

    index = VectorStoreIndex.from_documents(docs, embed_model=embed_model)
    shutil.rmtree(tmpdir, ignore_errors=True)
    return index


file_data = [(f.name, f.getvalue()) for f in uploaded_files]

with st.spinner("Indexing your PDF(s)... (first run may take a while)"):
    try:
        index = build_index_from_uploads(tuple(file_data))
        st.success(f"Indexed {len(uploaded_files)} file(s). Ready to chat!")
    except Exception as e:
        st.error(f"Error: {e}")
        st.stop()

# Sidebar settings
top_k = st.sidebar.slider("Number of chunks to retrieve (similarity_top_k)", 1, 10, 3)

query_engine = index.as_query_engine(
    llm=llm,
    similarity_top_k=top_k,
    response_mode="compact"
)

# Chat-style history
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

query = st.chat_input("Ask a question about your PDF(s)...")

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.write(query)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = query_engine.query(query)
                answer = str(response)
            except Exception as e:
                answer = f"Error: {e}"
        st.write(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})