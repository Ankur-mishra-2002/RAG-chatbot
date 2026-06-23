from pathlib import Path
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama

# Initialize the embedding model
embed_model = OllamaEmbedding(
    model_name="nomic-embed-text",
    request_timeout=300.0,
)

# Initialize the LLM
llm = Ollama(
    model="llama3.1:latest",
    request_timeout=300.0,
    temperature=0.1,
)

Settings.embed_model = embed_model
Settings.llm = llm


def load_and_index_documents(data_dir="data"):
    """Load documents and create vector index"""
    if not Path(data_dir).exists():
        raise FileNotFoundError(f"Data directory '{data_dir}' not found. Please create it and add your PDF files.")

    docs = SimpleDirectoryReader(data_dir).load_data()

    if not docs:
        raise ValueError(f"No documents found in {data_dir}")

    index = VectorStoreIndex.from_documents(docs, embed_model=embed_model)
    return index


def create_query_engine(index, similarity_top_k=3):
    """Create query engine with specified retrieval parameters"""
    query_engine = index.as_query_engine(
        llm=llm,
        similarity_top_k=similarity_top_k,
        response_mode="compact"
    )
    return query_engine


def main():
    print("Loading and indexing documents... (this may take a moment)")
    try:
        index = load_and_index_documents()
    except Exception as e:
        print(f"Error: {e}")
        return

    query_engine = create_query_engine(index)
    print("Ready! Ask questions about your PDF(s). Type 'exit' or 'quit' to stop.\n")

    while True:
        query = input("Your question: ").strip()

        if query.lower() in ("exit", "quit"):
            print("Goodbye!")
            break

        if not query:
            continue

        try:
            response = query_engine.query(query)
            print(f"\nAnswer: {response}\n")
        except Exception as e:
            print(f"Error while answering: {e}\n")


if __name__ == "__main__":
    main()