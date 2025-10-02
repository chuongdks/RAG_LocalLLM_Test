from langchain_ollama import OllamaEmbeddings

# Create an instantiation for the embedding function. GOnna use it when create a reference file and the query itself
def get_embedding_function():
    embeddings = OllamaEmbeddings(
        model="nomic-embed-text",
    )
    
    return embeddings
