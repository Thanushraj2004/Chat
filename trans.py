from sentence_transformers import SentenceTransformer
import faiss

DOCUMENTS = [
    "Gemini is a family of multimodal large language models developed by Google.",
    "Sentence-Transformers is a Python framework for state-of-the-art sentence, text and image embeddings."
]

def load_embedding_model():
    """Loads the local Transformer model for embeddings."""
    return SentenceTransformer('all-MiniLM-L6-v2')

def create_vector_index(docs, model):
    """Converts documents to vectors and creates a searchable FAISS index."""
    embeddings = model.encode(docs)
    dimension = embeddings.shape[1]
    
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    return index

def search_documents(query, model, index, k=2):
    """Embeds the query and searches the FAISS index for the top k matches."""
    query_embedding = model.encode([query])
    distances, indices = index.search(query_embedding, k)
    
    results = [DOCUMENTS[i] for i in indices[0]]
    return "\n".join(results)