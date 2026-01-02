import os
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer
import numpy as np

# Initialize Pinecone
pc = Pinecone(api_key=os.getenv('PINECONE_API_KEY', 'your_pinecone_api_key_here'))
index_name = 'ecopulse-news'

# Initialize sentence transformer for embeddings
model = SentenceTransformer('all-MiniLM-L6-v2')

def create_index_if_not_exists():
    """
    Create Pinecone index if it doesn't exist.
    """
    if index_name not in pc.list_indexes().names():
        pc.create_index(
            name=index_name,
            dimension=384,  # Dimension for all-MiniLM-L6-v2
            metric='cosine',
            spec=ServerlessSpec(cloud='aws', region='us-east-1')
        )

def store_news_embedding(company: str, news_text: str, metadata: Dict):
    """
    Store news article embedding in Pinecone.
    """
    try:
        create_index_if_not_exists()
        index = pc.Index(index_name)

        # Generate embedding
        embedding = model.encode(news_text).tolist()

        # Store in Pinecone
        index.upsert(vectors=[{
            'id': f"{company}_{hash(news_text)}",
            'values': embedding,
            'metadata': {**metadata, 'company': company, 'text': news_text}
        }])
    except Exception as e:
        print(f"Error storing embedding: {e}")

def search_similar_news(company: str, query: str, top_k: int = 5) -> List[Dict]:
    """
    Search for similar news articles in Pinecone.
    """
    try:
        index = pc.Index(index_name)
        query_embedding = model.encode(query).tolist()

        results = index.query(vector=query_embedding, top_k=top_k, include_metadata=True)
        return [match.metadata for match in results.matches]
    except Exception as e:
        print(f"Error searching embeddings: {e}")
        return []
