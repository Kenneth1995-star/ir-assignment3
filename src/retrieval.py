import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
import config

class RAGRetriever:
    """
    Manages Embedding and Retrieval.
    
    ASSIGNMENT REQUIREMENT 4.2 & 4.3:
    - "Use a pretrained sentence embedding model... run locally." -> all-MiniLM-L6-v2
    - "Build a similarity index (e.g. FAISS)."
    - "Retrieve top-k... Rank results."
    
    HOW DOES THIS LINK TO COURSE NOTES:
    - Slide 11 (Dense Passage Retrieval): Matches query vector (emb_q) with document vector (emb_d).
    - Slide 12 (Architecture): Shows ANN Index looking up embeddings.
    """
    def __init__(self):
        print("Loading Embedding Model...")
        self.embedder = SentenceTransformer(config.EMBEDDING_MODEL)
        self.index = None
        self.df_chunks = None

    def build_index(self, df_chunks):
        self.df_chunks = df_chunks
        print("Computing embeddings...")
        
        # 1. Encode Documents
        embeddings = self.embedder.encode(df_chunks['text'].tolist(), show_progress_bar=True)
        embeddings = embeddings.astype('float32')

        # Normalize for Cosine Similarity (Slide 20 mentions Cosine Similarity)
        faiss.normalize_L2(embeddings)

        # 2. Build FAISS Index
        dimension = embeddings.shape[1]
        
        # We use IndexFlatIP (Inner Product) on normalized vectors which equals Cosine Similarity.
        # This is an exact search, suitable for small datasets (<10k chunks).
        self.index = faiss.IndexFlatIP(dimension) 
        self.index.add(embeddings)
        print(f" Index built with {self.index.ntotal} vectors.")

    def retrieve(self, query, k=config.TOP_K):
        # 1. Encode Query
        query_vec = self.embedder.encode([query]).astype('float32')
        faiss.normalize_L2(query_vec)
        
        # 2. Search Index (Rank results)
        distances, indices = self.index.search(query_vec, k)
        
        results = []
        for i, idx in enumerate(indices[0]):
            if idx == -1: continue
            row = self.df_chunks.iloc[idx]
            results.append({
                "rank": i + 1,
                "score": float(distances[0][i]),
                "title": row['title'],
                "text": row['text']
            })
            
        return pd.DataFrame(results)