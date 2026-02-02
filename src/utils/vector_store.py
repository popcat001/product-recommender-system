"""FAISS vector store for efficient similarity search"""

import numpy as np
import faiss
from pathlib import Path


class FAISSVectorStore:
    """FAISS-based vector store for item embeddings"""

    def __init__(self, embedding_dim: int = 128):
        self.embedding_dim = embedding_dim
        self.index = None
        self.item_ids = None

    def build_index(self, embeddings: np.ndarray, item_ids: np.ndarray,
                   use_gpu: bool = False):
        """
        Build FAISS index from embeddings

        Args:
            embeddings: (num_items, embedding_dim) array
            item_ids: (num_items,) array of item IDs
            use_gpu: Whether to use GPU for indexing
        """
        assert embeddings.shape[0] == len(item_ids), "Embeddings and item_ids must match"
        assert embeddings.shape[1] == self.embedding_dim, f"Expected dim {self.embedding_dim}"

        embeddings = embeddings.astype('float32')

        faiss.normalize_L2(embeddings)

        print(f"Building FAISS index for {len(embeddings):,} items...")

        if len(embeddings) < 10000:
            self.index = faiss.IndexFlatIP(self.embedding_dim)
        else:
            quantizer = faiss.IndexFlatIP(self.embedding_dim)
            self.index = faiss.IndexIVFFlat(quantizer, self.embedding_dim, 100)
            self.index.train(embeddings)

        self.index.add(embeddings)
        self.item_ids = item_ids

        print(f"✓ Index built with {self.index.ntotal:,} vectors")

    def search(self, query_embedding: np.ndarray, top_k: int = 100):
        """
        Search for top-k similar items

        Args:
            query_embedding: (embedding_dim,) or (batch_size, embedding_dim)
            top_k: Number of results to return

        Returns:
            item_ids: (batch_size, top_k) array
            scores: (batch_size, top_k) array
        """
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

        query_embedding = query_embedding.astype('float32')
        faiss.normalize_L2(query_embedding)

        scores, indices = self.index.search(query_embedding, top_k)

        item_ids = self.item_ids[indices]

        return item_ids, scores

    def save(self, index_path: str):
        """Save index to disk"""
        path = Path(index_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(path))

        np.save(str(path).replace('.faiss', '_ids.npy'), self.item_ids)

        print(f"✓ Saved FAISS index to {path}")

    def load(self, index_path: str):
        """Load index from disk"""
        self.index = faiss.read_index(str(index_path))

        ids_path = str(index_path).replace('.faiss', '_ids.npy')
        self.item_ids = np.load(ids_path)

        print(f"✓ Loaded FAISS index from {index_path}")
        print(f"  Total items: {self.index.ntotal:,}")


def build_faiss_index(embeddings_path: str, output_path: str,
                     embedding_dim: int = 128):
    """
    Build and save FAISS index from embeddings

    Args:
        embeddings_path: Path to .npy file with embeddings
        output_path: Path to save FAISS index
        embedding_dim: Dimension of embeddings
    """
    print("Building FAISS index...")

    embeddings = np.load(embeddings_path)
    print(f"Loaded embeddings: {embeddings.shape}")

    item_ids = np.arange(len(embeddings))

    vector_store = FAISSVectorStore(embedding_dim=embedding_dim)
    vector_store.build_index(embeddings, item_ids)

    vector_store.save(output_path)

    return vector_store
