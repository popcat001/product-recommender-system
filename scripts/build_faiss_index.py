"""Script to build FAISS index from item embeddings"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.vector_store import build_faiss_index
from src.config.model_config import DATA_CONFIG, PRERANKER_CONFIG


def main():
    """Build FAISS index from pre-computed item embeddings"""
    print("=" * 60)
    print("Building FAISS Index")
    print("=" * 60)

    embedding_dir = Path(DATA_CONFIG['embedding_dir'])
    embeddings_path = embedding_dir / 'items.npy'

    if not embeddings_path.exists():
        print(f"\nError: Embeddings not found at {embeddings_path}")
        print("Please run train_preranker.py first to generate embeddings.")
        return

    model_dir = Path(DATA_CONFIG['model_dir'])
    index_dir = model_dir / 'indexes'
    index_dir.mkdir(parents=True, exist_ok=True)
    index_path = index_dir / 'items.faiss'

    print(f"\nInput: {embeddings_path}")
    print(f"Output: {index_path}")

    build_faiss_index(
        embeddings_path=str(embeddings_path),
        output_path=str(index_path),
        embedding_dim=PRERANKER_CONFIG['embedding_dim']
    )

    print("\n" + "=" * 60)
    print("FAISS index built successfully!")
    print("=" * 60)


if __name__ == '__main__':
    main()
