"""Validate that the setup is complete and ready for training"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def check_dependencies():
    """Check if all required dependencies are installed"""
    print("\n" + "=" * 60)
    print("Checking Dependencies")
    print("=" * 60)

    required_packages = [
        'torch',
        'numpy',
        'pandas',
        'sklearn',
        'pydantic',
        'faiss',
        'tqdm',
        'pyarrow',
    ]

    all_ok = True
    for package in required_packages:
        try:
            __import__(package)
            print(f"✓ {package}")
        except ImportError:
            print(f"✗ {package} - NOT FOUND")
            all_ok = False

    return all_ok


def check_project_structure():
    """Check if all required files exist"""
    print("\n" + "=" * 60)
    print("Checking Project Structure")
    print("=" * 60)

    required_files = [
        'src/config/model_config.py',
        'src/data/schemas.py',
        'src/data/synthetic_generator.py',
        'src/data/dataset.py',
        'src/models/preranker/two_tower.py',
        'src/models/ranker/deepfm.py',
        'src/models/reranker/multi_armed_bandit.py',
        'src/training/preranker_trainer.py',
        'src/training/ranker_trainer.py',
        'src/inference/pipeline.py',
        'src/utils/vector_store.py',
        'src/utils/metrics.py',
        'scripts/generate_data.py',
        'scripts/train_preranker.py',
        'scripts/train_ranker.py',
        'scripts/build_faiss_index.py',
        'scripts/demo_pipeline.py',
    ]

    all_ok = True
    for file_path in required_files:
        if Path(file_path).exists():
            print(f"✓ {file_path}")
        else:
            print(f"✗ {file_path} - NOT FOUND")
            all_ok = False

    return all_ok


def check_data():
    """Check if data has been generated"""
    print("\n" + "=" * 60)
    print("Checking Data Files")
    print("=" * 60)

    data_files = [
        'data/processed/users.parquet',
        'data/processed/items.parquet',
        'data/processed/interactions.parquet',
        'data/processed/train_interactions.parquet',
    ]

    all_ok = True
    for file_path in data_files:
        path = Path(file_path)
        if path.exists():
            size_mb = path.stat().st_size / (1024 * 1024)
            print(f"✓ {file_path} ({size_mb:.2f} MB)")
        else:
            print(f"✗ {file_path} - NOT FOUND")
            all_ok = False

    if not all_ok:
        print("\n⚠️  Run 'python scripts/generate_data.py' to generate data")

    return all_ok


def check_models():
    """Check if models have been trained"""
    print("\n" + "=" * 60)
    print("Checking Trained Models")
    print("=" * 60)

    model_files = [
        ('models/preranker/two_tower.pt', 'Pre-ranker'),
        ('data/embeddings/items.npy', 'Item embeddings'),
        ('models/indexes/items.faiss', 'FAISS index'),
        ('models/ranker/deepfm.pt', 'Ranker'),
    ]

    has_models = False
    for file_path, description in model_files:
        path = Path(file_path)
        if path.exists():
            size_mb = path.stat().st_size / (1024 * 1024)
            print(f"✓ {description}: {file_path} ({size_mb:.2f} MB)")
            has_models = True
        else:
            print(f"⏳ {description}: {file_path} - Not trained yet")

    if not has_models:
        print("\n⚠️  Models not trained yet. Run training scripts:")
        print("   1. python scripts/train_preranker.py")
        print("   2. python scripts/build_faiss_index.py")
        print("   3. python scripts/train_ranker.py")

    return has_models


def print_next_steps(has_data, has_models):
    """Print what to do next"""
    print("\n" + "=" * 60)
    print("Next Steps")
    print("=" * 60)

    if not has_data:
        print("\n1. Generate synthetic data:")
        print("   python scripts/generate_data.py")
    elif not has_models:
        print("\n1. Train the pre-ranker:")
        print("   python scripts/train_preranker.py")
        print("\n2. Build FAISS index:")
        print("   python scripts/build_faiss_index.py")
        print("\n3. Train the ranker:")
        print("   python scripts/train_ranker.py")
        print("\n4. Run the demo:")
        print("   python scripts/demo_pipeline.py")
        print("\nOr run everything at once:")
        print("   python scripts/run_all.py")
    else:
        print("\n✅ Everything is ready!")
        print("\nRun the demo:")
        print("   python scripts/demo_pipeline.py")
        print("\nOr use the pipeline in your code:")
        print("   from src.inference.pipeline import load_pipeline")
        print("   pipeline = load_pipeline()")
        print("   recommendations, metadata = pipeline.recommend(user_id=0)")


def main():
    """Run all validation checks"""
    print("=" * 60)
    print("SETUP VALIDATION")
    print("=" * 60)

    deps_ok = check_dependencies()
    struct_ok = check_project_structure()
    data_ok = check_data()
    models_ok = check_models()

    print("\n" + "=" * 60)
    print("Validation Summary")
    print("=" * 60)
    print(f"Dependencies: {'✓ OK' if deps_ok else '✗ FAILED'}")
    print(f"Project Structure: {'✓ OK' if struct_ok else '✗ FAILED'}")
    print(f"Data Files: {'✓ OK' if data_ok else '⏳ PENDING'}")
    print(f"Trained Models: {'✓ OK' if models_ok else '⏳ PENDING'}")

    print_next_steps(data_ok, models_ok)

    print("\n" + "=" * 60)


if __name__ == '__main__':
    main()
