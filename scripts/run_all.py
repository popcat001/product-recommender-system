"""Master script to run complete pipeline"""

import sys
import subprocess
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def run_script(script_name: str, description: str):
    """Run a Python script and handle errors"""
    print("\n" + "=" * 70)
    print(f"Running: {description}")
    print("=" * 70)

    script_path = Path(__file__).parent / script_name

    try:
        result = subprocess.run(
            [sys.executable, str(script_path)],
            check=True,
            capture_output=False
        )
        print(f"\n✓ {description} completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n✗ {description} failed with error code {e.returncode}")
        return False


def main():
    """Run complete pipeline from data generation to demo"""
    print("=" * 70)
    print("PRODUCT RECOMMENDATION SYSTEM - COMPLETE PIPELINE")
    print("=" * 70)

    steps = [
        ("generate_data.py", "Step 1: Generate Synthetic Data"),
        ("train_preranker.py", "Step 2: Train Pre-ranker (Two-Tower Model)"),
        ("build_faiss_index.py", "Step 3: Build FAISS Index"),
        ("train_ranker.py", "Step 4: Train Ranker (DeepFM Model)"),
        ("demo_pipeline.py", "Step 5: Run End-to-End Demo"),
    ]

    results = []
    for script, description in steps:
        success = run_script(script, description)
        results.append((description, success))

        if not success:
            print(f"\n⚠️  Pipeline stopped at: {description}")
            break

    print("\n" + "=" * 70)
    print("PIPELINE EXECUTION SUMMARY")
    print("=" * 70)

    for description, success in results:
        status = "✓ PASSED" if success else "✗ FAILED"
        print(f"{status}: {description}")

    all_success = all(success for _, success in results)

    if all_success:
        print("\n" + "🎉" * 35)
        print("ALL STEPS COMPLETED SUCCESSFULLY!")
        print("🎉" * 35)
    else:
        print("\n⚠️  Some steps failed. Please check the logs above.")

    print("=" * 70)


if __name__ == '__main__':
    main()
