"""Script to generate synthetic dataset"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.synthetic_generator import SyntheticDataGenerator
from src.config.model_config import DATA_CONFIG


def main():
    """Generate synthetic recommendation dataset"""
    print("=" * 60)
    print("Generating Synthetic Recommendation Dataset")
    print("=" * 60)

    generator = SyntheticDataGenerator(
        num_users=DATA_CONFIG['num_users'],
        num_items=DATA_CONFIG['num_items'],
        num_interactions=DATA_CONFIG['num_interactions'],
        random_seed=42
    )

    generator.save_data(output_dir=DATA_CONFIG['data_dir'])

    print("\n" + "=" * 60)
    print("Dataset generation complete!")
    print("=" * 60)


if __name__ == '__main__':
    main()
