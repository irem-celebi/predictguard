
from pathlib import Path

import pandas as pd

from predictguard.data_ingestion import load_sensor_data
from predictguard.data_validation import validate_sensor_data
from predictguard.targets import add_rul


def prepare_training_data(file_path: str | Path) -> pd.DataFrame:
    """Load, validate, and prepare training data."""

    # Step 1: Load raw data.
    df = load_sensor_data(file_path)

    # Step 2: Validate data quality.
    validate_sensor_data(df)

    # Step 3: Create the target variable.
    df = add_rul(df)

    return df


def main() -> None:
    """Run the training data preparation workflow."""

    input_path = Path("data/raw/train_FD001.txt")
    output_path = Path("data/processed/train_FD001_processed.csv")

    df = prepare_training_data(input_path)

    # Create the output directory if necessary.
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save the processed dataset.
    df.to_csv(output_path, index=False)

    print(f"Dataset shape: {df.shape}")
    print(f"Number of engines: {df['unit_id'].nunique()}")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()
