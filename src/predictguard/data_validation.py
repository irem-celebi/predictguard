
import numpy as np
import pandas as pd

from predictguard.data_ingestion import COLUMN_NAMES


def validate_sensor_data(df: pd.DataFrame) -> None:
    """Validate the structure and quality of sensor data."""

    # Check whether the dataset is empty.
    if df.empty:
        raise ValueError("Dataset is empty.")

    # Check expected columns.
    if df.columns.tolist() != COLUMN_NAMES:
        raise ValueError("Invalid column schema.")

    # Check missing values.
    if df.isna().any().any():
        raise ValueError("Missing values detected.")

    # Check numeric data types.
    if not all(
        pd.api.types.is_numeric_dtype(dtype)
        for dtype in df.dtypes
    ):
        raise ValueError("Non-numeric values detected.")

    # Check infinite values.
    if not np.isfinite(df.to_numpy()).all():
        raise ValueError("Infinite values detected.")

    # Validate engine IDs and cycle numbers.
    identifiers = df[["unit_id", "cycle"]]

    if (identifiers <= 0).any().any():
        raise ValueError("Engine IDs and cycles must be positive.")

    if (identifiers % 1 != 0).any().any():
        raise ValueError("Engine IDs and cycles must be integers.")

    # Check duplicate engine-cycle combinations.
    if df.duplicated(subset=["unit_id", "cycle"]).any():
        raise ValueError("Duplicate engine-cycle records detected.")
