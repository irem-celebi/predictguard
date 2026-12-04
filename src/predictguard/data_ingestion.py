
from pathlib import Path

import pandas as pd

# Define the expected column names.
COLUMN_NAMES: list[str] = (
    ["unit_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)


def load_sensor_data(file_path: str | Path) -> pd.DataFrame:
    """Load sensor measurements from a C-MAPSS text file."""

    path = Path(file_path)

    # Check whether the input file exists.
    if not path.is_file():
        raise FileNotFoundError(f"Data file not found: {path}")

    # Read whitespace-separated data without a header.
    df = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
    )

    # Check the number of columns.
    if df.shape[1] != len(COLUMN_NAMES):
        raise ValueError(
            f"Expected {len(COLUMN_NAMES)} columns, "
            f"but found {df.shape[1]}."
        )

    # Assign meaningful column names.
    df.columns = COLUMN_NAMES

    return df
