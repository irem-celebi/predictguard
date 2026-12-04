
import numpy as np
import pandas as pd
import pytest

from predictguard.data_ingestion import COLUMN_NAMES
from predictguard.data_validation import validate_sensor_data


@pytest.fixture
def valid_data() -> pd.DataFrame:
    """Create a valid sample sensor dataset."""
    df = pd.DataFrame(
        [[1] * 26, [1] * 26],
        columns=COLUMN_NAMES,
    )
    df["cycle"] = [1, 2]

    return df


def test_valid_data(valid_data: pd.DataFrame) -> None:
    """Accept valid sensor data."""
    validate_sensor_data(valid_data)


def test_empty_data(valid_data: pd.DataFrame) -> None:
    """Reject an empty dataset."""
    df = valid_data.iloc[0:0]

    with pytest.raises(ValueError, match="empty"):
        validate_sensor_data(df)


def test_missing_values(valid_data: pd.DataFrame) -> None:
    """Reject missing sensor values."""
    valid_data["sensor_1"] = np.nan

    with pytest.raises(ValueError, match="Missing"):
        validate_sensor_data(valid_data)


def test_invalid_schema(valid_data: pd.DataFrame) -> None:
    """Reject a missing sensor column."""
    df = valid_data.drop(columns=["sensor_1"])

    with pytest.raises(ValueError, match="schema"):
        validate_sensor_data(df)


def test_non_numeric_data(valid_data: pd.DataFrame) -> None:
    """Reject non-numeric sensor values."""
    valid_data["sensor_1"] = "invalid"

    with pytest.raises(ValueError, match="Non-numeric"):
        validate_sensor_data(valid_data)


def test_infinite_values(valid_data: pd.DataFrame) -> None:
    """Reject infinite sensor values."""
    valid_data["sensor_1"] = np.inf

    with pytest.raises(ValueError, match="Infinite"):
        validate_sensor_data(valid_data)


def test_negative_cycle(valid_data: pd.DataFrame) -> None:
    """Reject negative cycle numbers."""
    valid_data["cycle"] = -1

    with pytest.raises(ValueError, match="positive"):
        validate_sensor_data(valid_data)


def test_fractional_id(valid_data: pd.DataFrame) -> None:
    """Reject fractional engine IDs."""
    valid_data["unit_id"] = 1.5

    with pytest.raises(ValueError, match="integers"):
        validate_sensor_data(valid_data)


def test_duplicate_records(valid_data: pd.DataFrame) -> None:
    """Reject duplicate engine-cycle records."""
    df = pd.concat([valid_data, valid_data])

    with pytest.raises(ValueError, match="Duplicate"):
        validate_sensor_data(df)
