
from pathlib import Path

import pytest

from predictguard.data_ingestion import (
    COLUMN_NAMES,
    load_sensor_data,
)


def test_load_sensor_data(tmp_path: Path) -> None:
    """Check whether a valid sensor file is loaded correctly."""

    # Arrange: Create a temporary data file.
    file_path = tmp_path / "sample.txt"

    row = " ".join(["1"] * 26)
    file_path.write_text(row + "\n", encoding="utf-8")

    # Act: Load the sample data.
    result = load_sensor_data(file_path)

    # Assert: Check the shape and column names.
    assert result.shape == (1, 26)
    assert result.columns.tolist() == COLUMN_NAMES


def test_missing_file(tmp_path: Path) -> None:
    """Check whether a missing file raises an error."""

    file_path = tmp_path / "missing.txt"

    with pytest.raises(FileNotFoundError):
        load_sensor_data(file_path)


def test_invalid_column_count(tmp_path: Path) -> None:
    """Check whether an invalid column count is rejected."""

    file_path = tmp_path / "invalid.txt"

    row = " ".join(["1"] * 25)
    file_path.write_text(row + "\n", encoding="utf-8")

    with pytest.raises(ValueError):
        load_sensor_data(file_path)
