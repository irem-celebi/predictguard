
from pathlib import Path

from predictguard.prepare_data import prepare_training_data


def test_prepare_training_data(tmp_path: Path) -> None:
    """Test the complete data preparation workflow."""

    # Arrange: Create a sample engine dataset.
    file_path = tmp_path / "sample.txt"

    row_1 = " ".join(["1"] * 26)
    row_2 = " ".join(["1", "2"] + ["1"] * 24)

    file_path.write_text(
        row_1 + "\n" + row_2 + "\n",
        encoding="utf-8",
    )

    # Act: Run the complete preparation workflow.
    result = prepare_training_data(file_path)

    # Assert: Check the output structure and RUL.
    assert result.shape == (2, 27)
    assert result["RUL"].tolist() == [1, 0]
