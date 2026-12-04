
import pandas as pd

from predictguard.targets import add_rul


def test_add_rul_calculates_correct_values() -> None:
    """Check RUL calculation for multiple engines."""

    # Arrange: Create sample engine data.
    df = pd.DataFrame({
        "unit_id": [1, 1, 1, 2, 2],
        "cycle": [1, 2, 3, 1, 2],
    })

    # Act: Execute the function.
    result = add_rul(df)

    # Assert: Compare actual and expected results.
    expected_rul = [2, 1, 0, 1, 0]

    assert result["RUL"].tolist() == expected_rul


def test_add_rul_preserves_original_data() -> None:
    """Ensure that the original DataFrame is not modified."""

    df = pd.DataFrame({
        "unit_id": [1, 1],
        "cycle": [1, 2],
    })

    original = df.copy()

    add_rul(df)

    pd.testing.assert_frame_equal(df, original)
