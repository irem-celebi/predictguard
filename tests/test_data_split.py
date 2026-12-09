
import pandas as pd

from predictguard.data_split import split_by_engine


def test_split_by_engine() -> None:
    """Ensure that training and validation engines are disjoint."""

    # Create sample data with 10 engines.
    df = pd.DataFrame({
        "unit_id": [i for i in range(1, 11) for _ in range(3)],
        "cycle": [1, 2, 3] * 10,
    })

    # Split the dataset.
    train, val = split_by_engine(df)

    # Extract unique engine IDs.
    train_engines = set(train["unit_id"])
    val_engines = set(val["unit_id"])

    # Check that there are no common engines.
    assert train_engines.intersection(val_engines) == set()

    # Check the number of engines.
    assert len(train_engines) == 8
    assert len(val_engines) == 2

    # Ensure no rows are lost.
    assert len(train) + len(val) == len(df)
