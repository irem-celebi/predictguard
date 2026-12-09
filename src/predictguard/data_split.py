
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def split_by_engine(
    df: pd.DataFrame,
    validation_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split data into independent engine groups."""

    # Configure the splitter.
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=validation_size,
        random_state=random_state,
    )

    # Split by engine IDs.
    train_idx, val_idx = next(
        splitter.split(df, groups=df["unit_id"])
    )

    # Select training and validation rows.
    train_df = df.iloc[train_idx].copy()
    val_df = df.iloc[val_idx].copy()

    return train_df, val_df
