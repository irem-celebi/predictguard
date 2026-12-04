
import pandas as pd


def add_rul(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate RUL for run-to-failure training data."""
    # Create a copy to preserve the original data.
    result = df.copy()

    # Find the final cycle of each engine.
    max_cycles = result.groupby("unit_id")["cycle"].transform("max")

    # Calculate the remaining useful life.
    result["RUL"] = max_cycles - result["cycle"]

    return result
