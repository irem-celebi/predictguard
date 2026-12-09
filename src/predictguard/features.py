
import pandas as pd


def add_temporal_features(
    df: pd.DataFrame,
    sensor_columns: list[str],
    window: int = 10,
) -> pd.DataFrame:
    """Generate temporal features independently for each engine."""

    # Preserve the original data and chronological order.
    result = df.sort_values(["unit_id", "cycle"]).copy()

    for sensor in sensor_columns:

        # Group measurements by engine.
        grouped = result.groupby("unit_id")[sensor]

        # Rolling mean.
        result[f"{sensor}_mean_{window}"] = grouped.transform(
            lambda x: x.rolling(window).mean()
        )

        # Rolling standard deviation.
        result[f"{sensor}_std_{window}"] = grouped.transform(
            lambda x: x.rolling(window).std()
        )

        # Previous measurement.
        result[f"{sensor}_lag_1"] = grouped.shift(1)

        # Measurement from five cycles ago.
        result[f"{sensor}_lag_5"] = grouped.shift(5)

    return result
