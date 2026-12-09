import pandas as pd

from predictguard.features import add_temporal_features


def test_engine_history_is_independent():
    df = pd.DataFrame({
        "unit_id": [1, 1, 1, 2, 2, 2],
        "cycle": [1, 2, 3, 1, 2, 3],
        "sensor_2": [40, 42, 44, 30, 32, 34],
    })

    result = add_temporal_features(
        df,
        sensor_columns=["sensor_2"],
        window=3,
    )

    # İkinci motorun ölçümlerini seç.
    engine_2 = result[result["unit_id"] == 2]

    # İlk ölçümün geçmişi olmamalı.
    assert pd.isna(engine_2["sensor_2_lag_1"].iloc[0])

    # İkinci ölçümün geçmişi 30 olmalı.
    assert engine_2["sensor_2_lag_1"].iloc[1] == 30

    # Üçüncü döngüde ortalama 32 olmalı.
    assert engine_2["sensor_2_mean_3"].iloc[2] == 32

def test_no_future_leakage():
    df = pd.DataFrame({
        "unit_id": [1, 1, 1, 1],
        "cycle": [1, 2, 3, 4],
        "sensor_2": [40, 42, 44, 46],
    })

    before = add_temporal_features(df, ["sensor_2"], window=3)

    # Gelecekteki ölçümü değiştir.
    df.loc[3, "sensor_2"] = 999

    after = add_temporal_features(df, ["sensor_2"], window=3)

    # Geçmişte üretilen özellikler değişmemeli.
    pd.testing.assert_frame_equal(
        before.iloc[:3],
        after.iloc[:3],
    )
 