import numpy as np
import pandas as pd

from predictguard.preprocessing import build_preprocessor


def test_preprocessor():
    # Küçük bir örnek motor verisi oluştur.
    df = pd.DataFrame({
        "unit_id": [1, 1, 1, 1, 1, 1],
        "cycle": [1, 2, 3, 4, 5, 6],
        "sensor_1": [50, 50, 50, 50, 50, 50],
        "sensor_2": [40, 42, 44, 46, 48, 50],
    })

    # Veri ön işleme hattını çalıştır.
    preprocessor = build_preprocessor(window=3)
    result = preprocessor.fit_transform(df)

    # Satır sayısı değişmemeli.
    assert result.shape[0] == len(df)

    # Beklenen özellik sayısı 6 olmalı.
    assert result.shape[1] == 6

    # Eksik veya sonsuz değer kalmamalı.
    assert np.isfinite(result).all()