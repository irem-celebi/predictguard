
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from predictguard.features import add_temporal_features


class TemporalFeatureTransformer(TransformerMixin, BaseEstimator):

    def __init__(self, window: int = 10):
        self.window = window

    def fit(self, X: pd.DataFrame, y=None):
        # Sütunlardaki farklı değer sayılarını bul.
        counts = X.nunique()

        # Değişken sensörleri seç.
        self.sensor_columns_ = [
            col for col in X.columns
            if col.startswith("sensor_") and counts[col] > 1
        ]

        # Çıkarılacak sütunları belirle.
        self.drop_columns_ = [
            col for col in X.columns
            if col == "unit_id" or counts[col] == 1
        ]

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        # Fit işleminin yapıldığını kontrol et.
        check_is_fitted(self)

        # Önceden yazdığımız fonksiyonu kullan.
        result = add_temporal_features(
            X,
            sensor_columns=self.sensor_columns_,
            window=self.window,
        )

        # Gereksiz sütunları çıkar.
        result = result.drop(columns=self.drop_columns_)

        # X ve y satırlarının sıralamasını koru.
        return result.loc[X.index]
