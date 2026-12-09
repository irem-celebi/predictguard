
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from predictguard.transformers import TemporalFeatureTransformer


def build_preprocessor(window: int = 10) -> Pipeline:
    """Build the preprocessing pipeline."""

    return Pipeline([
        # Yeni özellikleri üret.
        ("features", TemporalFeatureTransformer(window=window)),

        # Eksik değerleri doldur.
        ("imputer", SimpleImputer(strategy="median")),

        # Verileri ölçeklendir.
        ("scaler", StandardScaler()),
    ])
