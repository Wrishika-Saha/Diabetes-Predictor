"""
preprocess.py
=============
Data loading and preprocessing for the diabetes prediction pipeline.

Pipeline stages (matching the original research notebook):
    1. Load CSV
    2. Label-encode categorical columns (gender, target)
    3. Impute missing values with column mean
    4. Cap outliers using the IQR rule
    5. Min-Max scale all feature columns to [0, 1]

The `DataPreprocessor` class is stateful: it remembers the encoders and
scaler it was fit with, so the exact same transformation can later be
applied to a single new patient record at inference time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

from src.utils import TARGET_COLUMN, get_logger

logger = get_logger(__name__)


@dataclass
class DataPreprocessor:
    """Encapsulates every stateful preprocessing step of the pipeline.

    Attributes:
        target_column: Name of the label column in the raw CSV.
        categorical_columns: Columns that need LabelEncoder treatment.
        feature_columns: Populated after `fit_transform` — the ordered
            list of feature column names the model expects.
        scaler: Fitted MinMaxScaler (available after fit_transform).
        label_encoders: Dict mapping column name -> fitted LabelEncoder.
    """

    target_column: str = TARGET_COLUMN
    categorical_columns: Tuple[str, ...] = ("gender",)
    feature_columns: List[str] = field(default_factory=list)
    scaler: MinMaxScaler = field(default_factory=MinMaxScaler)
    label_encoders: Dict[str, LabelEncoder] = field(default_factory=dict)
    _outlier_bounds: Dict[str, Tuple[float, float]] = field(default_factory=dict)

    # ------------------------------------------------------------------ #
    # Loading
    # ------------------------------------------------------------------ #
    @staticmethod
    def load_csv(path: str | Path) -> pd.DataFrame:
        """Load the raw dataset from disk."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"Dataset not found at '{path}'. Place your diabetes CSV "
                f"there or pass --data-path to train.py. See data/README.md."
            )
        df = pd.read_csv(path)
        logger.info("Loaded dataset with shape %s", df.shape)
        return df

    # ------------------------------------------------------------------ #
    # Fit + transform (training time)
    # ------------------------------------------------------------------ #
    def fit_transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Fit encoders/scaler on training data and return (X, y) arrays."""
        df = df.copy()

        # 1) Encode target and categorical features
        for col in self.categorical_columns:
            if col in df.columns:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le

        target_encoder = LabelEncoder()
        df[self.target_column] = target_encoder.fit_transform(
            df[self.target_column].astype(str)
        )
        self.label_encoders[self.target_column] = target_encoder

        # 2) Missing value imputation (column mean, numeric only)
        missing_before = int(df.isnull().sum().sum())
        df.fillna(df.mean(numeric_only=True), inplace=True)
        logger.info("Missing values: before=%d after=%d", missing_before,
                    int(df.isnull().sum().sum()))

        # 3) Determine feature columns
        self.feature_columns = [c for c in df.columns if c != self.target_column]

        # 4) IQR outlier capping (bounds are stored for inference-time reuse)
        outliers_capped = 0
        for col in self.feature_columns:
            q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
            iqr = q3 - q1
            lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            outliers_capped += int(((df[col] < lower) | (df[col] > upper)).sum())
            df[col] = df[col].clip(lower=lower, upper=upper)
            self._outlier_bounds[col] = (float(lower), float(upper))
        logger.info("Outliers capped: %d", outliers_capped)

        # 5) Min-Max scaling to [0, 1]
        df[self.feature_columns] = self.scaler.fit_transform(df[self.feature_columns])

        X = df[self.feature_columns].to_numpy(dtype=float)
        y = df[self.target_column].to_numpy(dtype=int)
        logger.info("Preprocessing complete. Features: %s", self.feature_columns)
        return X, y

    # ------------------------------------------------------------------ #
    # Transform only (inference time — single row or batch, no target)
    # ------------------------------------------------------------------ #
    def transform_new(self, record: pd.DataFrame) -> np.ndarray:
        """Apply the already-fitted transformations to new patient data.

        Args:
            record: DataFrame with the same raw feature columns used at
                training time (no target column required).
        """
        record = record.copy()

        for col in self.categorical_columns:
            if col in record.columns and col in self.label_encoders:
                le = self.label_encoders[col]
                record[col] = record[col].astype(str).map(
                    lambda v, le=le: le.transform([v])[0] if v in le.classes_ else -1
                )

        record.fillna(0, inplace=True)

        for col in self.feature_columns:
            if col in self._outlier_bounds:
                lower, upper = self._outlier_bounds[col]
                record[col] = record[col].clip(lower=lower, upper=upper)

        record = record[self.feature_columns]
        return self.scaler.transform(record.to_numpy(dtype=float))

    def decode_target(self, encoded_labels: np.ndarray) -> np.ndarray:
        """Map encoded integer labels back to their original string form."""
        le = self.label_encoders[self.target_column]
        return le.inverse_transform(encoded_labels)
