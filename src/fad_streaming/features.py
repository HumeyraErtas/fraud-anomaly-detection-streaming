from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUM_COLS = ["amount", "hour"]
CAT_COLS = ["currency", "country", "mcc", "channel"]


@dataclass(frozen=True)
class FeatureSpec:
    num_cols: List[str]
    cat_cols: List[str]

    @property
    def all_cols(self) -> List[str]:
        return self.num_cols + self.cat_cols


FEATURE_SPEC = FeatureSpec(num_cols=NUM_COLS, cat_cols=CAT_COLS)


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline(steps=[("scaler", StandardScaler())])
    categorical = Pipeline(
        steps=[
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric, FEATURE_SPEC.num_cols),
            ("cat", categorical, FEATURE_SPEC.cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def split_xy(df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
    X = df[FEATURE_SPEC.all_cols].copy()
    # label sadece demo için; unsupervised modeller label kullanmaz
    y = df.get("is_fraud")
    y_arr = y.to_numpy(dtype=int) if y is not None else np.zeros(len(df), dtype=int)
    return X, y_arr
