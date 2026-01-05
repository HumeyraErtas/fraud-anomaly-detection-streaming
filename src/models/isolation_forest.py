from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from sklearn.ensemble import IsolationForest


@dataclass
class IsoForestBundle:
    model: IsolationForest
    threshold: float  # anomaly_score threshold


def fit_isolation_forest(
    X_train: np.ndarray,
    *,
    contamination: float = 0.01,
    random_state: int = 42,
    threshold_percentile: float = 99.0,
) -> IsoForestBundle:
    """
    anomaly_score = -decision_function (büyük = daha anomali)
    threshold: train skorlarının percentile'ı
    """
    model = IsolationForest(
        n_estimators=300,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train)

    scores = score_isolation_forest(model, X_train)
    thr = float(np.percentile(scores, threshold_percentile))
    return IsoForestBundle(model=model, threshold=thr)


def score_isolation_forest(model: IsolationForest, X: np.ndarray) -> np.ndarray:
    # decision_function: normal -> daha yüksek; anomaly -> daha düşük
    # anomaly_score: ters çeviriyoruz
    return (-model.decision_function(X)).astype(float)


def predict_alerts(scores: np.ndarray, threshold: float) -> np.ndarray:
    return (scores >= threshold).astype(int)
