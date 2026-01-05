from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Tuple

import joblib
import numpy as np
import pandas as pd

from .features import FEATURE_SPEC, build_preprocessor, split_xy
from .models.isolation_forest import score_isolation_forest as isof_score
from .models.isolation_forest import predict_alerts as isof_alerts

ModelType = Literal["isoforest", "autoencoder"]


@dataclass
class LoadedArtifacts:
    model_type: ModelType
    preprocessor: object
    model: object
    threshold: float


def load_artifacts(artifacts_dir: Path, model_type: ModelType = "isoforest") -> LoadedArtifacts:
    preprocessor = joblib.load(artifacts_dir / "preprocessor.joblib")

    if model_type == "isoforest":
        bundle = joblib.load(artifacts_dir / "isoforest_bundle.joblib")
        return LoadedArtifacts(
            model_type="isoforest",
            preprocessor=preprocessor,
            model=bundle.model,
            threshold=bundle.threshold,
        )

    if model_type == "autoencoder":
        bundle = joblib.load(artifacts_dir / "autoencoder_bundle.joblib")
        # Lazy import torch bundle loader
        from .models.autoencoder import AutoEncoderBundle, load_autoencoder, score_autoencoder, predict_alerts

        model = load_autoencoder(bundle)
        return LoadedArtifacts(
            model_type="autoencoder",
            preprocessor=preprocessor,
            model=model,
            threshold=bundle.threshold,
        )

    raise ValueError(f"Unknown model_type: {model_type}")


def score_batch(df: pd.DataFrame, artifacts: LoadedArtifacts) -> Tuple[np.ndarray, np.ndarray]:
    X, _ = split_xy(df)
    Xp = artifacts.preprocessor.transform(X)

    if artifacts.model_type == "isoforest":
        scores = isof_score(artifacts.model, Xp)
        alerts = isof_alerts(scores, artifacts.threshold)
        return scores, alerts

    if artifacts.model_type == "autoencoder":
        from .models.autoencoder import score_autoencoder, predict_alerts

        scores = score_autoencoder(artifacts.model, Xp)
        alerts = predict_alerts(scores, artifacts.threshold)
        return scores, alerts

    raise RuntimeError("Unsupported model_type.")
