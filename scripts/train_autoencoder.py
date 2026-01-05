from __future__ import annotations

import argparse

import joblib
import pandas as pd

from fad_streaming.config import PATHS
from fad_streaming.features import build_preprocessor, split_xy
from fad_streaming.models.autoencoder import fit_autoencoder


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--threshold-percentile", type=float, default=99.0)
    args = parser.parse_args()

    PATHS.ensure()
    df = pd.read_csv(args.data)

    if "is_fraud" in df.columns:
        df_train = df[df["is_fraud"] == 0].copy()
    else:
        df_train = df

    X, _ = split_xy(df_train)
    pre = build_preprocessor()
    Xp = pre.fit_transform(X)

    bundle = fit_autoencoder(Xp, epochs=args.epochs, threshold_percentile=args.threshold_percentile)

    joblib.dump(pre, PATHS.artifacts_dir / "preprocessor.joblib")
    joblib.dump(bundle, PATHS.artifacts_dir / "autoencoder_bundle.joblib")

    print("Saved:")
    print("-", PATHS.artifacts_dir / "preprocessor.joblib")
    print("-", PATHS.artifacts_dir / "autoencoder_bundle.joblib")
    print(f"Threshold: {bundle.threshold:.6f}")


if __name__ == "__main__":
    main()
