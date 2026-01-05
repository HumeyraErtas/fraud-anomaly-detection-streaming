from __future__ import annotations

import argparse
from pathlib import Path

from fad_streaming.config import PATHS
from fad_streaming.data.generate_data import GenConfig, generate_transactions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="data/transactions.csv")
    parser.add_argument("--n", type=int, default=200_000)
    parser.add_argument("--fraud-rate", type=float, default=0.01)
    args = parser.parse_args()

    PATHS.ensure()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    cfg = GenConfig(n=args.n, fraud_rate=args.fraud_rate)
    df = generate_transactions(cfg)
    df.to_csv(out, index=False)
    print(f"Wrote: {out} (rows={len(df)})")


if __name__ == "__main__":
    main()
