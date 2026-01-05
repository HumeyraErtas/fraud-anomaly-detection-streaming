from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from fad_streaming.config import PATHS
from fad_streaming.scoring import load_artifacts, score_batch
from fad_streaming.storage import ScoredEvent, connect, init_db, insert_events
from fad_streaming.streaming.simulator import StreamConfig, stream_from_dataframe


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--db", type=str, default="data/stream.db")
    parser.add_argument("--model", type=str, choices=["isoforest", "autoencoder"], default="isoforest")
    parser.add_argument("--sleep", type=float, default=1.0)
    parser.add_argument("--batch", type=int, default=200)
    args = parser.parse_args()

    PATHS.ensure()

    df = pd.read_csv(args.data)
    db_path = Path(args.db)
    con = connect(db_path)
    init_db(con)

    artifacts = load_artifacts(PATHS.artifacts_dir, model_type=args.model)

    cfg = StreamConfig(batch_size=args.batch, sleep_seconds=args.sleep)

    for batch in stream_from_dataframe(df, cfg):
        scores, alerts = score_batch(batch, artifacts)
        events = []
        for row, s, a in zip(batch.itertuples(index=False), scores, alerts):
            events.append(
                ScoredEvent(
                    ts=str(row.ts),
                    tx_id=str(row.tx_id),
                    card_id=str(row.card_id),
                    amount=float(row.amount),
                    currency=str(row.currency),
                    country=str(row.country),
                    mcc=str(row.mcc),
                    channel=str(row.channel),
                    hour=int(row.hour),
                    is_fraud=int(getattr(row, "is_fraud", 0)),
                    anomaly_score=float(s),
                    is_alert=int(a),
                    model=args.model,
                )
            )
        insert_events(con, events)
        print(f"Inserted batch: {len(events)} | alerts: {int(sum(alerts))}")


if __name__ == "__main__":
    main()
