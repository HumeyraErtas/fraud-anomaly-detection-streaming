from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterator, Optional

import pandas as pd


@dataclass
class StreamConfig:
    batch_size: int = 200
    sleep_seconds: float = 1.0


def stream_from_dataframe(df: pd.DataFrame, cfg: StreamConfig) -> Iterator[pd.DataFrame]:
    n = len(df)
    i = 0
    while i < n:
        batch = df.iloc[i : i + cfg.batch_size].copy()
        yield batch
        i += cfg.batch_size
        time.sleep(cfg.sleep_seconds)
