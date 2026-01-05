from __future__ import annotations

import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd


@dataclass
class ScoredEvent:
    ts: str
    tx_id: str
    card_id: str
    amount: float
    currency: str
    country: str
    mcc: str
    channel: str
    hour: int
    is_fraud: int  # synthetic label (for demo)
    anomaly_score: float
    is_alert: int
    model: str


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path), check_same_thread=False)
    con.execute("PRAGMA journal_mode=WAL;")
    return con


def init_db(con: sqlite3.Connection) -> None:
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS scored_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT,
            tx_id TEXT,
            card_id TEXT,
            amount REAL,
            currency TEXT,
            country TEXT,
            mcc TEXT,
            channel TEXT,
            hour INTEGER,
            is_fraud INTEGER,
            anomaly_score REAL,
            is_alert INTEGER,
            model TEXT
        );
        """
    )
    con.execute("CREATE INDEX IF NOT EXISTS idx_scored_ts ON scored_events(ts);")
    con.execute("CREATE INDEX IF NOT EXISTS idx_scored_alert ON scored_events(is_alert);")
    con.commit()


def insert_events(con: sqlite3.Connection, events: Iterable[ScoredEvent]) -> None:
    rows = [asdict(e) for e in events]
    if not rows:
        return
    con.executemany(
        """
        INSERT INTO scored_events (
            ts, tx_id, card_id, amount, currency, country, mcc, channel, hour,
            is_fraud, anomaly_score, is_alert, model
        ) VALUES (
            :ts, :tx_id, :card_id, :amount, :currency, :country, :mcc, :channel, :hour,
            :is_fraud, :anomaly_score, :is_alert, :model
        );
        """,
        rows,
    )
    con.commit()


def read_recent(con: sqlite3.Connection, limit: int = 2000) -> pd.DataFrame:
    return pd.read_sql_query(
        "SELECT * FROM scored_events ORDER BY id DESC LIMIT ?;",
        con,
        params=(limit,),
    )


def read_alerts(con: sqlite3.Connection, limit: int = 200) -> pd.DataFrame:
    return pd.read_sql_query(
        "SELECT * FROM scored_events WHERE is_alert=1 ORDER BY id DESC LIMIT ?;",
        con,
        params=(limit,),
    )


def read_since_id(con: sqlite3.Connection, last_id: int) -> pd.DataFrame:
    return pd.read_sql_query(
        "SELECT * FROM scored_events WHERE id > ? ORDER BY id ASC;",
        con,
        params=(last_id,),
    )


def get_max_id(con: sqlite3.Connection) -> Optional[int]:
    cur = con.execute("SELECT MAX(id) FROM scored_events;")
    row = cur.fetchone()
    return int(row[0]) if row and row[0] is not None else None
