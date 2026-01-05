from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import List, Tuple

import numpy as np
import pandas as pd


MCCS = ["grocery", "fuel", "ecommerce", "travel", "electronics", "restaurant", "atm", "pharmacy"]
COUNTRIES = ["TR", "DE", "NL", "GB", "US", "AE", "BG", "GR"]
CHANNELS = ["pos", "ecom", "atm"]
CURRENCIES = ["TRY", "EUR", "USD"]


@dataclass
class GenConfig:
    n: int = 200_000
    n_cards: int = 30_000
    fraud_rate: float = 0.01
    start: datetime = datetime(2025, 1, 1, 0, 0, 0)
    days: int = 30
    seed: int = 42


def _choice(rng: np.random.Generator, items: List[str], p: List[float] | None = None) -> str:
    return str(rng.choice(items, p=p))


def generate_transactions(cfg: GenConfig) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.seed)

    card_ids = [f"C{idx:06d}" for idx in range(cfg.n_cards)]
    base_country = rng.choice(COUNTRIES, size=cfg.n_cards, p=[0.68, 0.06, 0.06, 0.06, 0.05, 0.05, 0.02, 0.02])
    base_currency = np.where(base_country == "TR", "TRY", rng.choice(["EUR", "USD"], size=cfg.n_cards, p=[0.7, 0.3]))

    # time
    total_seconds = cfg.days * 24 * 3600
    offsets = rng.integers(0, total_seconds, size=cfg.n)
    ts = [cfg.start + timedelta(seconds=int(s)) for s in offsets]
    ts.sort()

    card_idx = rng.integers(0, cfg.n_cards, size=cfg.n)
    cards = np.array(card_ids, dtype=object)[card_idx]
    hours = np.array([t.hour for t in ts], dtype=int)

    # normal amount distribution (log-normal)
    amount = rng.lognormal(mean=3.2, sigma=0.8, size=cfg.n)  # ~ 20-200 range mostly (scale depends)
    amount = np.clip(amount, 1.0, 30_000.0)

    # channel
    channel = rng.choice(CHANNELS, size=cfg.n, p=[0.72, 0.25, 0.03]).astype(object)

    # mcc depends on channel
    mcc = []
    for ch in channel:
        if ch == "atm":
            mcc.append("atm")
        else:
            mcc.append(_choice(rng, MCCS, p=[0.28, 0.12, 0.22, 0.06, 0.1, 0.16, 0.0, 0.06]))
    mcc = np.array(mcc, dtype=object)

    country = base_country[card_idx].astype(object)
    currency = base_currency[card_idx].astype(object)

    # fraud injection
    is_fraud = (rng.random(cfg.n) < cfg.fraud_rate).astype(int)

    # Fraud patterns: high amount, foreign country, odd hour, ecom spikes
    for i in np.where(is_fraud == 1)[0]:
        pattern = rng.integers(0, 4)
        if pattern == 0:
            amount[i] *= rng.uniform(8, 20)
            amount[i] = min(amount[i], 30_000.0)
        elif pattern == 1:
            # foreign country switch
            country[i] = _choice(rng, COUNTRIES, p=[0.05, 0.10, 0.10, 0.10, 0.25, 0.20, 0.10, 0.10])
            currency[i] = "USD" if country[i] in ["US", "AE"] else "EUR"
        elif pattern == 2:
            # weird hour
            hours[i] = int(rng.choice([0, 1, 2, 3, 4, 23]))
        else:
            # ecom electronics high
            channel[i] = "ecom"
            mcc[i] = "electronics"
            amount[i] *= rng.uniform(4, 12)
            amount[i] = min(amount[i], 30_000.0)

    tx_id = [f"T{idx:09d}" for idx in range(cfg.n)]
    df = pd.DataFrame(
        {
            "ts": [t.isoformat() for t in ts],
            "tx_id": tx_id,
            "card_id": cards,
            "amount": amount.astype(float),
            "currency": currency,
            "country": country,
            "mcc": mcc,
            "channel": channel,
            "hour": hours.astype(int),
            "is_fraud": is_fraud.astype(int),
        }
    )
    return df
