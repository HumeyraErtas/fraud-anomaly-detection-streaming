from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def _safe_div(a: float, b: float) -> float:
    return a / b if b != 0 else 0.0


def psi_numeric(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    ref = ref.astype(float)
    cur = cur.astype(float)

    quantiles = np.linspace(0, 1, bins + 1)
    cuts = np.unique(np.quantile(ref, quantiles))
    if len(cuts) < 3:
        return 0.0

    ref_counts, _ = np.histogram(ref, bins=cuts)
    cur_counts, _ = np.histogram(cur, bins=cuts)

    ref_pct = ref_counts / max(ref_counts.sum(), 1)
    cur_pct = cur_counts / max(cur_counts.sum(), 1)

    eps = 1e-6
    ref_pct = np.clip(ref_pct, eps, 1.0)
    cur_pct = np.clip(cur_pct, eps, 1.0)

    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def psi_categorical(ref: pd.Series, cur: pd.Series, top_k: int = 20) -> float:
    ref = ref.astype(str)
    cur = cur.astype(str)

    ref_freq = ref.value_counts(normalize=True)
    cur_freq = cur.value_counts(normalize=True)

    # Top-k + OTHER
    cats = list(ref_freq.head(top_k).index)
    def compress(s: pd.Series) -> pd.Series:
        s2 = s.where(s.isin(cats), other="__OTHER__")
        return s2

    ref2 = compress(ref).value_counts(normalize=True)
    cur2 = compress(cur).value_counts(normalize=True)

    all_cats = sorted(set(ref2.index).union(set(cur2.index)))
    eps = 1e-6

    psi = 0.0
    for c in all_cats:
        r = float(ref2.get(c, 0.0))
        k = float(cur2.get(c, 0.0))
        r = max(r, eps)
        k = max(k, eps)
        psi += (k - r) * np.log(k / r)
    return float(psi)


def compute_psi(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    numeric_cols: List[str],
    cat_cols: List[str],
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for col in numeric_cols:
        out[col] = psi_numeric(ref_df[col].to_numpy(), cur_df[col].to_numpy())
    for col in cat_cols:
        out[col] = psi_categorical(ref_df[col], cur_df[col])
    return out
