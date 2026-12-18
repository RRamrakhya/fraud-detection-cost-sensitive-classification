"""Leak-safe features.

Rule: a feature for transaction i may use only transactions with a strictly EARLIER timestamp (same card). Using later rows,
or statistics computed over the whole dataset including the future, is the most common way fraud models look great offline and
fail in production. tests/test_features.py proves the rule by changing the future and checking that past features do not move.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RAW = ["amount", "hour", "is_online", "country_mismatch", "category"]
ENGINEERED = ["txn_count_1h", "txn_count_24h", "amount_sum_24h", "secs_since_prev", "amount_vs_card_mean", "new_category_for_card",
              "distinct_countries_24h"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["card_id", "ts", "txn_id"], kind="stable").reset_index(drop=True)
    out = df.copy()
    out["hour"] = (df.ts % 86_400) // 3600
    out["country_mismatch"] = (df.country != df.home_country).astype(int)
    out["is_online"] = df.is_online.astype(int)
    n = len(df)
    c1, c24, s24, since, vs_mean, new_cat, ctry24 = (np.zeros(n) for _ in range(7))
    card = df.card_id.values
    bounds = np.flatnonzero(np.r_[True, card[1:] != card[:-1], True])
    ts, amt, cat, ctry = df.ts.values, df.amount.values, df.category.values, df.country.values
    for a, b in zip(bounds[:-1], bounds[1:]):
        t, x = ts[a:b], amt[a:b]
        idx = np.arange(b - a)
        # searchsorted(..., side="left") on t - window counts earlier-or-equal rows; subtract same-timestamp rows by using "left" on t itself
        first_same = np.searchsorted(t, t, side="left")                         # rows strictly before this timestamp are [0, first_same)
        lo1 = np.searchsorted(t, t - 3600, side="left")
        lo24 = np.searchsorted(t, t - 86_400, side="left")
        c1[a:b] = np.maximum(first_same - lo1, 0)
        c24[a:b] = np.maximum(first_same - lo24, 0)
        cs = np.r_[0.0, np.cumsum(x)]
        s24[a:b] = cs[first_same] - cs[np.minimum(lo24, first_same)]
        since[a:b] = np.where(first_same > 0, t - t[np.maximum(first_same - 1, 0)], 30 * 86_400)
        prior_mean = np.where(first_same > 0, cs[first_same] / np.maximum(first_same, 1), np.nan)
        vs_mean[a:b] = np.where(np.isnan(prior_mean), 1.0, x / np.maximum(prior_mean, 1.0))
        seen: dict = {}
        for j in range(b - a):                                                  # categories seen strictly before time t[j]
            new_cat[a + j] = 0.0 if seen.get(cat[a + j], 1e18) < t[j] else 1.0
            seen[cat[a + j]] = min(seen.get(cat[a + j], 1e18), t[j])
        for j in range(b - a):
            ctry24[a + j] = len(set(ctry[a + lo24[j]:a + first_same[j]])) if first_same[j] > lo24[j] else 0
    out["txn_count_1h"], out["txn_count_24h"], out["amount_sum_24h"] = c1, c24, s24
    out["secs_since_prev"], out["amount_vs_card_mean"], out["new_category_for_card"] = since, vs_mean, new_cat
    out["distinct_countries_24h"] = ctry24
    return out.sort_values(["ts", "txn_id"], kind="stable").reset_index(drop=True)


def time_split(df: pd.DataFrame, train: float = 0.70, val: float = 0.15):
    """Chronological split by timestamp quantile: the model is always tested on a period AFTER everything it trained on."""
    t1, t2 = df.ts.quantile([train, train + val])
    return df[df.ts <= t1], df[(df.ts > t1) & (df.ts <= t2)], df[df.ts > t2]
