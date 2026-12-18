"""Synthetic card transactions with a ~1% fraud rate and realistic fraud *patterns*.

Legit behaviour : each card has a home country, a typical spend level, a preferred set of merchant categories, mostly in-person,
                  daytime purchases, a few per week.
Fraud           : a card gets "compromised" at a random time. Within the next ~2 hours a burst of transactions follows, of one of
                  three styles: card_testing (several tiny online charges in minutes), cash_out (a few large charges in risky
                  categories) or travel_like (foreign, online, odd hours). 35% of fraud transactions are made to look ordinary
                  (home country, usual category) so that no single raw column gives the answer away.
Nothing here comes from a real person or bank.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORIES = ["grocery", "fuel", "restaurant", "online_retail", "electronics", "travel", "gift_cards", "atm_cash", "utilities", "pharmacy"]
RISKY = ["electronics", "gift_cards", "atm_cash", "online_retail"]
COUNTRIES = ["US", "GB", "DE", "FR", "IN", "BR", "CA", "AU"]


def make_transactions(n_cards: int = 6_000, days: int = 90, seed: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    horizon = days * 86_400
    home = rng.choice(COUNTRIES, n_cards, p=[.4, .1, .1, .08, .12, .08, .07, .05])
    spend = rng.lognormal(3.3, 0.45, n_cards)                         # card's typical ticket size
    rate = rng.gamma(2.0, 0.12, n_cards)                              # transactions per day
    cat_pref = rng.dirichlet(np.ones(len(CATEGORIES)) * 0.7, n_cards)

    rows = []
    for c in range(n_cards):
        k = rng.poisson(rate[c] * days)
        if k == 0:
            continue
        t = rng.integers(0, horizon, k)
        hour_shift = rng.normal(0, 1, k)
        hour = np.where(rng.random(k) < 0.07, rng.uniform(0, 24, k), (13 + 4 * hour_shift).clip(6, 23))   # 7% at any hour, incl. night
        t = t - (t % 86_400) + (hour * 3600).astype(int)
        cat = rng.choice(len(CATEGORIES), k, p=cat_pref[c])
        amt = np.round(rng.lognormal(np.log(spend[c]), 0.6, k) * np.where(rng.random(k) < 0.03, rng.uniform(3, 8, k), 1.0), 2)  # rare big buys
        online = rng.random(k) < 0.25
        abroad = rng.random(k) < 0.03
        rows.append(pd.DataFrame({"card_id": c, "ts": t, "category": np.array(CATEGORIES)[cat], "amount": amt, "is_online": online,
                                  "country": np.where(abroad, rng.choice(COUNTRIES, k), home[c]), "is_fraud": 0}))
    legit = pd.concat(rows, ignore_index=True)
    # shopping sprees: 4% of legit transactions are followed by a similar one minutes later (looks like a burst, is not fraud)
    dup = legit.sample(frac=0.04, random_state=seed).copy()
    dup["ts"] = dup.ts + rng.integers(30, 900, len(dup))
    dup["amount"] = (dup.amount * rng.uniform(0.3, 1.5, len(dup))).round(2)
    legit = pd.concat([legit, dup], ignore_index=True)

    n_compromised = int(len(legit) * 0.0025)                          # ~4 fraud txns per compromised card -> ~1% fraud
    victims = rng.choice(n_cards, n_compromised, replace=False)
    frows = []
    for c in victims:
        start = int(rng.integers(5 * 86_400, horizon - 3 * 3600))
        style = rng.choice(["card_testing", "cash_out", "travel_like"], p=[.35, .35, .30])
        k = int(rng.integers(3, 9)) if style == "card_testing" else int(rng.integers(2, 6))
        t = start + np.sort(rng.integers(0, 7_200 if style != "card_testing" else 900, k))
        if style == "card_testing":
            amt, cat, online, ctry = rng.uniform(0.5, 5, k).round(2), rng.choice(["online_retail", "gift_cards"], k), np.ones(k, bool), rng.choice(COUNTRIES, k)
        elif style == "cash_out":
            amt, cat, online, ctry = (spend[c] * rng.uniform(4, 12, k)).round(2), rng.choice(RISKY, k), rng.random(k) < 0.5, np.where(rng.random(k) < 0.6, rng.choice(COUNTRIES, k), home[c])
        else:
            amt, cat, online, ctry = (spend[c] * rng.uniform(1, 4, k)).round(2), rng.choice(CATEGORIES, k), rng.random(k) < 0.7, rng.choice([x for x in COUNTRIES if x != home[c]], k)
            night = rng.random(k) < 0.5                                                 # half of them in the small hours
            t = np.where(night, t - (t % 86_400) + rng.integers(0, 5, k) * 3600 + (t % 3600), t)
        disguise = rng.random(k) < 0.35
        ctry = np.where(disguise, home[c], ctry)
        cat = np.where(disguise, np.array(CATEGORIES)[rng.choice(len(CATEGORIES), k, p=cat_pref[c])], cat)
        frows.append(pd.DataFrame({"card_id": c, "ts": t, "category": cat, "amount": amt, "is_online": online, "country": ctry, "is_fraud": 1}))
    df = pd.concat([legit, *frows], ignore_index=True).sort_values(["ts", "card_id"], kind="stable").reset_index(drop=True)
    df["txn_id"] = np.arange(len(df))
    df["home_country"] = home[df.card_id.values]
    return df[["txn_id", "card_id", "ts", "amount", "category", "is_online", "country", "home_country", "is_fraud"]]
