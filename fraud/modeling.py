from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import ENGINEERED, RAW

NUM_RAW = ["amount", "hour", "is_online", "country_mismatch"]


def build_model(kind: str, use_engineered: bool, seed: int = 0) -> Pipeline:
    num = NUM_RAW + (ENGINEERED if use_engineered else [])
    if kind == "logreg":
        pre = ColumnTransformer([("num", Pipeline([("scale", StandardScaler())]), num),
                                 ("cat", OneHotEncoder(handle_unknown="ignore"), ["category"])])
        # log-ish scaling of heavy-tailed columns is left to the tree model; for the linear one keep it simple and honest
        clf = LogisticRegression(max_iter=2000, C=1.0)
    elif kind == "hgb":
        pre = ColumnTransformer([("num", "passthrough", num), ("cat", OneHotEncoder(handle_unknown="ignore"), ["category"])])
        clf = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.08, max_leaf_nodes=24, l2_regularization=1.0, random_state=seed)
    else:
        raise ValueError(kind)
    return Pipeline([("pre", pre), ("clf", clf)])


def columns(use_engineered: bool) -> list[str]:
    return NUM_RAW + (ENGINEERED if use_engineered else []) + ["category"]


def recall_precision_at_flag_rate(y: np.ndarray, p: np.ndarray, rate: float = 0.01) -> tuple[float, float]:
    """If analysts can review only the top ``rate`` of transactions by score: what share of fraud do we catch, how clean is the queue?"""
    k = max(1, int(round(len(y) * rate)))
    top = np.argsort(-p, kind="stable")[:k]
    return float(y[top].sum() / max(y.sum(), 1)), float(y[top].mean())


def evaluate(y: np.ndarray, p: np.ndarray) -> dict:
    rec, prec = recall_precision_at_flag_rate(y, p)
    return {"pr_auc": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p)),
            "recall_at_1pct": rec, "precision_at_1pct": prec}


def expected_cost(y: np.ndarray, amount: np.ndarray, flagged: np.ndarray, review_cost: float = 5.0, fn_loss_share: float = 1.0) -> float:
    """Money lost. Missed fraud costs the transaction amount; every flag (right or wrong) costs one manual review."""
    missed = (y == 1) & (~flagged)
    return float(fn_loss_share * amount[missed].sum() + review_cost * flagged.sum())


def best_threshold(y: np.ndarray, amount: np.ndarray, p: np.ndarray, review_cost: float = 5.0) -> tuple[float, float]:
    """Threshold on probability that minimises expected cost on the data given (use VALIDATION data, never the test set)."""
    cands = np.unique(np.quantile(p, np.linspace(0.5, 0.9995, 400)))
    costs = [expected_cost(y, amount, p >= t, review_cost) for t in cands]
    i = int(np.argmin(costs))
    return float(cands[i]), float(costs[i])


def calibration_table(y: np.ndarray, p: np.ndarray, edges=(0, 0.01, 0.05, 0.2, 0.5, 0.8, 1.0001)) -> pd.DataFrame:
    """Reliability table on fixed probability bins: in each bin, does the average predicted probability match the observed fraud rate?"""
    b = np.digitize(p, edges[1:-1])
    rows = []
    for i in range(len(edges) - 1):
        m = b == i
        if m.any():
            rows.append({"score_bin": f"{edges[i]:.2f}-{min(edges[i + 1], 1.0):.2f}", "n": int(m.sum()),
                         "mean_predicted": float(p[m].mean()), "observed_rate": float(y[m].mean())})
    return pd.DataFrame(rows)
