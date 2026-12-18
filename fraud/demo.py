"""Run: python -m fraud.demo      (about 1-2 minutes; writes reports/figures/*.png and reports/metrics.json)"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.metrics import precision_recall_curve

from .features import ENGINEERED, add_features, time_split
from .generate import make_transactions
from .modeling import (best_threshold, build_model, calibration_table, columns, evaluate, expected_cost)

ROOT = Path(__file__).resolve().parent.parent
REVIEW_COST = 5.0


def main() -> None:
    t0 = time.time()
    raw = make_transactions()
    df = add_features(raw)
    tr, va, te = time_split(df)
    print(f"Transactions: {len(df):,} on {df.card_id.nunique():,} cards over 90 days; fraud rate {df.is_fraud.mean():.2%} ({int(df.is_fraud.sum()):,} fraud txns)")
    print(f"Chronological split  train {len(tr):,} ({tr.is_fraud.mean():.2%} fraud) | validation {len(va):,} ({va.is_fraud.mean():.2%}) | test {len(te):,} ({te.is_fraud.mean():.2%})")
    print(f"Naive 'always legit' accuracy on test: {1 - te.is_fraud.mean():.2%}  <- why accuracy is useless here; we use PR-AUC and money\n")

    print("== 1. Model comparison on the TEST period (trained on the past only)")
    print(f"  {'model':<34}{'PR-AUC':>8}{'ROC-AUC':>9}{'recall@1%':>11}{'precision@1%':>14}")
    fitted, scores, metrics = {}, {}, {}
    for kind, eng, label in [("logreg", False, "Logistic regression, raw columns"), ("logreg", True, "Logistic regression + velocity feats"),
                             ("hgb", False, "Gradient boosting, raw columns"), ("hgb", True, "Gradient boosting + velocity feats")]:
        m = build_model(kind, eng)
        cols = columns(eng)
        m.fit(tr[cols], tr.is_fraud)
        p = m.predict_proba(te[cols])[:, 1]
        key = f"{kind}{'+feats' if eng else ''}"
        fitted[key], scores[key] = (m, cols), p
        metrics[key] = ev = evaluate(te.is_fraud.values, p)
        print(f"  {label:<34}{ev['pr_auc']:>8.3f}{ev['roc_auc']:>9.3f}{ev['recall_at_1pct']:>11.1%}{ev['precision_at_1pct']:>14.1%}")
    print(f"  (random scoring has PR-AUC = fraud rate = {te.is_fraud.mean():.3f})")

    print("\n== 2. Pick the alert threshold by MONEY, on the validation period")
    m, cols = fitted["hgb+feats"]
    pv = m.predict_proba(va[cols])[:, 1]
    thr, vcost = best_threshold(va.is_fraud.values, va.amount.values, pv, REVIEW_COST)
    pt = scores["hgb+feats"]
    y, amt = te.is_fraud.values, te.amount.values
    print(f"  assumptions: a missed fraud costs its amount; every flagged transaction costs ${REVIEW_COST:.0f} of analyst time")
    print(f"  chosen threshold (validation) = {thr:.4f}")
    rows = {"flag nothing": np.zeros(len(te), bool), "flag everything": np.ones(len(te), bool),
            "default threshold 0.5": pt >= 0.5, "cost-optimal threshold (from validation)": pt >= thr}
    base = expected_cost(y, amt, rows["flag nothing"], REVIEW_COST)
    print(f"  {'policy on TEST':<42}{'flagged':>8}{'fraud caught':>14}{'total cost $':>14}{'saved vs nothing':>18}")
    costs = {}
    for name, flag in rows.items():
        c = expected_cost(y, amt, flag, REVIEW_COST)
        costs[name] = c
        print(f"  {name:<42}{int(flag.sum()):>8,}{int((flag & (y == 1)).sum()):>9,}/{int(y.sum()):<4}{c:>14,.0f}{(base - c) / base:>18.1%}")
    flag = pt >= thr
    print(f"  at the chosen threshold: {flag.mean():.2%} of transactions flagged, precision {y[flag].mean():.1%}, recall {flag[y == 1].mean():.1%}")

    print("\n== 3. Calibration of the boosted model's probabilities on TEST (are scores real probabilities?)")
    cal = calibration_table(y, pt)
    print("  " + cal.round(4).to_string(index=False).replace("\n", "\n  "))

    print("\n== 4. What the model uses (permutation importance on validation, drop in PR-AUC)")
    pi = permutation_importance(m, va[cols], va.is_fraud, scoring="average_precision", n_repeats=3, random_state=0, n_jobs=1)
    order = np.argsort(-pi.importances_mean)[:6]
    for i in order:
        print(f"  {cols[i]:<26}{pi.importances_mean[i]:>8.4f}")

    print("\n== 5. Leakage check: same model, one extra feature computed from ALL labels (do NOT do this)")
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score
    leaky = df.copy()
    leaky["card_fraud_rate_all_time"] = leaky.groupby("card_id").is_fraud.transform("mean")      # uses labels of later rows
    ltr, lte = leaky[leaky.ts <= tr.ts.max()], leaky[leaky.ts > va.ts.max()]
    lcols = [c for c in cols if c != "category"] + ["card_fraud_rate_all_time"]
    lm = HistGradientBoostingClassifier(max_iter=100, random_state=0).fit(ltr[lcols], ltr.is_fraud)
    print(f"  honest features, same kind of model     : test PR-AUC {metrics['hgb+feats']['pr_auc']:.3f}")
    print(f"  + label-derived 'card fraud rate'       : test PR-AUC {average_precision_score(lte.is_fraud, lm.predict_proba(lte[lcols])[:, 1]):.3f}"
          "  <- leakage, not skill; it would collapse in production")

    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "metrics.json").write_text(json.dumps({"models": metrics, "threshold": thr, "test_costs": costs}, indent=2))
    plot(te, scores, pv, va, thr, REVIEW_COST)
    print(f"\nSaved reports/metrics.json and figures. Total runtime {time.time() - t0:.0f}s")


def plot(te, scores, pv, va, thr, review_cost) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir = ROOT / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    colors = {"logreg": "#9aa5b1", "logreg+feats": "#2a6f97", "hgb": "#e0a458", "hgb+feats": "#c8553d"}
    for k, p in scores.items():
        pr, rc, _ = precision_recall_curve(te.is_fraud, p)
        ax.plot(rc, pr, label=k, color=colors[k], lw=2)
    ax.axhline(te.is_fraud.mean(), color="#555", ls=":", label="random")
    ax.set_xlabel("recall"); ax.set_ylabel("precision"); ax.set_title("Precision-recall on the test period")
    ax.legend(); fig.tight_layout(); fig.savefig(fig_dir / "precision_recall.png", dpi=130); plt.close(fig)

    ts = np.unique(np.quantile(pv, np.linspace(0.5, 0.9995, 200)))
    c = [expected_cost(va.is_fraud.values, va.amount.values, pv >= t, review_cost) for t in ts]
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.plot(ts, c, color="#2a6f97", lw=2)
    ax.axvline(thr, color="#c8553d", ls="--", label=f"chosen threshold {thr:.3f}")
    ax.set_xscale("log"); ax.set_xlabel("probability threshold"); ax.set_ylabel("validation cost ($)")
    ax.set_title("Cost-optimal alert threshold (validation period)"); ax.legend()
    fig.tight_layout(); fig.savefig(fig_dir / "cost_vs_threshold.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
