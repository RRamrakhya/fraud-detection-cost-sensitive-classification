import numpy as np
import pandas as pd
import pytest

from fraud.features import ENGINEERED, add_features, time_split
from fraud.generate import make_transactions
from fraud.modeling import best_threshold, build_model, columns, evaluate, expected_cost, recall_precision_at_flag_rate


@pytest.fixture(scope="module")
def data():
    raw = make_transactions(n_cards=2500, days=60, seed=1)
    return raw, add_features(raw)


def test_generator_shape_and_determinism(data):
    raw, _ = data
    again = make_transactions(n_cards=2500, days=60, seed=1)
    assert raw.equals(again)
    assert 0.006 < raw.is_fraud.mean() < 0.02 and raw.txn_id.is_unique and raw.ts.is_monotonic_increasing


def test_features_hand_checked():
    df = pd.DataFrame({"txn_id": [0, 1, 2, 3], "card_id": [7, 7, 7, 7], "ts": [1000, 1600, 1600, 90_000], "amount": [10.0, 20.0, 30.0, 40.0],
                       "category": ["a", "b", "a", "a"], "is_online": [False] * 4, "country": ["US", "US", "DE", "US"],
                       "home_country": ["US"] * 4, "is_fraud": [0] * 4})
    f = add_features(df).set_index("txn_id")
    assert f.txn_count_1h.tolist() == [0, 1, 1, 0]                 # txn 2 shares txn 1's timestamp: not "earlier", so not counted
    assert f.txn_count_24h.tolist() == [0, 1, 1, 0]                # 90000 - 86400 = 3600 > 1600: both early txns are out of the window
    assert f.amount_sum_24h.tolist() == [0.0, 10.0, 10.0, 0.0]
    assert f.new_category_for_card.tolist() == [1, 1, 0, 0]
    assert f.country_mismatch.tolist() == [0, 0, 1, 0]
    assert f.secs_since_prev[1] == 600 and f.secs_since_prev[0] == 30 * 86_400


def test_features_never_use_the_future(data):
    raw, feats = data
    cut = raw.ts.quantile(0.6)
    tampered = raw.copy()
    mask = tampered.ts > cut
    tampered.loc[mask, "amount"] *= 50
    tampered.loc[mask, "country"] = "BR"
    tampered.loc[mask, "category"] = "gift_cards"
    f2 = add_features(tampered)
    a = feats[feats.ts <= cut].set_index("txn_id")[ENGINEERED].sort_index()
    b = f2[f2.ts <= cut].set_index("txn_id")[ENGINEERED].sort_index()
    pd.testing.assert_frame_equal(a, b)


def test_time_split_is_chronological_and_disjoint(data):
    _, feats = data
    tr, va, te = time_split(feats)
    assert tr.ts.max() < va.ts.min() and va.ts.max() < te.ts.min()
    assert len(tr) + len(va) + len(te) == len(feats) and set(tr.txn_id).isdisjoint(te.txn_id)


def test_model_beats_random_and_features_help(data):
    _, feats = data
    tr, va, te = time_split(feats)
    res = {}
    for eng in (False, True):
        m = build_model("hgb", eng)
        m.fit(tr[columns(eng)], tr.is_fraud)
        res[eng] = evaluate(te.is_fraud.values, m.predict_proba(te[columns(eng)])[:, 1])
    assert res[True]["pr_auc"] > 5 * te.is_fraud.mean()
    assert res[True]["pr_auc"] > res[False]["pr_auc"]


def test_cost_function_and_threshold():
    y = np.array([1, 0, 0, 1, 0]); amt = np.array([100.0, 10, 10, 50, 10])
    assert expected_cost(y, amt, np.zeros(5, bool), 5.0) == 150.0
    assert expected_cost(y, amt, np.ones(5, bool), 5.0) == 25.0
    assert expected_cost(y, amt, np.array([1, 0, 0, 0, 0], bool), 5.0) == 55.0
    p = np.array([.9, .2, .1, .8, .05] * 40); yy = np.array([1, 0, 0, 1, 0] * 40); aa = np.array([100.0, 10, 10, 50, 10] * 40)
    t, c = best_threshold(yy, aa, p, 5.0)
    assert c <= expected_cost(yy, aa, np.zeros(200, bool), 5.0) and c <= expected_cost(yy, aa, np.ones(200, bool), 5.0)


def test_recall_at_flag_rate():
    y = np.array([0] * 90 + [1] * 10); p = np.r_[np.linspace(0, .5, 90), np.linspace(.6, 1, 10)]
    rec, prec = recall_precision_at_flag_rate(y, p, 0.10)
    assert rec == 1.0 and prec == 1.0
    assert build_model("logreg", True) is not None
    with pytest.raises(ValueError):
        build_model("svm", True)


def test_calibration_table_bins():
    from fraud.modeling import calibration_table
    y = np.array([0, 0, 1, 1]); p = np.array([0.001, 0.02, 0.6, 0.9])
    t = calibration_table(y, p)
    assert t.n.sum() == 4 and t.observed_rate.tolist()[-1] == 1.0
