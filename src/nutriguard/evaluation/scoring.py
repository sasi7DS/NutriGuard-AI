"""Score extracted items against the NIH record of each label.

Every TRUE row (an ingredient with a printed amount) gets exactly one outcome:
  correct            name found, amount within 1% and same unit
  wrong_value        name found, but the amount or unit is wrong
  read_not_matched   the amount + unit was read by OCR somewhere, but not paired with this ingredient's name
  not_read           the amount + unit does not appear anywhere in the OCR text
Every PREDICTED item is either matched to a true row (correct) or a false alarm.

  item recall    = correct / true rows
  item precision = correct / predicted items
  item F1        = 2PR / (P + R)
  amount recall  = true rows whose amount + unit OCR read anywhere (= 1 - not_read share)
"""
import numpy as np
import pandas as pd
from rapidfuzz import fuzz

from nutriguard.preprocessing.text_cleaning import clean_name

NAME_THRESHOLD = 80        # rapidfuzz token_set_ratio (0-100) needed to call two names the same ingredient
AMOUNT_TOL = 0.01          # amounts within 1% are equal (charter assumption A7)


def same_amount(a, b, tol=AMOUNT_TOL):
    if a is None or b is None or pd.isna(a) or pd.isna(b):
        return False
    return abs(a - b) <= tol * max(abs(a), abs(b)) or abs(a - b) < 1e-9


def name_score(pred, true_raw, true_std=None):
    p = clean_name(pred) or ""
    best = fuzz.token_set_ratio(p, clean_name(true_raw) or "")
    if true_std:
        best = max(best, fuzz.token_set_ratio(p, true_std))
    return best


def score_label(truth, preds, read_pairs):
    """truth: true rows of one label (ingredient, name_std, amount, unit_std).
    preds: predicted items of the label (name, amount, unit_std).
    read_pairs: every (amount, unit) pair found anywhere in the label's OCR text.
    Returns (truth with 'outcome' and 'pred_idx', preds with 'matched')."""
    truth = truth.copy()
    preds = preds.copy().reset_index(drop=True)
    truth["outcome"], truth["pred_idx"], truth["name_score"] = None, -1, 0.0
    preds["matched"] = False
    pairs = []
    for ti, t in truth.iterrows():
        for pi, p in preds.iterrows():
            s = name_score(p["name"], t["ingredient"], t.get("name_std"))
            if s >= NAME_THRESHOLD:
                ok = same_amount(p["amount"], t["amount"]) and p["unit_std"] == t["unit_std"]
                pairs.append((ok, s, ti, pi))
    used = set()
    for want_ok in (True, False):                      # first exact matches, then name-only matches
        for ok, s, ti, pi in sorted([x for x in pairs if x[0] == want_ok], key=lambda x: -x[1]):
            if truth.at[ti, "outcome"] is None and pi not in used:   # one-to-one
                used.add(pi)
                truth.at[ti, "outcome"] = "correct" if ok else "wrong_value"
                truth.at[ti, "pred_idx"], truth.at[ti, "name_score"] = pi, s
                preds.at[pi, "matched"] = ok
    for ti, t in truth.iterrows():
        if truth.at[ti, "outcome"] is None:
            seen = any(same_amount(a, t["amount"]) and u == t["unit_std"] for a, u in read_pairs)
            truth.at[ti, "outcome"] = "read_not_matched" if seen else "not_read"
    return truth, preds


def metrics(truth, preds):
    """Micro-averaged scores over all rows given."""
    n_true, n_pred = len(truth), len(preds)
    correct = int((truth["outcome"] == "correct").sum())
    r = correct / n_true if n_true else np.nan
    p = correct / n_pred if n_pred else np.nan
    f1 = 2 * p * r / (p + r) if n_pred and n_true and (p + r) > 0 else 0.0
    return {"true_rows": n_true, "pred_items": n_pred, "correct": correct,
            "item_recall": r, "item_precision": p, "item_f1": f1,
            "amount_recall": float((truth["outcome"] != "not_read").mean()) if n_true else np.nan}


def bootstrap(truth, preds, n=1000, seed=42):
    """95% interval for each metric, resampling whole labels (rows of one label are not independent)."""
    rng = np.random.default_rng(seed)
    ids = truth["dsld_id"].unique()
    tg, pg = dict(tuple(truth.groupby("dsld_id"))), dict(tuple(preds.groupby("dsld_id")))
    empty = preds.iloc[0:0]
    out = []
    for _ in range(n):
        pick = rng.choice(ids, size=len(ids), replace=True)
        out.append(metrics(pd.concat([tg[i] for i in pick]), pd.concat([pg.get(i, empty) for i in pick])))
    b = pd.DataFrame(out)
    return {k: (float(b[k].quantile(0.025)), float(b[k].quantile(0.975)))
            for k in ["item_recall", "item_precision", "item_f1", "amount_recall"]}
