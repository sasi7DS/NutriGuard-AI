"""M5 - ML review gate: LightGBM predicts the probability that an extracted item is WRONG, from the tagger's
confidences, the OCR confidence, the rule results and simple text signals. Items above a threshold go to a person.

Decision rule:   review = mandatory rule flag  OR  P(wrong) >= threshold
The threshold is chosen by expected COST, not accuracy: a wrong value that reaches a product page costs about
20 times a needless review (config: costs.missed_error_vs_review). Cost per item at a threshold t:
    cost(t) = 20 x (wrong items NOT reviewed) + 1 x (items reviewed),   divided by the number of items.
"""
import re

import numpy as np
import pandas as pd

from nutriguard.config import CFG, SEED

FLAG_NAMES = ["ingredient not in reference", "dose too low", "dose too high", "possible mg/mcg mix-up",
              "no reference for this unit", "unit missing", "above safe upper limit", "far above upper limit"]
CATEGORICAL = ["form", "unit_std", "name_match"]
MISS_COST = CFG["costs"]["missed_error_vs_review"]


def features(df):
    """One row of model inputs per item. LightGBM handles missing values (NaN) itself."""
    X = pd.DataFrame(index=df.index)
    for c in ["name_prob", "amount_prob", "unit_prob", "ocr_conf", "name_match_score", "log_dose_ratio", "n_flags"]:
        X[c] = pd.to_numeric(df[c], errors="coerce")
    X["min_tag_prob"] = X[["name_prob", "amount_prob", "unit_prob"]].min(axis=1)
    X["in_reference"] = df["name_std"].notna().astype(int)
    amt, p5, p95 = (pd.to_numeric(df[c], errors="coerce") for c in ["amount_std", "ref_p5", "ref_p95"])
    X["below_p5"] = (amt < p5).astype(float).where(p5.notna())
    X["above_p95"] = (amt > p95).astype(float).where(p95.notna())
    X["log_amount"] = np.log10(pd.to_numeric(df["amount"], errors="coerce").clip(lower=1e-6))
    X["amount_is_round"] = (pd.to_numeric(df["amount"], errors="coerce") % 1 == 0).astype(int)
    name = df["name"].fillna("").astype(str)
    X["name_chars"] = name.str.len()
    X["name_words"] = name.str.split().str.len()
    X["name_odd_chars"] = name.map(lambda s: sum(not (c.isalnum() or c in " -,().'&") for c in s) / max(len(s), 1))
    X["name_has_digit"] = name.str.contains(r"\d").astype(int)
    X["line_chars"] = df["line"].fillna("").astype(str).str.len()
    X["less_than"] = (df["operator"] == "<").astype(int)
    X["crop"] = pd.to_numeric(df["crop"], errors="coerce")
    X["line_no"] = pd.to_numeric(df["line_no"], errors="coerce")
    X["n_copies"] = pd.to_numeric(df.get("n_copies", 1), errors="coerce")
    X["log_ul_ratio"] = np.log10(pd.to_numeric(df.get("ul_ratio", np.nan), errors="coerce").clip(lower=1e-6))
    flags = df["rule_flags"].fillna("")
    for f in FLAG_NAMES:
        X["flag_" + re.sub(r"\W+", "_", f)] = flags.str.contains(f, regex=False).astype(int)
    for c in CATEGORICAL:
        X[c] = df[c].fillna("none").astype("category")
    return X


def lgbm(seed=SEED):
    import lightgbm as lgb
    return lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=20,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                              random_state=seed, verbose=-1)


def out_of_fold(X, y, groups, make_model, n_splits=5):
    """Probabilities for every validation item from a model that did NOT see that item's brand (GroupKFold).
    These honest scores are used to calibrate and to choose the threshold, without touching the test set."""
    from sklearn.model_selection import GroupKFold
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        m = make_model()
        m.fit(X.iloc[tr], y.iloc[tr])
        oof[te] = m.predict_proba(X.iloc[te])[:, 1]
    return oof


def decide(p, mandatory, t):
    return np.asarray(mandatory, bool) | (np.asarray(p) >= t)


def cost_per_item(y, review, miss_cost=MISS_COST):
    y, review = np.asarray(y, bool), np.asarray(review, bool)
    return (miss_cost * (y & ~review).sum() + review.sum()) / len(y)


def summary(y, review, miss_cost=MISS_COST):
    y, review = np.asarray(y, bool), np.asarray(review, bool)
    tp = (y & review).sum()
    return {"recall_of_wrong": tp / max(y.sum(), 1), "review_rate": review.mean(),
            "precision": tp / max(review.sum(), 1), "missed_wrong": int((y & ~review).sum()),
            "cost_per_item": cost_per_item(y, review, miss_cost)}


def best_threshold(y, p, mandatory, grid=None):
    """Threshold with the lowest expected cost (ties -> the lower threshold, i.e. safer)."""
    grid = np.round(np.arange(0.01, 0.96, 0.01), 2) if grid is None else grid
    costs = [cost_per_item(y, decide(p, mandatory, t)) for t in grid]
    return float(grid[int(np.argmin(costs))]), pd.DataFrame({"threshold": grid, "cost_per_item": costs})


class PlattCalibrator:
    """Maps raw scores to calibrated probabilities with a 1-feature logistic regression on the log-odds
    (Platt scaling). Smooth and monotonic, so it keeps the ranking (unlike isotonic steps, which create ties)."""

    def fit(self, p, y):
        from sklearn.linear_model import LogisticRegression
        self.lr = LogisticRegression(C=1e6).fit(self._logit(p), y)
        return self

    @staticmethod
    def _logit(p):
        p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def predict(self, p):
        return self.lr.predict_proba(self._logit(p))[:, 1]


def logreg_gate():
    """Baseline gate: logistic regression on the same features (missing values filled, categories one-hot)."""
    from sklearn.compose import ColumnTransformer, make_column_selector
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    num = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
    cat = OneHotEncoder(handle_unknown="ignore")
    pre = ColumnTransformer([("num", num, make_column_selector(dtype_exclude="category")),
                             ("cat", cat, make_column_selector(dtype_include="category"))])
    return make_pipeline(pre, LogisticRegression(max_iter=2000, C=1.0))
