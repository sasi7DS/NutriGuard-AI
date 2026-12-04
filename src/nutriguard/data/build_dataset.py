"""Build the clean ingredient table, the frozen brand split and the dose reference."""
import random
from collections import defaultdict

import numpy as np
import pandas as pd

from nutriguard.config import RAW, SEED
from nutriguard.data.collect_data import read_label
from nutriguard.preprocessing.text_cleaning import clean_name, clean_unit, standard_name, to_mg


def _walk(rows, parent=None, level=0):
    for r in rows or []:
        yield r, parent, level
        yield from _walk(r.get("nestedRows"), r.get("name"), level + 1)


def ingredient_rows(rec, dsld_id):
    """Every ingredient row of one label, flattened, with its parent, operator and cleaned values."""
    out = []
    for order, (r, parent, level) in enumerate(_walk(rec.get("ingredientRows"))):
        qs = r.get("quantity") or []
        q = (qs[0] if qs else {}) or {}
        unit_std, qualifier, unit_ok = clean_unit(q.get("unit"))
        amount = q.get("quantity")
        has_amount = unit_ok and amount is not None          # '0 g Trans Fat' is a printed amount
        category = (r.get("category") or "").lower()
        out.append({
            "dsld_id": dsld_id, "row_order": order, "level": level, "parent": parent,
            "ingredient": r.get("name"), "ingredient_group": r.get("ingredientGroup"), "category": category,
            "name_clean": clean_name(r.get("name")), "name_std": standard_name(r.get("name"), r.get("ingredientGroup")),
            "operator": q.get("operator") or ("=" if has_amount else None),
            "amount": float(amount) if has_amount else None, "unit_raw": q.get("unit"),
            "unit_std": unit_std if has_amount else None, "unit_qualifier": qualifier,
            "amount_mg": to_mg(amount, unit_std) if has_amount else None,
            "has_amount": bool(has_amount),
            "is_blend": category == "blend" or bool(r.get("nestedRows")) and "blend" in str(r.get("name")).lower(),
            "serving_size_qty": q.get("servingSizeQuantity"), "serving_size_unit": q.get("servingSizeUnit"),
            "n_serving_sizes": len(qs),
        })
    return out


def load_ingredients(labels, index):
    """labels: DataFrame with dsld_id. index: label_index (dsld_id, folder, file). Returns (rows, failed ids)."""
    where = index.drop_duplicates("dsld_id").set_index("dsld_id")[["folder", "file"]]
    rows, failed = [], []
    for pid in labels["dsld_id"]:
        if pid not in where.index:
            failed.append(pid); continue
        rec, err = read_label(RAW / where.at[pid, "folder"] / where.at[pid, "file"])
        if rec is None:
            failed.append(pid); continue
        rows += ingredient_rows(rec, pid)
    return pd.DataFrame(rows), failed


def brand_split(labels, ratios, seed=SEED):
    """Assign whole brands to train / val / test, stratified by form.
    labels needs brand_key and form. Brands are taken largest first (ties in a seeded random order).
    Each brand goes to the split that is least full for that brand's own forms, where
    fill = labels it has / labels it should have, per form, weighted by the brand's form mix.
    Result: about 70/15/15 overall AND within every form. Returns a Series brand_key -> split."""
    rng = random.Random(seed)
    counts = labels.groupby(["brand_key", "form"]).size().unstack(fill_value=0)
    size = counts.sum(axis=1)
    target = {s: counts.sum() * r for s, r in ratios.items()}            # labels wanted per split and form
    have = {s: pd.Series(0.0, index=counts.columns) for s in ratios}
    assign = {}
    for b in sorted(size.index, key=lambda b: (-size[b], rng.random())):
        c = counts.loc[b]
        s = min(ratios, key=lambda k: (c * (have[k] / target[k])).sum() / c.sum())
        assign[b] = s
        have[s] += c
    return pd.Series(assign, name="split")


def build_reference(ing, min_count=5):
    """Typical dose per ingredient and unit type, from rows with an exact printed amount ('=').
    Mass units are compared in mg; IU, CFU, kcal and mL keep their own unit."""
    d = ing[ing["has_amount"] & (ing["operator"] == "=") & ing["name_std"].notna()].copy()
    d["dim"] = np.where(d["unit_std"].isin(["mcg", "mg", "g"]), "mass", d["unit_std"])
    d["value"] = np.where(d["dim"] == "mass", d["amount_mg"], d["amount"])
    d = d[d["value"] > 0]
    g = d.groupby(["name_std", "dim"])["value"]
    ref = g.agg(n="count", p5=lambda s: s.quantile(0.05), p50="median", p95=lambda s: s.quantile(0.95),
                min="min", max="max").reset_index()
    ref["std_unit"] = ref["dim"].replace({"mass": "mg"})
    cat = d.groupby("name_std")["category"].agg(lambda s: s.mode().iat[0] if s.notna().any() else None)
    ref["category"] = ref["name_std"].map(cat)
    return ref[ref["n"] >= min_count].sort_values("n", ascending=False).reset_index(drop=True)


def synonym_table(ing):
    """Every raw name seen -> its standard name, with how often. Used to read new labels."""
    d = ing.dropna(subset=["name_clean", "name_std"])
    t = d.groupby(["name_clean", "name_std"]).size().reset_index(name="count")
    t = t.sort_values(["name_clean", "count"], ascending=[True, False]).drop_duplicates("name_clean")
    return t.reset_index(drop=True)
