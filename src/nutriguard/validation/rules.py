"""Rule-based validation (Step 10): check every extracted item against fixed rules and the dose reference.

For each item (name, amount, unit) the rules:
  1. find its standard name: exact lookup in the synonym table (Step 3), else the closest known name
     (rapidfuzz, similarity >= NAME_MATCH); otherwise 'ingredient not in reference';
  2. check the unit is a known unit ('unit missing' otherwise) and convert mass units to mg;
  3. compare the amount with the reference for that ingredient and unit type (p5 / p50 / p95 from labels of
     training brands only): outside [p5 / margin, p95 x margin] -> 'dose too low' / 'dose too high';
  4. if the amount is out of range but x1000 or /1000 would put it back inside the range -> 'possible mg/mcg mix-up'
  5. compare with the adult safe Upper Limit (NIH ODS, config/upper_limits.yaml): above it -> 'above safe upper
     limit' (a consumer safety warning, the label may be correct); above 10 x -> 'far above upper limit' (mandatory)
     (the most dangerous label error: 1,000 times the dose).
Flags listed under mandatory_review_flags in config/ingredient_rules.yaml always go to a person; the ML review
gate (Step 11) can add reviews but never remove these.
"""
import math
import re

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

import yaml

from nutriguard.config import RULES, ROOT
from nutriguard.preprocessing.text_cleaning import KNOWN_UNITS, clean_name

NAME_MATCH = 88                        # similarity needed to accept the closest known name
MANDATORY = set(RULES["mandatory_review_flags"])
MARGIN = RULES["dose_margin"]
TO_MG = RULES["to_mg"]
UL = yaml.safe_load(open(ROOT / "config" / "upper_limits.yaml", encoding="utf-8"))
PREFORMED_A = ("retin", "palmit", "acetate")


def upper_limit_check(name_std, raw_name, amount, unit):
    """Compare one serving with the adult Tolerable Upper Intake Level (NIH ODS). Returns (ratio to UL, flags).
    Above the UL -> 'above safe upper limit' (a safety warning for the summary: the label can be correct).
    Above 10 x UL -> 'far above upper limit' (mandatory review: almost surely a reading error)."""
    lim = UL["limits"].get(name_std)
    if lim is None or amount is None or pd.isna(amount):
        return None, []
    if lim.get("preformed_only") and not any(k in str(raw_name).lower() for k in PREFORMED_A):
        return None, []                                   # vitamin A as beta-carotene: the UL does not apply
    if unit in TO_MG:
        mg = amount * TO_MG[unit]
    elif unit == "IU" and "iu_per_mg" in lim:
        mg = amount / lim["iu_per_mg"]
    else:
        return None, []
    ratio = mg / lim["amount_mg"]
    flags = []
    if ratio > 1:
        flags.append("above safe upper limit")
    if ratio > UL["far_above_factor"]:
        flags.append("far above upper limit")
    return ratio, flags


def _ocr_name_fixes(key):
    """Common OCR letter confusions in names: 'lodine' -> 'iodine', 'vilamin' -> 'vitamin', '0' -> 'o' in words."""
    k = re.sub(r"\bl(?=[aeiou])", "i", key)
    k = re.sub(r"\bvi[lt1i]a?min\b", "vitamin", k)
    return re.sub(r"(?<=[a-z])0|0(?=[a-z])", "o", k)


class NameStandardiser:
    """Raw (OCR) ingredient name -> NIH standard name. Tries, in order:
    1. exact lookup in the synonym table (Step 3) or the reference names;
    2. the same after fixing common OCR letter confusions;
    3. the closest known name (rapidfuzz token_sort_ratio >= NAME_MATCH);
    4. a standard name contained word-for-word in the raw name ('Lutein from Lutemax' -> 'lutein'); the longest wins,
       so 'vitamin' alone never becomes 'vitamin c'."""

    def __init__(self, synonyms, reference):
        self.lookup = dict(zip(synonyms["name_clean"].astype(str), synonyms["name_std"].astype(str)))
        self.std_names = sorted(set(reference["name_std"].astype(str)), key=len, reverse=True)
        for n in self.std_names:
            self.lookup.setdefault(n, n)
        self.keys = list(self.lookup)
        self.std_tokens = [(n, set(n.split())) for n in self.std_names]
        self.cache = {}

    def __call__(self, raw):
        key = clean_name(str(raw)) or str(raw).lower().strip()
        if key in self.cache:
            return self.cache[key]
        fixed = _ocr_name_fixes(key)
        if key in self.lookup:
            out = (self.lookup[key], "exact", 100.0)
        elif fixed in self.lookup:
            out = (self.lookup[fixed], "ocr fix", 100.0)
        else:
            m = process.extractOne(fixed, self.keys, scorer=fuzz.token_sort_ratio, score_cutoff=NAME_MATCH)
            if m:
                out = (self.lookup[m[0]], "fuzzy", float(m[1]))
            else:
                toks = set(fixed.split())
                inside = [n for n, t in self.std_tokens if t and t <= toks]
                out = (inside[0], "contained", 100.0) if inside else (None, "none", 0.0)
        self.cache[key] = out
        return out


def _dim(unit):
    return "mass" if unit in TO_MG else unit


def check_items(items, synonyms, reference):
    """Add the rule results to a table of extracted items (needs name, amount, unit_std)."""
    std = NameStandardiser(synonyms, reference)
    ref = {(r.name_std, r.dim): r for r in reference.itertuples()}
    known_names = set(reference["name_std"])
    rows = []
    for it in items.itertuples():
        name_std, how, score = std(it.name)
        unit = it.unit_std if isinstance(it.unit_std, str) else None
        flags = []
        if name_std is None or name_std not in known_names:
            flags.append("ingredient not in reference")
        if pd.isna(it.amount):
            flags.append("amount missing")
        if unit is None or unit not in KNOWN_UNITS:
            flags.append("unit missing")
        dim = _dim(unit) if unit else None
        value = it.amount * TO_MG[unit] if unit in TO_MG and pd.notna(it.amount) else it.amount
        r = ref.get((name_std, dim)) if name_std and dim else None
        p5 = p50 = p95 = dose_ratio = None
        if r is not None and pd.notna(value):
            p5, p50, p95 = r.p5, r.p50, r.p95
            dose_ratio = value / p50 if p50 else None
            if value < p5 / MARGIN or value > p95 * MARGIN:
                flags.append("dose too high" if value > p95 * MARGIN else "dose too low")
                if dim == "mass" and value > 0 and any(p5 / MARGIN <= value * f <= p95 * MARGIN for f in (1000, 0.001)):
                    flags.append("possible mg/mcg mix-up")
        elif name_std in known_names and dim:
            flags.append("no reference for this unit")            # e.g. vitamin D in IU when the reference is in mcg
        ul_ratio, ul_flags = upper_limit_check(name_std, it.name, it.amount, unit)
        flags += ul_flags
        rows.append({"name_std": name_std, "name_match": how, "name_match_score": score, "dim": dim,
                     "amount_std": value, "ref_p5": p5, "ref_p50": p50, "ref_p95": p95,
                     "log_dose_ratio": math.log10(dose_ratio) if dose_ratio and dose_ratio > 0 else None,
                     "ul_ratio": ul_ratio,
                     "rule_flags": "; ".join(flags), "n_flags": len(flags),
                     "mandatory_review": any(f in MANDATORY for f in flags)})
    res = pd.DataFrame(rows)
    for c in ["name_match_score", "amount_std", "ref_p5", "ref_p50", "ref_p95", "log_dose_ratio", "ul_ratio"]:
        res[c] = pd.to_numeric(res[c], errors="coerce").astype(float)   # all-None columns would stay 'object'
    return pd.concat([items.reset_index(drop=True), res], axis=1)


def plant_errors(items, kind, rng):
    """Copies of correct items with a deliberate error, to test whether the rules catch it.
    kind: 'x1000' / '/1000' (mg <-> mcg mix-up), 'x10' / '/10' (decimal point slip)."""
    f = {"x1000": 1000, "/1000": 0.001, "x10": 10, "/10": 0.1}[kind]
    out = items.copy()
    out["amount"] = out["amount"] * f
    out["planted"] = kind
    return out


def merge_duplicates(items):
    """One label can show the same panel twice (two languages, or the panel boxed twice by the detector), so the
    extractor reports the same item twice. A product page must list it once: keep the most confident copy and
    record how many copies were seen (n_copies)."""
    d = items.copy()
    d["_key"] = (d["name"].astype(str).str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip() + "|"
                 + d["amount"].round(4).astype(str) + "|" + d["unit_std"].astype(str))
    conf = d[[c for c in ["name_prob", "amount_prob", "unit_prob"] if c in d]].mean(axis=1)
    d = d.assign(_conf=conf).sort_values(["dsld_id", "_key", "_conf"], ascending=[True, True, False])
    d["n_copies"] = d.groupby(["dsld_id", "_key"])["_key"].transform("size")
    d = d.drop_duplicates(["dsld_id", "_key"]).sort_values(["dsld_id", "crop", "line_no"])
    return d.drop(columns=["_key", "_conf"]).reset_index(drop=True)
