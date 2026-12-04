"""Cleaning rules for ingredient names and units, used by notebooks, OCR post-processing and the API.

Learned from the truth audit (Step 2):
  - footnote marks next to names and amounts: †, ‡, *, §, superscript digits, ®, ™
  - 'NP' and 'Not Present' both mean no amount is printed (usually blend parts)
  - unit spellings: Gram(s), Calorie(s), {Calories}, mcg DFE, mcg RAE, mL
  - a printed zero ('0 g Trans Fat') is a real amount, not a missing one (found in Step 3)
  - 'less than' amounts keep their operator ('<')
  - synonyms (Curcuma longa / Turmeric, trademarks) are resolved with NIH's ingredientGroup
"""
import re

from nutriguard.config import RULES

FOOTNOTE_RE = re.compile(r"[†‡§®™©*¹²³⁴⁵⁶⁷⁸⁹⁰]")
_NOT_PRESENT = {u.lower() for u in RULES["not_present_units"]}
_QUALIFIERS = [q.upper() for q in RULES.get("unit_qualifiers", [])]
_GENERIC = {g.lower() for g in RULES.get("generic_groups", [])}
_UNIT_LOOKUP = {spelling.lower(): std for std, spellings in RULES["unit_synonyms"].items() for spelling in spellings}
_ACTIVITY = {u.lower(): u for u in RULES.get("activity_units", [])}
_MEASURE = {u.lower() for u in RULES.get("measure_units", [])}
TO_MG = RULES["to_mg"]
KNOWN_UNITS = set(RULES["unit_synonyms"]) | set(_ACTIVITY.values()) | _MEASURE   # anything else is reported as unrecognised


def strip_footnotes(text):
    return FOOTNOTE_RE.sub("", text) if isinstance(text, str) else text


def clean_name(name):
    """'Vitamin D3 (as Cholecalciferol)®' -> 'vitamin d3'"""
    if not isinstance(name, str):
        return None
    s = strip_footnotes(name).lower()
    s = re.sub(r"\(.*?\)|\[.*?\]", " ", s)             # drop bracketed parts
    s = re.sub(r"[^a-z0-9%\-\+/ ]", " ", s)
    s = re.sub(r"\s+", " ", s).strip(" -/")
    return s or None


def standard_name(name, group=None):
    """One name per ingredient: NIH's ingredientGroup when it is specific, else the cleaned name.
    'Curcuma longa' and 'Turmeric Extract' share the group 'Turmeric' -> 'turmeric'."""
    g = clean_name(group)
    if g and g not in _GENERIC:
        return g
    return clean_name(name)


def clean_unit(unit):
    """Returns (unit_std, qualifier, has_amount_unit).
    'Gram(s)' -> ('g', None, True); 'mcg DFE' -> ('mcg', 'DFE', True); 'NP' -> (None, None, False)."""
    if not isinstance(unit, str) or not unit.strip():
        return None, None, False
    u = strip_footnotes(unit).strip()
    if u.lower() in _NOT_PRESENT:
        return None, None, False
    qual = next((q for q in _QUALIFIERS if re.search(rf"\b{q}\b", u.upper())), None)
    key = u.lower()
    if key in _UNIT_LOOKUP:
        return _UNIT_LOOKUP[key], qual, True
    base = re.sub(rf"\b({'|'.join(_QUALIFIERS)})\b", "", u, flags=re.I).strip().lower() if _QUALIFIERS else key
    if base in _UNIT_LOOKUP:
        return _UNIT_LOOKUP[base], qual, True
    if key in _ACTIVITY:
        return _ACTIVITY[key], None, True                # enzyme activity, e.g. 'HUT'
    if key in _MEASURE:
        return key, None, True
    return u.lower(), qual, True                         # unknown spelling: kept as is, counted in the report


def to_mg(amount, unit_std):
    if amount is None or unit_std not in TO_MG:
        return None
    try:
        return float(amount) * TO_MG[unit_std]
    except (TypeError, ValueError):
        return None
