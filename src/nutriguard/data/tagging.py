"""Build the tagger dataset (Step 8): OCR lines -> tokens -> tags, labelled automatically from the NIH record.

The tagger (M3, Step 9) reads one OCR line at a time and tags every token:
    B-ING  first word of an ingredient name       I-ING  next words of the same name
    B-AMT  the amount (a number)                  B-UNIT the unit right after it
    I-UNIT the second word of a unit ('Billion CFU', 'mcg DFE')
    O      anything else (% Daily Value, headings, footnotes, directions ...)
    "Vitamin C (as ascorbic acid) 500 mg 556%"  ->
     B-ING   I-ING O  O   I-ING   I-ING  B-AMT B-UNIT O O

How the tags are made without hand-labelling (weak supervision):
  1. find a number followed by a unit whose value and unit match one of the label's true rows (within 1%);
  2. near it (up to 10 tokens before, or 6 after, for "Includes 3 g Added Sugars"), find the run of words that
     best matches that row's ingredient name (rapidfuzz similarity >= NAME_MIN);
  3. tag that name, amount and unit; each true row is used once per label. Everything else is O.
These tags can be wrong in places (OCR errors, two rows with the same amount), which is why the tagger is finally
scored against the NIH record itself (item F1, as in Step 4), not only against these tags.
"""
import re

from rapidfuzz import fuzz

from nutriguard.evaluation.scoring import same_amount
from nutriguard.models.regex_baseline import _std_unit, group_rows, segments, to_number
from nutriguard.preprocessing.text_cleaning import KNOWN_UNITS, _QUALIFIERS as QUALIFIERS, clean_name

TAGS = ["O", "B-ING", "I-ING", "B-AMT", "B-UNIT", "I-UNIT"]
NAME_MIN = 70                      # similarity (0-100) needed between a word run and the true (or standard) name
TOKEN_RE = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:[.,]\d+)?|[A-Za-zµμ][A-Za-z0-9µμ]*(?:['’\-][A-Za-z0-9]+)*|[^\sA-Za-z\d]")
NUMBER_RE = re.compile(r"^\d{1,3}(?:,\d{3})+(?:\.\d+)?$|^\d+(?:[.,]\d+)?$")
WORD_RE = re.compile(r"[A-Za-zµμ]")


def tokenize(text):
    """'Vitamin D3 (as cholecalciferol) 25mcg' -> ['Vitamin', 'D3', '(', 'as', 'cholecalciferol', ')', '25', 'mcg']"""
    return TOKEN_RE.findall(text)


def lines_from_crops(record):
    """OCR record of one label -> list of lines {crop, line_no, text, conf}, top to bottom inside each crop."""
    out = []
    for c in record["crops"]:
        for i, row in enumerate(group_rows(c["boxes"])):
            segs = segments(row)
            text = " ".join(s["text"] for s in segs).strip()
            if text:
                out.append({"crop": c["crop"], "line_no": i, "text": text, "conf": round(min(s["conf"] for s in segs), 4)})
    return out


def _unit_at(tokens, j):
    """Standard unit starting at token j. Returns (unit, tokens used): 'mg' -> ('mg', 1);
    'mcg DFE' -> ('mcg', 2); 'Billion CFU' -> ('CFU', 2). Unknown words -> (None, 0)."""
    if j >= len(tokens) or not WORD_RE.search(tokens[j]):
        return None, 0
    nxt = tokens[j + 1] if j + 1 < len(tokens) else ""
    if tokens[j].lower() in ("billion", "million") and nxt.lower() == "cfu":
        return "CFU", 2
    unit = _std_unit(tokens[j])
    if unit not in KNOWN_UNITS:
        return None, 0
    if nxt.upper() in QUALIFIERS:
        return unit, 2
    return unit, 1


def _best_name_span(tokens, lo, hi, names):
    """The run of tokens inside [lo, hi) that best matches any of the names (the label's own name and NIH's
    standard name, e.g. 'Folic Acid' / 'folate'). Returns (start, end, score)."""
    targets = [clean_name(n) or str(n).lower() for n in names if isinstance(n, str) and n.strip()]
    best = (None, None, 0)
    for i in range(lo, hi):
        if not WORD_RE.search(tokens[i]):
            continue
        for j in range(i + 1, min(hi, i + 12) + 1):
            if not WORD_RE.search(tokens[j - 1]):
                continue
            span = " ".join(tokens[i:j]).lower()
            s = max(fuzz.token_sort_ratio(span, t) for t in targets)
            if s > best[2] or (s == best[2] and best[0] is not None and j - i > best[1] - best[0]):
                best = (i, j, s)
    return best


def tag_line(tokens, truth, used):
    """Tags for one line. truth: DataFrame of the label's true rows (ingredient, amount, unit_std);
    used: set of truth index values already matched in this label (updated in place)."""
    tags = ["O"] * len(tokens)
    for a, tok in enumerate(tokens):
        if not NUMBER_RE.match(tok) or tags[a] != "O":
            continue
        unit, width = _unit_at(tokens, a + 1)
        if not unit and any(t.lower() == "calories" for t in tokens[max(0, a - 4):a]):
            unit, width = "kcal", 0                 # 'Calories 20': no unit printed, the amount alone is tagged
        if not unit:
            continue
        value = to_number(tok)
        cands = [i for i, r in truth.iterrows() if i not in used and r["unit_std"] == unit and same_amount(value, r["amount"])]
        best = None
        for i in cands:
            names = [truth.at[i, "ingredient"], truth.at[i, "name_std"] if "name_std" in truth else None]
            left = _best_name_span(tokens, max(0, a - 10), a, names)
            right = _best_name_span(tokens, a + 1 + width, min(len(tokens), a + 1 + width + 6), names)
            span = max(left, right, key=lambda s: s[2])
            if span[2] >= NAME_MIN and (best is None or span[2] > best[1][2]):
                best = (i, span)
        if best is None:
            continue
        i, (s, e, _) = best
        if any(t != "O" for t in tags[s:e]):
            continue
        used.add(i)
        tags[s] = "B-ING"
        for k in range(s + 1, e):
            tags[k] = "I-ING"
        tags[a] = "B-AMT"
        if width >= 1:
            tags[a + 1] = "B-UNIT"
        if width == 2:
            tags[a + 2] = "I-UNIT"                 # 'Billion CFU', 'mcg DFE'
    return tags


def tag_label(record, truth):
    """All lines of one label with tokens and tags. Returns (lines, number of true rows matched)."""
    truth = truth[truth["has_amount"]].reset_index(drop=True)
    used, out = set(), []
    for ln in lines_from_crops(record):
        toks = tokenize(ln["text"])
        out.append({**ln, "tokens": toks, "tags": tag_line(toks, truth, used) if len(truth) else ["O"] * len(toks)})
    return out, len(used), len(truth)
