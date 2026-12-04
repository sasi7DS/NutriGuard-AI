"""Baseline extractor: hand-written rules (regular expressions) on OCR text boxes. No learning.

It is deliberately simple: it is the FLOOR that every learned model must beat (charter: M3 must beat it by 0.05 F1).

How it reads a label
  1. Rows: OCR boxes whose vertical centres are close are put on one row ("Vitamin C" ... "100 mg").
  2. Segments: inside a row, boxes close together left-to-right are joined ("Vitamin D (as" + "cholecalciferol)").
     Far-apart boxes stay separate, so text from a neighbouring panel is not glued to an ingredient name.
  3. Amount: the first "number + unit" in a segment ("50 mcg", "5g", "<1 g", "1,000 IU", "82,5 mg").
  4. Name: the text before the amount in the same segment, otherwise the nearest segment to its left.
  5. 'Calories 20' (no unit) becomes kcal.
OCR cleanup (Step 9, applied to every segment): common misreads next to numbers are repaired before any rule
runs: letter O inside or before a number -> 0 ("8Omcg", "Og"); a lone 9 after a number -> g ("3 9" = "3 g");
"q" after a number -> g ("0q"); "m8"/"m9" -> mg ("970m8"); a number and its unit in two separate boxes are joined.
Known blind spots (left for the learned model): name after the amount ("Includes 4 g Added Sugars"),
names split over two lines, OCR misreads inside numbers ("Tomg" for "10 mg"), several panels side by side.
"""
import re

from nutriguard.preprocessing.text_cleaning import clean_unit

# OCR often misreads units; these fixes are applied only to the unit word right after a number
OCR_UNIT_FIX = {"mcq": "mcg", "meg": "mcg", "mog": "mcg", "ug": "mcg", "µg": "mcg", "μg": "mcg",
                "mq": "mg", "rng": "mg", "gm": "g", "grams": "g", "gram": "g", "i.u.": "IU", "iu": "IU",
                "cal": "kcal", "calories": "kcal", "ml": "mL", "billion cfu": "billion cfu"}

NUM = r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:[.,]\d+)?)"
UNIT = (r"(?P<unit>billion\s+cfu|cfu|mcg(?:\s*(?:dfe|rae))?|µg|μg|ug|mcq|meg|mog|"
        r"mg(?:\s*(?:ne|dfe|ate|rae))?|mq|rng|kcal|calories|cal|grams?|gm|g|i\.u\.|iu|ml)(?![a-z])")
AMOUNT_RE = re.compile(rf"(?P<op><|less than)?\s*{NUM}\s*{UNIT}", re.I)
NUMBER_ONLY_RE = re.compile(rf"^\s*{NUM}\s*$")
SKIP_NAMES = ("serving size", "servings per", "amount per", "% daily", "daily value", "per serving",
              "each serving", "per container", "supplement facts", "nutrition facts")


def to_number(text):
    """'1,000' -> 1000.0 (thousands comma); '82,5' -> 82.5 (decimal comma); '2.5' -> 2.5"""
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", text):
        return float(text.replace(",", ""))
    return float(text.replace(",", "."))


def _std_unit(raw):
    u = re.sub(r"\s+", " ", raw.strip().lower())
    u = OCR_UNIT_FIX.get(u, u)
    return clean_unit(u)[0]


UNIT_START_RE = re.compile(rf"^\s*{UNIT}", re.I)


def fix_ocr_text(text):
    """Repair common OCR misreads around amounts. Only touches characters next to digits."""
    t = re.sub(r"(?<=\d)[Oo]", "0", text)                                   # 8Omcg -> 80mcg, 2O0 -> 200
    t = re.sub(r"(?<![A-Za-z])[Oo](?=\d)", "0", t)                           # O5 -> 05
    t = re.sub(r"(?<![A-Za-z])[Oo](?=\s?(?:mg|mcg|g)\b)", "0", t)            # Og, O mg -> 0g, 0 mg
    t = re.sub(r"(?<=\d)\s?m[89](?![\d])", " mg", t)                          # 970m8 -> 970 mg
    t = re.sub(r"(?<=\d)\s?q\b", " g", t)                                     # 0q -> 0 g
    t = re.sub(r"(?<![\d.,])(\d+(?:\.\d+)?) 9(?=\s*$|\s+\d{1,3}\s?%|\s+[<*†])", r"\1 g", t)   # "3 9" / "3 9 1%" -> 3 g
    return t


def _join_split_amounts(segs):
    """'150' | 'mg' in two segments (boxes far apart) -> one segment '150 mg'."""
    out = []
    for s in segs:
        if out and NUMBER_ONLY_RE.match(out[-1]["text"]) and UNIT_START_RE.match(s["text"]):
            prev = out[-1]
            prev["text"] = prev["text"].strip() + " " + s["text"].strip()
            prev["x1"], prev["y0"], prev["y1"] = max(prev["x1"], s["x1"]), min(prev["y0"], s["y0"]), max(prev["y1"], s["y1"])
            prev["conf"] = min(prev["conf"], s["conf"])
        else:
            out.append(s)
    return out


def group_rows(boxes):
    """Put boxes on rows by their vertical centre. Returns a list of rows, each sorted left to right."""
    items = sorted(boxes, key=lambda b: (b["y0"] + b["y1"]) / 2)
    rows = []
    for b in items:
        yc, h = (b["y0"] + b["y1"]) / 2, max(b["y1"] - b["y0"], 1)
        for r in rows:
            if abs(yc - r["yc"]) <= 0.5 * min(h, r["h"]):
                r["boxes"].append(b)
                r["yc"] = sum((x["y0"] + x["y1"]) / 2 for x in r["boxes"]) / len(r["boxes"])
                break
        else:
            rows.append({"yc": yc, "h": h, "boxes": [b]})
    return [sorted(r["boxes"], key=lambda b: b["x0"]) for r in rows]


def segments(row, gap_factor=1.5):
    """Join boxes of one row that are close together (gap below gap_factor x text height)."""
    segs = []
    for b in row:
        h = max(b["y1"] - b["y0"], 1)
        if segs and b["x0"] - segs[-1]["x1"] <= gap_factor * h:
            s = segs[-1]
            s["text"] += " " + b["text"]
            s["x1"], s["y0"], s["y1"] = max(s["x1"], b["x1"]), min(s["y0"], b["y0"]), max(s["y1"], b["y1"])
            s["conf"] = min(s["conf"], b["conf"])
        else:
            segs.append({k: b[k] for k in ("text", "conf", "x0", "y0", "x1", "y1")})
    for sg in segs:
        sg["text"] = fix_ocr_text(sg["text"])
    return _join_split_amounts(segs)


def _clean_name(text):
    s = re.sub(r"^[\s*†‡•·\-:.,;]+|[\s*†‡•·\-:.,;(]+$", "", text)
    return s if re.search(r"[A-Za-z]{2}", s) else None


def amounts_in_text(text):
    """Every (amount, standard unit) pair in a piece of text. Used to score what OCR read."""
    out = []
    for m in AMOUNT_RE.finditer(text):
        u = _std_unit(m.group("unit"))
        if u:
            out.append((to_number(m.group("num")), u))
    return out


def _item(name, m, conf, line, *segs):
    unit_std = _std_unit(m.group("unit"))
    if not unit_std:
        return None
    return {"name": name, "operator": "<" if m.group("op") else "=", "amount": to_number(m.group("num")),
            "unit_raw": m.group("unit"), "unit_std": unit_std, "conf": conf, "line": line, **_box(*segs)}


CALORIES_RE = re.compile(r"\bcalories\b[^\d%]{0,12}(\d{1,4})(?!\s*%|\d)", re.I)


def read_pairs(boxes):
    """Every (amount, standard unit) pair OCR read on one image or crop, line by line.
    Includes 'Calories 20' (no unit printed) as (20, 'kcal')."""
    pairs = []
    for row in group_rows(boxes):
        segs = segments(row)
        for sg in segs:
            pairs += amounts_in_text(sg["text"])
        line = " ".join(sg["text"] for sg in segs)
        for m in CALORIES_RE.finditer(line):        # 'Calories 20' and 'Calories from Fat 10' both print kcal
            pairs.append((float(m.group(1)), "kcal"))
    return pairs


def extract(boxes):
    """OCR boxes of one label -> list of items {name, operator, amount, unit_raw, unit_std, conf, line, x0..y1}."""
    items = []
    for row in group_rows(boxes):
        segs = segments(row)
        line = " | ".join(x["text"] for x in segs)
        used = set()
        for i, s in enumerate(segs):
            if i in used:
                continue
            nxt = segs[i + 1] if i + 1 < len(segs) else None
            name = _clean_name(s["text"]) if not AMOUNT_RE.match(s["text"]) else None
            # 1) name here, amount at the start of the next segment: "Vitamin D (2000 IU)" | "50 mcg"
            if nxt and name and not name.lower().startswith(SKIP_NAMES):
                m = AMOUNT_RE.match(nxt["text"])
                if m:
                    it = _item(name, m, min(s["conf"], nxt["conf"]), line, s, nxt)
                    if it:
                        items.append(it); used.add(i + 1)
                        continue
                n = NUMBER_ONLY_RE.match(nxt["text"])
                if n and name.lower().startswith("calories"):           # "Calories" | "20"
                    items.append({"name": "Calories", "operator": "=", "amount": to_number(n.group("num")),
                                  "unit_raw": "", "unit_std": "kcal", "conf": min(s["conf"], nxt["conf"]),
                                  "line": line, **_box(s, nxt)})
                    used.add(i + 1)
                    continue
            # 2) name and amount in the same segment: "Vitamin C 100 mg"
            m = AMOUNT_RE.search(s["text"])
            if not m:
                continue
            name = _clean_name(s["text"][:m.start()])
            if not name and i > 0 and (i - 1) not in used and not AMOUNT_RE.search(segs[i - 1]["text"]):
                name = _clean_name(segs[i - 1]["text"])
            if name and not name.lower().startswith(SKIP_NAMES):
                it = _item(name, m, s["conf"], line, s)
                if it:
                    items.append(it)
    return items


def _box(*segs):
    return {"x0": min(s["x0"] for s in segs), "y0": min(s["y0"] for s in segs),
            "x1": max(s["x1"] for s in segs), "y1": max(s["y1"] for s in segs)}
