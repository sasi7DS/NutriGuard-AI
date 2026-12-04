"""OCR on the panel crops from Step 7 (one label can have several crops), with automatic rotation.

Why rotation: some panels are printed sideways (e.g. label 217660). EasyOCR reads left-to-right text; on a
sideways panel its text boxes come out tall and narrow and the words are garbage. So after a first read, if
most text boxes are much taller than wide, the crop is turned 90 and 270 degrees, read again, and the reading
with the most confident text is kept. Upright crops pay nothing extra.

Result per label (cached in data/interim/ocr_crops/<dsld_id>.json, so a stopped run continues):
    {"dsld_id": "...", "seconds": 7.4,
     "crops": [{"crop": 0, "rotated": 0, "boxes": [{"text", "conf", "x0", "y0", "x1", "y1"}, ...]}, ...]}
Box coordinates are in the (rotated) crop's own pixels.
"""
import json
import time

import numpy as np
from PIL import Image

from nutriguard.config import CFG, INTERIM
from nutriguard.ocr.reader import read_image

OC = CFG["ocr"]


def _text_score(boxes):
    """How much confident text a reading found: sum of confidence x letters."""
    return sum(b["conf"] * len(b["text"].strip()) for b in boxes)


def _looks_sideways(boxes):
    """True when most text boxes are tall-and-narrow (the panel is printed sideways). On sideways text EasyOCR
    often returns many 1-2 character fragments, so every box counts, not only full words."""
    boxes = [b for b in boxes if b["text"].strip()]
    if len(boxes) < 5:
        return False
    tall = sum((b["y1"] - b["y0"]) > 1.5 * (b["x1"] - b["x0"]) for b in boxes)
    return tall / len(boxes) >= OC["sideways_share"]


def read_crop(path):
    """OCR one crop; turn it if it looks sideways. Returns (boxes, rotation in degrees)."""
    img = Image.open(path).convert("RGB")
    boxes = read_image(img, OC["crop_min_long_side"])
    if not _looks_sideways(boxes):
        return boxes, 0
    best, best_deg = boxes, 0
    for deg in (90, 270):
        b = read_image(img.rotate(deg, expand=True), OC["crop_min_long_side"])
        if _text_score(b) > _text_score(best):
            best, best_deg = b, deg
    return best, best_deg


def ocr_label(dsld_id, crop_files, cache="ocr_crops"):
    """OCR every crop of one label, or load the saved result. Returns (record, from_cache)."""
    folder = INTERIM / cache
    folder.mkdir(parents=True, exist_ok=True)
    f = folder / f"{dsld_id}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8")), True
    t = time.time()
    crops = []
    for k, path in crop_files:
        boxes, deg = read_crop(path)
        crops.append({"crop": int(k), "rotated": deg, "boxes": boxes})
    rec = {"dsld_id": str(dsld_id), "seconds": round(time.time() - t, 2), "crops": crops}
    f.write_text(json.dumps(rec), encoding="utf-8")
    return rec, False


def ocr_labels(labels, crops_by_label, cache="ocr_crops", every=10):
    """labels: DataFrame with dsld_id. crops_by_label: {dsld_id: [(k, path), ...]}.
    OCR all (cached), print progress and time left. Returns a DataFrame, one row per label."""
    import pandas as pd
    rows, new, t0, n = [], [], time.time(), len(labels)
    for i, pid in enumerate(labels["dsld_id"], 1):
        try:
            rec, cached = ocr_label(pid, crops_by_label[pid], cache)
            rows.append({"dsld_id": pid, "seconds": rec["seconds"], "crops": len(rec["crops"]),
                         "rotated_crops": sum(c["rotated"] != 0 for c in rec["crops"]),
                         "text_boxes": sum(len(c["boxes"]) for c in rec["crops"]), "from_cache": cached, "error": None})
            if not cached:
                new.append(rec["seconds"])
        except Exception as e:                       # one bad crop must not stop an overnight run
            rows.append({"dsld_id": pid, "seconds": None, "crops": 0, "rotated_crops": 0, "text_boxes": 0,
                         "from_cache": False, "error": f"{type(e).__name__}: {e}"})
        if i % every == 0 or i == n:
            left = (n - i) * (np.mean(new) if new else 0) / 60
            print(f"  {i}/{n} labels | {time.time() - t0:,.0f} s so far | about {left:,.0f} min left", flush=True)
    return pd.DataFrame(rows)


def load_label(dsld_id, cache="ocr_crops"):
    """The saved OCR record of one label (None if not read yet)."""
    f = INTERIM / cache / f"{dsld_id}.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
