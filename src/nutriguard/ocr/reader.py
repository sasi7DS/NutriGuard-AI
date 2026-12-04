"""Read text from label images with EasyOCR, and cache the result per label so OCR runs only once.

    boxes = read_image("data/images/tablets/49313.jpg")
    -> [{"text": "Supplement Facts", "conf": 0.99, "x0": .., "y0": .., "x1": .., "y1": ..}, ...]
    (coordinates are always in the ORIGINAL image's pixels, even when the image was enlarged for reading)

Why a cache: OCR is the slowest step (5 to 30 s per image on a CPU). Each result is saved as
data/interim/<cache>/<dsld_id>.json, so a stopped run continues, and later notebooks reuse the text.
"""
import json
import time

import numpy as np
from PIL import Image

from nutriguard.config import CFG, INTERIM

_READER = None


def get_reader():
    """Load EasyOCR once (the first call downloads its models, about 100 MB). Uses the GPU if there is one."""
    global _READER
    if _READER is None:
        import easyocr
        import torch
        _READER = easyocr.Reader(CFG["ocr"]["languages"], gpu=torch.cuda.is_available(), verbose=False)
    return _READER


def prepare(img, min_long_side=None):
    """Enlarge small images so the long side is at least min_long_side pixels (small text is unreadable
    otherwise). Large images are left as they are. Returns (RGB array, scale)."""
    img = img.convert("RGB")
    target = min_long_side if min_long_side is not None else CFG["ocr"]["min_long_side"]
    scale = max(1.0, target / max(img.size)) if target else 1.0
    if scale > 1.0:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    return np.array(img), scale


def read_image(img_or_path, min_long_side=None):
    """OCR one image. Returns a list of text boxes in original-image coordinates."""
    img = Image.open(img_or_path) if not isinstance(img_or_path, Image.Image) else img_or_path
    arr, scale = prepare(img, min_long_side)
    out = []
    for box, text, conf in get_reader().readtext(arr):
        xs, ys = [p[0] for p in box], [p[1] for p in box]
        out.append({"text": text, "conf": round(float(conf), 4),
                    "x0": round(min(xs) / scale, 1), "y0": round(min(ys) / scale, 1),
                    "x1": round(max(xs) / scale, 1), "y1": round(max(ys) / scale, 1)})
    return out


def ocr_cached(dsld_id, image_file, cache="ocr_whole", min_long_side=None):
    """OCR one label, or load the saved result. Returns (boxes, seconds, from_cache)."""
    folder = INTERIM / cache
    folder.mkdir(parents=True, exist_ok=True)
    f = folder / f"{dsld_id}.json"
    if f.exists():
        d = json.loads(f.read_text(encoding="utf-8"))
        return d["boxes"], d["seconds"], True
    t = time.time()
    boxes = read_image(image_file, min_long_side)
    sec = round(time.time() - t, 2)
    f.write_text(json.dumps({"dsld_id": str(dsld_id), "seconds": sec, "boxes": boxes}), encoding="utf-8")
    return boxes, sec, False


def ocr_many(labels, cache="ocr_whole", min_long_side=None, every=10):
    """labels: DataFrame with dsld_id and image_file. OCR every label (cached), print progress and time left.
    Returns a DataFrame: dsld_id, seconds, n_boxes, from_cache."""
    import pandas as pd
    rows, new_secs, t0 = [], [], time.time()
    n = len(labels)
    for i, (pid, path) in enumerate(zip(labels["dsld_id"], labels["image_file"]), 1):
        try:
            boxes, sec, cached = ocr_cached(pid, path, cache, min_long_side)
            rows.append({"dsld_id": pid, "seconds": sec, "n_boxes": len(boxes), "from_cache": cached, "error": None})
            if not cached:
                new_secs.append(sec)
        except Exception as e:                       # a broken image must not stop the run
            rows.append({"dsld_id": pid, "seconds": None, "n_boxes": 0, "from_cache": False, "error": f"{type(e).__name__}: {e}"})
        if i % every == 0 or i == n:
            left = (n - i) * (np.mean(new_secs) if new_secs else 0) / 60
            print(f"  {i}/{n} labels | {time.time() - t0:,.0f} s so far | about {left:,.0f} min left", flush=True)
    return pd.DataFrame(rows)
