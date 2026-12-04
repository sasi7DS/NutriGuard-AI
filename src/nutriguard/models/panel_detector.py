"""M2 - panel detector: YOLOv8n (pre-trained on COCO) fine-tuned on the annotated panels.

Two scores:
  * mAP50 / mAP50-95 (ultralytics' standard detection scores, per box)
  * panel IoU (the charter's pass mark): overlap between the area covered by the true boxes and the area covered
    by the predicted boxes, per image. IoU = shared area / combined area; 1.0 = perfect, 0 = no overlap.
    Measured on areas, not single boxes, so a panel drawn as one box or as two touching boxes scores the same.
"""
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from nutriguard.config import CFG, MODELS, INTERIM, SEED

MC = CFG["m2_panel"]
RUN_DIR = MODELS / "m2_panel"
BEST = MODELS / "m2_panel_yolov8n.pt"
CROPS = INTERIM / "panel_crops"


def train(data_yaml, epochs=None, retrain=False):
    """Fine-tune YOLOv8n. Skips training if the model already exists (set retrain=True to train again)."""
    from ultralytics import YOLO
    if BEST.exists() and not retrain:
        print("Model exists, training skipped:", BEST)
        return BEST
    model = YOLO(MC["weights"])
    model.train(data=str(data_yaml), imgsz=MC["imgsz"], epochs=epochs or MC["epochs"], batch=MC["batch"],
                patience=MC["patience"], project=str(RUN_DIR), name="train", exist_ok=True, device="cpu",
                seed=SEED, deterministic=True, workers=0, plots=True, verbose=False)
    shutil.copy2(RUN_DIR / "train" / "weights" / "best.pt", BEST)
    return BEST


def load():
    from ultralytics import YOLO
    return YOLO(str(BEST))


def predict(model, image_file, conf):
    """Boxes on one image: list of (x0, y0, x1, y1, confidence) in pixels, sorted top-to-bottom, left-to-right."""
    r = model.predict(str(image_file), imgsz=MC["imgsz"], conf=conf, max_det=MC["max_panels"], device="cpu", verbose=False)[0]
    out = [(*map(float, b), float(c)) for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
    return sorted(out, key=lambda b: (round(b[1] / 50), b[0]))


def yolo_to_pixels(boxes_text, w, h):
    """'0 xc yc bw bh;0 ...' (fractions) -> [(x0, y0, x1, y1), ...] in pixels."""
    out = []
    for b in [x for x in str(boxes_text).split(";") if x.strip()] if pd.notna(boxes_text) else []:
        _, xc, yc, bw, bh = map(float, b.split())
        out.append(((xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h))
    return out


def area_iou(true_boxes, pred_boxes, w, h, grid=512):
    """IoU of the AREAS covered by two sets of boxes (drawn on a small grid for speed)."""
    if not true_boxes and not pred_boxes:
        return 1.0
    if not true_boxes or not pred_boxes:
        return 0.0
    s = grid / max(w, h)
    H, W = max(1, round(h * s)), max(1, round(w * s))

    def mask(boxes):
        m = np.zeros((H, W), bool)
        for x0, y0, x1, y1 in boxes:
            m[max(0, int(y0 * s)):max(0, int(np.ceil(y1 * s))), max(0, int(x0 * s)):max(0, int(np.ceil(x1 * s)))] = True
        return m

    a, b = mask(true_boxes), mask([p[:4] for p in pred_boxes])
    return float((a & b).sum() / max((a | b).sum(), 1))


def crop(image_file, boxes, dsld_id, margin=None):
    """Save each panel box as a crop (with a small margin). No box -> the whole image is used (fallback)."""
    margin = MC["crop_margin"] if margin is None else margin
    img = Image.open(image_file).convert("RGB")
    w, h = img.size
    CROPS.mkdir(parents=True, exist_ok=True)
    rows = []
    use = boxes if boxes else [(0, 0, w, h, 0.0)]
    for k, (x0, y0, x1, y1, c) in enumerate(use):
        mx, my = margin * w, margin * h
        X0, Y0, X1, Y1 = max(0, x0 - mx), max(0, y0 - my), min(w, x1 + mx), min(h, y1 + my)
        f = CROPS / f"{dsld_id}_{k}.jpg"
        img.crop((round(X0), round(Y0), round(X1), round(Y1))).save(f, quality=95)
        rows.append({"dsld_id": dsld_id, "crop": k, "conf": round(c, 4), "fallback_whole_image": not boxes,
                     "x0": round(X0), "y0": round(Y0), "x1": round(X1), "y1": round(Y1),
                     "crop_share": round((X1 - X0) * (Y1 - Y0) / (w * h), 4), "crop_path": str(f)})
    return rows
