"""Panel annotation (Step 5): choose images, read the boxes drawn in makesense.ai, build the YOLO dataset.

YOLO label format: one .txt file per image, one line per box:
    <class> <x_centre> <y_centre> <width> <height>        all four numbers are fractions of the image (0 to 1)
    e.g. "0 0.71 0.34 0.40 0.52" = class 0 (panel), centred at 71% across and 34% down, 40% wide, 52% tall.
An image with an empty .txt (or none) is a 'background' image: YOLO learns there is no panel in it.
"""
import io
import shutil
import zipfile
from pathlib import Path

import pandas as pd
from PIL import Image

from nutriguard.config import CFG, DATA, SEED

ANN = DATA / "annotation"
TO_LABEL = ANN / "to_label"          # the images you drag into makesense.ai
YOLO = ANN / "yolo"                  # the dataset YOLO trains on (Step 7)


def choose_images(meta, baseline_ids, per_split, seed=SEED):
    """Pick the images to annotate, per form and per frozen split.
    Test images come from the Step 4 baseline sample, so crop and whole-image OCR can be compared on the same labels."""
    parts = []
    for split, n in per_split.items():
        pool = meta[meta["split"] == split]
        if split == "test":
            pool = pool[pool["dsld_id"].isin(baseline_ids)]
        parts.append(pool.groupby("form", group_keys=False).sample(n, random_state=seed))
    return pd.concat(parts, ignore_index=True)


def copy_for_labelling(chosen, root):
    """Copy the chosen images into one flat folder, named <dsld_id>.jpg."""
    TO_LABEL.mkdir(parents=True, exist_ok=True)
    for pid, rel in zip(chosen["dsld_id"], chosen["image_path"]):
        dst = TO_LABEL / f"{pid}.jpg"
        if not dst.exists():
            shutil.copy2(Path(root) / rel, dst)
    return TO_LABEL


def read_yolo_export(path):
    """Read makesense.ai's YOLO export: a .zip, or a folder of .txt files.
    Returns {dsld_id: [(cls, xc, yc, w, h), ...]} for every .txt found (an empty list = no panel)."""
    path = Path(path)
    files = {}
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():
                if n.lower().endswith(".txt") and Path(n).name.lower() not in ("labels.txt", "classes.txt"):
                    files[Path(n).stem] = z.read(n).decode("utf-8", errors="replace")
    else:
        for f in path.glob("*.txt"):
            if f.name.lower() not in ("labels.txt", "classes.txt"):
                files[f.stem] = f.read_text(encoding="utf-8", errors="replace")
    out = {}
    for stem, text in files.items():
        boxes = []
        for line in text.splitlines():
            parts = line.split()
            if len(parts) == 5:
                boxes.append((int(float(parts[0])), *map(float, parts[1:])))
        out[stem] = boxes
    return out


def check_boxes(chosen, boxes, no_panel_ids=(), min_share=None):
    """One row per chosen image: how many boxes, their size, and any problem found.
    no_panel_ids: images you left empty on purpose (no readable panel). makesense.ai may not export a file for
    an image without boxes, so list them here; they become background images."""
    min_share = min_share if min_share is not None else CFG["annotation"]["min_box_share"]
    no_panel_ids = {str(i) for i in no_panel_ids}
    rows = []
    for _, r in chosen.iterrows():
        bx = boxes.get(r["dsld_id"])
        if bx is None and r["dsld_id"] in no_panel_ids:
            bx = []
        problems = []
        if bx is None:
            problems.append("not annotated")
            bx = []
        for c, xc, yc, w, h in bx:
            if c != 0:
                problems.append(f"class {c} (only 0 = panel allowed)")
            if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < w <= 1 and 0 < h <= 1):
                problems.append("coordinates outside the image")
            if w * h < min_share:
                problems.append(f"tiny box ({w * h:.4f} of image)")
        rows.append({"dsld_id": r["dsld_id"], "form": r["form"], "split": r["split"], "n_boxes": len(bx),
                     "box_share": round(sum(w * h for _, _, _, w, h in bx), 4),
                     "boxes": ";".join(" ".join(f"{v:.5f}" if i else str(v) for i, v in enumerate(b)) for b in bx),
                     "problem": "; ".join(sorted(set(problems)))})
    return pd.DataFrame(rows)


def build_yolo_dataset(table, root):
    """Write data/annotation/yolo/{images,labels}/{train,val,test} and data.yaml (for ultralytics, Step 7).
    Images without a box are kept as background images (empty label file). Images with problems are left out."""
    if YOLO.exists():
        shutil.rmtree(YOLO)
    ok = table[table["problem"].isin(["", None])]
    for _, r in ok.iterrows():
        for sub in ("images", "labels"):
            (YOLO / sub / r["split"]).mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(root) / r["image_path"], YOLO / "images" / r["split"] / f"{r['dsld_id']}.jpg")
        lines = [b for b in str(r["boxes"]).split(";") if b.strip()] if pd.notna(r["boxes"]) else []
        (YOLO / "labels" / r["split"] / f"{r['dsld_id']}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    names = CFG["annotation"]["class_names"]
    yaml_text = (f"path: {YOLO.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                 f"nc: {len(names)}\nnames: {names}\n")
    (YOLO / "data.yaml").write_text(yaml_text)
    return ok


def draw(ax, image_file, boxes_text, title=""):
    """Show one image with its boxes (for the visual check grid)."""
    import matplotlib.patches as patches
    img = Image.open(image_file)
    ax.imshow(img)
    ax.axis("off")
    for b in [x for x in str(boxes_text).split(";") if x.strip()] if pd.notna(boxes_text) else []:
        _, xc, yc, w, h = map(float, b.split())
        ax.add_patch(patches.Rectangle(((xc - w / 2) * img.width, (yc - h / 2) * img.height), w * img.width, h * img.height,
                                       fill=False, ec="#e63946", lw=1.5))
    ax.set_title(title, fontsize=8)


def plot_panel_share(table, forms):
    """F02: how much of the label image the panel covers, per form (box plot + one dot per image).
    The title states the finding; the right-hand text gives each form's median and how many times fewer
    pixels OCR reads on the crop (100 / median %). Returns the figure."""
    import numpy as np
    import matplotlib.pyplot as plt
    ink, ink2, dot, box = "#0b0b0b", "#52514e", "#2a78d6", "#b9b8b2"
    d = table[table["n_boxes"] > 0].copy()
    d["pct"] = d["box_share"] * 100
    order = d.groupby("form")["pct"].median().reindex(forms).dropna().sort_values().index.tolist()   # smallest panel first
    fig, ax = plt.subplots(figsize=(10, 4.2))
    rng = np.random.default_rng(0)
    for i, f in enumerate(order):
        v = d.loc[d["form"] == f, "pct"].values
        ax.boxplot(v, positions=[i], orientation="horizontal", widths=0.5, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor="none", edgecolor=box, lw=1.2), whiskerprops=dict(color=box, lw=1.2),
                   capprops=dict(color=box, lw=1.2), medianprops=dict(color=ink, lw=2))
        ax.scatter(v, i + rng.uniform(-0.18, 0.18, len(v)), s=12, color=dot, alpha=0.55, lw=0)
        med = np.median(v)
        ax.text(54, i, f"median {med:.0f}%  ·  ~{100 / med:.0f}x fewer pixels", va="center", fontsize=9, color=ink2, clip_on=False)
    ax.set_yticks(range(len(order)), order, color=ink)
    ax.set_xlim(0, 52)
    ax.set_xticks([0, 10, 20, 30, 40, 50], [f"{t}%" for t in [0, 10, 20, 30, 40, 50]], color=ink2)
    ax.invert_yaxis()
    ax.set_xlabel("share of the label image covered by the Supplement Facts panel", color=ink2)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(box)
    ax.tick_params(length=0)
    ax.grid(axis="x", color="#ecebe8", lw=0.8)
    ax.set_axisbelow(True)
    overall = d["pct"].median()
    ax.set_title(f"The panel is only ~{overall:.0f}% of a label, so whole-image OCR reads ~{100 / overall:.0f}x more than it needs",
                 loc="left", fontsize=11.5, color=ink, pad=12)
    fig.tight_layout()
    return fig
