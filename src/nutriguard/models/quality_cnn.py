"""M1 - image quality checker: a small CNN trained from scratch that says "usable" or "not usable (retake photo)".

Why patches, not the whole image: blur and noise live in fine detail (the edges of letters). Shrinking a
2,000 px label to 128 px would erase exactly that detail. So every image is first scaled to a fixed size
(long side 1,024 px, so 'blur of 3 px' means the same thing on every label), then the most text-rich
128 x 128 patches are cut out. The CNN judges patches; the image score is the average over its patches.

Why synthetic damage: the 3,000 NIH images are clean scans, and there is no set of real bad phone photos with
labels. So the 'not usable' examples are made by damaging clean patches in the ways phone photos go wrong
(blur, motion blur, too dark, washed out by glare, too small, noisy). Clean patches also get MILD changes,
so the model learns "unreadable" rather than "anything changed".
"""
import io
import json
import math
import random

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageFilter

from nutriguard.config import CFG

QC = CFG["m1_quality"]
DAMAGES = ["blur", "motion_blur", "dark", "washed_out", "low_resolution", "noise"]


# ------------------------------------------------------------------ patches
def load_scaled(path, long_side=None):
    """Grayscale image scaled so its long side is long_side pixels."""
    long_side = long_side or QC["long_side"]
    img = Image.open(path).convert("L")
    s = long_side / max(img.size)
    return img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.BILINEAR)


def text_patches(img, n=None, size=None, candidates=60, rng=None):
    """The n most detailed size x size patches (highest edge energy), so blank areas are skipped."""
    n, size = n or QC["patches_per_image"], size or QC["patch_size"]
    rng = rng or np.random.default_rng(0)
    a = np.asarray(img, dtype=np.float32)
    if a.shape[0] < size or a.shape[1] < size:
        a = np.pad(a, ((0, max(0, size - a.shape[0])), (0, max(0, size - a.shape[1]))), constant_values=255)
    h, w = a.shape
    picks = []
    for _ in range(candidates):
        y, x = rng.integers(0, h - size + 1), rng.integers(0, w - size + 1)
        p = a[y:y + size, x:x + size]
        energy = np.abs(np.diff(p, axis=0)).mean() + np.abs(np.diff(p, axis=1)).mean()
        picks.append((energy, y, x))
    picks.sort(reverse=True)
    return np.stack([a[y:y + size, x:x + size] for _, y, x in picks[:n]]).astype(np.uint8)


# ------------------------------------------------------------------ damage
def _motion_kernel(length, angle):
    k = np.zeros((length, length), np.float32)
    c = length // 2
    for t in np.linspace(-c, c, length * 2):
        x, y = int(round(c + t * math.cos(angle))), int(round(c + t * math.sin(angle)))
        if 0 <= x < length and 0 <= y < length:
            k[y, x] = 1
    return k / k.sum()


def damage(patch, kind, rng):
    """Make a patch unreadable in one of six ways (strength drawn from the 'not usable' range in config)."""
    r = QC["damage"][kind]
    v = rng.uniform(*r)
    img = Image.fromarray(patch)
    if kind == "blur":
        out = np.asarray(img.filter(ImageFilter.GaussianBlur(v)), np.float32)
    elif kind == "motion_blur":
        import cv2
        out = cv2.filter2D(patch.astype(np.float32), -1, _motion_kernel(int(v) | 1, rng.uniform(0, math.pi)),
                           borderType=cv2.BORDER_REFLECT)
    elif kind == "dark":                                   # a dark photo is also noisy: the camera boosts a weak signal
        out = patch.astype(np.float32) * v + rng.normal(0, rng.uniform(4, 10), patch.shape)
    elif kind == "washed_out":
        out = patch.astype(np.float32) * (1 - v) + 255 * v
    elif kind == "low_resolution":
        s = patch.shape[0]
        small = img.resize((max(1, round(s / v)),) * 2, Image.BILINEAR)
        out = np.asarray(small.resize((s, s), Image.BILINEAR), np.float32)
    elif kind == "noise":
        out = patch.astype(np.float32) + rng.normal(0, v, patch.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def mild(patch, rng):
    """Small, harmless changes a good photo can have (still 'usable')."""
    m = QC["mild"]
    img = Image.fromarray(patch)
    if rng.random() < 0.5:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0, m["blur"])))
    a = np.asarray(img, np.float32) * rng.uniform(*m["brightness"])
    a = a + rng.normal(0, rng.uniform(0, m["noise"]), a.shape)
    a = np.clip(a, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        buf = io.BytesIO()
        Image.fromarray(a).save(buf, "JPEG", quality=int(rng.integers(*m["jpeg_quality"])))
        a = np.asarray(Image.open(buf))
    return a


# ------------------------------------------------------------------ data
class PatchSet(torch.utils.data.Dataset):
    """Each item: one patch, made usable (label 0) or damaged (label 1) at random.
    fixed=True (validation/test): the same choice every time, from a fixed seed."""

    def __init__(self, patches, fixed=False, seed=0):
        self.p, self.fixed, self.seed = patches, fixed, seed
        if fixed:
            rng = np.random.default_rng(seed)
            self.plan = [(rng.random() < 0.5, DAMAGES[rng.integers(len(DAMAGES))], int(rng.integers(1 << 31)))
                         for _ in range(len(patches))]

    def __len__(self):
        return len(self.p)

    def item(self, i):
        if self.fixed:
            bad, kind, s = self.plan[i]
            rng = np.random.default_rng(s)
        else:
            rng = np.random.default_rng()
            bad, kind = rng.random() < 0.5, DAMAGES[rng.integers(len(DAMAGES))]
        x = damage(self.p[i], kind, rng) if bad else mild(self.p[i], rng)
        if not self.fixed and rng.random() < 0.5:
            x = x[:, ::-1]                                              # mirror: text direction does not matter here
        return x, int(bad), kind if bad else "usable"

    def __getitem__(self, i):
        x, y, _ = self.item(i)
        return torch.from_numpy(np.ascontiguousarray(x, np.float32) / 255.0)[None], torch.tensor(y, dtype=torch.float32)


# ------------------------------------------------------------------ model
class QualityCNN(nn.Module):
    """4 convolution blocks (16-32-64-128 filters), global average pooling, one output (logit of 'not usable')."""

    def __init__(self, dropout=0.3):
        super().__init__()
        layers, c = [], 1
        for out in (16, 32, 64, 128):
            layers += [nn.Conv2d(c, out, 3, padding=1, bias=False), nn.BatchNorm2d(out), nn.ReLU(inplace=True),
                       nn.Conv2d(out, out, 3, padding=1, bias=False), nn.BatchNorm2d(out), nn.ReLU(inplace=True),
                       nn.MaxPool2d(2)]
            c = out
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(c, 1))

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)


def train_model(train_set, val_set, epochs=None, batch=None, lr=None, patience=None, log=print):
    """Adam + early stopping on validation loss. Returns (best model, history DataFrame)."""
    import pandas as pd
    epochs, batch = epochs or QC["epochs"], batch or QC["batch_size"]
    lr, patience = lr or QC["learning_rate"], patience or QC["patience"]
    model = QualityCNN()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    lossf = nn.BCEWithLogitsLoss()
    tl = torch.utils.data.DataLoader(train_set, batch_size=batch, shuffle=True, num_workers=0)
    vl = torch.utils.data.DataLoader(val_set, batch_size=256, shuffle=False, num_workers=0)
    best, best_state, wait, hist = float("inf"), None, 0, []
    for ep in range(1, epochs + 1):
        model.train()
        tot, n, correct = 0.0, 0, 0
        for x, y in tl:
            opt.zero_grad()
            out = model(x)
            loss = lossf(out, y)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y); n += len(y); correct += ((out > 0) == (y > 0.5)).sum().item()
        vloss, vacc = evaluate_loss(model, vl, lossf)
        sched.step(vloss)
        hist.append({"epoch": ep, "train_loss": tot / n, "train_acc": correct / n, "val_loss": vloss, "val_acc": vacc,
                     "lr": opt.param_groups[0]["lr"]})
        log(f"epoch {ep:2d} | train loss {tot / n:.4f} acc {correct / n:.3f} | val loss {vloss:.4f} acc {vacc:.3f}")
        if vloss < best - 1e-4:
            best, wait = vloss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                log(f"early stop: validation loss has not improved for {patience} epochs")
                break
    model.load_state_dict(best_state)
    return model, pd.DataFrame(hist)


@torch.no_grad()
def evaluate_loss(model, loader, lossf):
    model.eval()
    tot, n, correct = 0.0, 0, 0
    for x, y in loader:
        out = model(x)
        tot += lossf(out, y).item() * len(y); n += len(y); correct += ((out > 0) == (y > 0.5)).sum().item()
    return tot / n, correct / n


@torch.no_grad()
def predict_patches(model, patches):
    """Probability 'not usable' for each patch (uint8 array N x S x S)."""
    model.eval()
    x = torch.from_numpy(patches.astype(np.float32) / 255.0)[:, None]
    return torch.sigmoid(torch.cat([model(x[i:i + 512]) for i in range(0, len(x), 512)])).numpy()


def score_image(model, path_or_img, threshold):
    """Use in the pipeline/API: returns {p_not_usable, usable, message}."""
    img = load_scaled(path_or_img) if not isinstance(path_or_img, Image.Image) else path_or_img
    p = float(predict_patches(model, text_patches(img)).mean())
    return {"p_not_usable": round(p, 4), "usable": p < threshold,
            "message": "ok" if p < threshold else "Photo too blurry, dark or small to read: please retake it."}


def save_model(model, threshold, path, extra=None):
    torch.save(model.state_dict(), path)
    path.with_suffix(".json").write_text(json.dumps({"threshold": threshold, **(extra or {})}, indent=2))


def load_model(path):
    m = QualityCNN()
    m.load_state_dict(torch.load(path, map_location="cpu"))
    m.eval()
    return m, json.loads(path.with_suffix(".json").read_text())["threshold"]


# ------------------------------------------------------------------ classical baseline
def classical_features(patches):
    """Hand-made quality signals per patch: sharpness (variance of the Laplacian), brightness, contrast."""
    import cv2
    rows = []
    for p in patches:
        lap = cv2.Laplacian(p.astype(np.float64), cv2.CV_64F).var()
        rows.append((math.log1p(lap), p.mean(), p.std()))
    return np.array(rows)


# ------------------------------------------------------------------ image-level evaluation set
def image_level_set(patches, image_ids, seed):
    """For every image: one usable copy (mild changes) and one damaged copy (one damage type for ALL its patches),
    as a real bad photo is bad everywhere. Returns (patch array, table with one row per image copy)."""
    import pandas as pd
    rng = np.random.default_rng(seed)
    xs, rows = [], []
    for img_id in pd.unique(image_ids):
        ps = patches[image_ids == img_id]
        kind = DAMAGES[rng.integers(len(DAMAGES))]
        for bad in (False, True):
            s = int(rng.integers(1 << 31))
            r = np.random.default_rng(s)
            out = np.stack([damage(p, kind, r) if bad else mild(p, r) for p in ps])
            rows.append({"dsld_id": img_id, "copy": "damaged" if bad else "usable", "kind": kind if bad else "usable",
                         "label": int(bad), "start": sum(len(x) for x in xs), "n": len(out)})
            xs.append(out)
    return np.concatenate(xs), pd.DataFrame(rows)


def image_scores(patch_probs, table):
    """Average patch probabilities per image copy."""
    return np.array([patch_probs[r.start:r.start + r.n].mean() for r in table.itertuples()])
