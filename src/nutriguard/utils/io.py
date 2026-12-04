"""Save every result table and figure separately, and keep one index of all of them.

    save_table(df, "01_data_audit", "T01", "Labels per form")
      -> reports/01_data_audit/T01_labels_per_form.csv  + a row in reports/00_results_index.csv
"""
import json
import re
from datetime import datetime

import pandas as pd

from nutriguard.config import REPORTS, ROOT

INDEX = REPORTS / "00_results_index.csv"
_COLS = ["stage", "id", "title", "file", "rows", "saved_at"]


def _slug(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:50]


def _register(stage, rid, title, path, rows):
    idx = pd.read_csv(INDEX) if INDEX.exists() else pd.DataFrame(columns=_COLS)
    idx = idx[~((idx["stage"] == stage) & (idx["id"] == rid))]      # replace, never duplicate
    row = {"stage": stage, "id": rid, "title": title, "file": path.relative_to(ROOT).as_posix(),
           "rows": rows, "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M")}
    idx = pd.concat([idx, pd.DataFrame([row])], ignore_index=True).sort_values(["stage", "id"])
    idx.to_csv(INDEX, index=False)


def stage_dir(stage):
    d = REPORTS / stage
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_table(df, stage, tid, title, index=False):
    """tid like 'T01'. Saves CSV and registers it in the results index."""
    path = stage_dir(stage) / f"{tid}_{_slug(title)}.csv"
    df.to_csv(path, index=index)
    _register(stage, tid, title, path, len(df))
    print(f"saved {path.relative_to(ROOT)}  ({len(df)} rows)")
    return path


def save_figure(fig, stage, fid, title):
    """fid like 'F01'. Saves PNG and registers it."""
    path = stage_dir(stage) / f"{fid}_{_slug(title)}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    _register(stage, fid, title, path, None)
    print(f"saved {path.relative_to(ROOT)}")
    return path


def save_metrics(metrics, stage):
    """Key numbers of a stage, read by the final evaluation notebook."""
    path = stage_dir(stage) / "metrics.json"
    path.write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    _register(stage, "M00", "metrics", path, None)
    print(f"saved {path.relative_to(ROOT)}")
    return path
