"""Project paths and settings. Works from any folder (notebooks/, app/, tests/)."""
import os
import random
from pathlib import Path

import numpy as np
import yaml


def find_root(start=None):
    """Walk up from the current folder until pyproject.toml is found."""
    p = Path(start or os.getcwd()).resolve()
    for folder in [p, *p.parents]:
        if (folder / "pyproject.toml").exists() and (folder / "config").exists():
            return folder
    raise FileNotFoundError("Project root not found: open VS Code in the NutriGuard_AI folder.")


ROOT = Path(os.environ.get("NUTRIGUARD_ROOT") or find_root())
CFG = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))
RULES = yaml.safe_load((ROOT / "config" / "ingredient_rules.yaml").read_text(encoding="utf-8"))

DATA = ROOT / "data"
RAW = DATA / "raw"
IMAGES = DATA / "images"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
DOCS = ROOT / "docs"

FORMS = CFG["data"]["forms"]
SEED = CFG["project"]["seed"]


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def load_env():
    """Read KEY=VALUE lines from .env into environment variables."""
    f = ROOT / ".env"
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


load_env()
