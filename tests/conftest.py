"""Test settings: a throw-away SQLite database (never the real Neon data) and the photo models off by default.

    pytest -q                               fast tests (about 10-20 s: catalogue, reviews, summaries, similar products)
    NUTRIGUARD_TEST_ML=1 pytest -q          also runs the whole pipeline on a real label photo (about 30-60 s)
    (Windows PowerShell:  $env:NUTRIGUARD_TEST_ML=1; pytest -q)
"""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
_db = Path(tempfile.mkdtemp()) / "test.db"
os.environ["DATABASE_URL"] = f"sqlite:///{_db.as_posix()}"     # set BEFORE the app is imported
os.environ["NUTRIGUARD_PRELOAD"] = "0"
os.environ["NUTRIGUARD_ML"] = os.environ.get("NUTRIGUARD_TEST_ML", "0")
