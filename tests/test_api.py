"""Automatic checks of the API (Step 14). Each test calls an endpoint the way a client would and checks the answer.

Why tests: when something changes later (a model, a rule, a library version), running `pytest` shows within
seconds whether any endpoint broke, instead of finding out during the demo.
"""
import os

import pytest
from fastapi.testclient import TestClient

from app.api.main import app
from nutriguard.config import ROOT
from nutriguard.database.db import load_catalogue, session_factory
from nutriguard.database.models import Extraction, ExtractionItem

ML = os.environ.get("NUTRIGUARD_ML") == "1"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:                                  # runs start-up: creates the tables
        with session_factory()() as s:
            load_catalogue(s)
        yield c


@pytest.fixture(scope="module")
def extraction_id(client):
    """A saved report with two items, one waiting for review (as /analyze would save it)."""
    with session_factory()() as s:
        ex = Extraction(filename="test.jpg", form="tablets", status="done", n_items=2, n_review=1, summary="x",
                        summary_source="template", seconds=1.0, timings="{}", similar="[]")
        ex.items = [ExtractionItem(name="Vitamin D3", name_std="vitamin d", amount=5000, unit="IU", operator="=",
                                   rule_flags="dose too high; above safe upper limit", mandatory_review=False, p_wrong=0.4,
                                   review=True, ul_ratio=1.25, status="pending"),
                    ExtractionItem(name="Calcium", name_std="calcium", amount=200, unit="mg", operator="=", rule_flags=None,
                                   mandatory_review=False, p_wrong=0.01, review=False, status="auto")]
        s.add(ex); s.commit()
        return ex.id


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["database_ok"] is True


def test_products_list_and_filter(client):
    r = client.get("/products", params={"form": "gummies", "limit": 5}).json()
    assert r["total"] == 600 and len(r["products"]) == 5
    assert all(p["form"] == "gummies" for p in r["products"])
    assert client.get("/products", params={"q": "melatonin"}).json()["total"] > 0


def test_product_detail_and_404(client):
    pid = client.get("/products", params={"limit": 1}).json()["products"][0]["product_id"]
    r = client.get(f"/products/{pid}").json()
    assert r["product_id"] == pid and len(r["ingredients"]) > 0
    assert client.get("/products/does-not-exist").status_code == 404


@pytest.mark.parametrize("form", ["same", "other", "any", "tablets"])
def test_similar_form_options(client, form):
    pid = client.get("/products", params={"form": "softgels", "limit": 1}).json()["products"][0]["product_id"]
    r = client.get(f"/products/{pid}/similar", params={"form": form})
    assert r.status_code == 200
    sim = r.json()["similar"]
    assert len(sim) <= 5 and pid not in [p["product_id"] for p in sim]
    if form == "same":
        assert all(p["form"] == "softgels" for p in sim)
    if form == "other":
        assert all(p["form"] != "softgels" for p in sim)
    if form == "tablets":
        assert all(p["form"] == "tablets" for p in sim)


def test_similar_bad_form(client):
    pid = client.get("/products", params={"limit": 1}).json()["products"][0]["product_id"]
    assert client.get(f"/products/{pid}/similar", params={"form": "capsules"}).status_code == 422


def test_ingredient_reference(client):
    r = client.get("/ingredients/vitamin c").json()
    assert r["name_std"] == "vitamin c" and r["adult_upper_limit_mg"] == 2000 and r["typical_dose"]
    assert client.get("/ingredients/Vit C").json()["name_std"] == "vitamin c"          # synonyms work
    assert client.get("/ingredients/zzzz-unknown").status_code == 404


def test_review_queue_flow(client, extraction_id):
    q = client.get("/reviews/pending").json()
    ids = [i["item_id"] for i in q["items"] if i["extraction_id"] == extraction_id]
    assert len(ids) == 1                                                  # only the item sent to review
    bad = client.post("/reviews", json={"item_id": ids[0], "decision": "correct"})
    assert bad.status_code == 422                                         # a correction needs a value
    ok = client.post("/reviews", json={"item_id": ids[0], "decision": "correct", "corrected_amount": 50, "reviewer": "test"})
    assert ok.status_code == 200 and ok.json()["final_value"]["amount"] == 50
    again = client.post("/reviews", json={"item_id": ids[0], "decision": "approve"})
    assert again.status_code == 409                                       # cannot be reviewed twice
    ex = client.get(f"/extractions/{extraction_id}").json()
    assert [i["status"] for i in ex["items"]] == ["corrected", "auto"]


def test_summary_template_is_faithful(client, extraction_id):
    r = client.post("/summary", json={"extraction_id": extraction_id, "use_llm": False}).json()
    assert r["summary_source"] == "template"
    assert "5000 IU" in r["summary"] and "not medical advice" in r["summary"]


def test_upload_rejects_non_images(client):
    r = client.post("/quality", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code in (415, 503)                                    # 503 when the photo models are off


@pytest.mark.skipif(not ML, reason="set NUTRIGUARD_TEST_ML=1 to run the whole pipeline on a real photo")
def test_analyze_real_photo(client):
    f = next((ROOT / "data" / "images" / "softgels").glob("*.jpg"))
    with f.open("rb") as fh:
        r = client.post("/analyze", files={"file": (f.name, fh, "image/jpeg")}, data={"form": "softgels"})
    assert r.status_code == 200
    rep = r.json()
    assert rep["status"] in ("done", "no_text", "rejected_quality")
    if rep["status"] == "done":
        assert rep["n_items"] > 0 and "not medical advice" in rep["summary"]
        assert all(p["form"] == "softgels" for p in rep["similar"])
        assert client.get(f"/extractions/{rep['extraction_id']}").status_code == 200
