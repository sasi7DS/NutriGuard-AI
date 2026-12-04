"""NutriGuard REST API (Step 14). Start it from the project folder:

    uvicorn app.api.main:app --port 8000          (add --reload while developing)

then open http://localhost:8000/docs (every endpoint, try them in the browser) or http://localhost:8000/demo.

Settings (environment variables or the .env file):
    DATABASE_URL         PostgreSQL (Neon) connection string; without it a local SQLite file is used
    NUTRIGUARD_ML=0      start without the ML models (catalogue, reviews and summaries still work; /analyze -> 503)
    NUTRIGUARD_PRELOAD=0 load the models on the first photo instead of at start-up
"""
import json
import os
import shutil
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

import pandas as pd
import yaml
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import BaseModel, Field
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session, selectinload

from nutriguard.config import FORMS, PROCESSED, ROOT
from nutriguard.database.db import describe, init_db, ping, session_factory
from nutriguard.database.models import Extraction, ExtractionItem, Ingredient, Product, Review

def ml_on():
    return os.environ.get("NUTRIGUARD_ML", "1") != "0"


SessionLocal = session_factory()
STATE = {"pipeline": None, "load_seconds": None}
LOCK = threading.Lock()                      # the models are not thread-safe: one photo at a time
REF = pd.read_csv(PROCESSED / "ingredient_reference.csv")
UL = yaml.safe_load((ROOT / "config" / "upper_limits.yaml").read_text(encoding="utf-8"))
ALLOWED = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_MB = 15


def pipeline(need_photo_models=True):
    """The shared pipeline object (models load lazily). The recommender (M4) is light and always allowed;
    the photo models (M1, M2, OCR, M3, M5) can be switched off with NUTRIGUARD_ML=0."""
    if need_photo_models and not ml_on():
        raise HTTPException(503, "The photo models are switched off on this server (NUTRIGUARD_ML=0).")
    if STATE["pipeline"] is None:
        from nutriguard.pipeline import LabelPipeline
        STATE["pipeline"] = LabelPipeline()
    return STATE["pipeline"]


@asynccontextmanager
async def lifespan(app):
    init_db()
    if ml_on() and os.environ.get("NUTRIGUARD_PRELOAD", "1") != "0":
        STATE["load_seconds"] = round(pipeline().load_all(), 1)
    yield


app = FastAPI(title="NutriGuard AI", version="1.0",
              description="Reads a supplement label photo into checked, structured data: ingredients, amounts and units, "
                          "values a person should check, a plain-language summary and similar products. "
                          "Not medical advice.", lifespan=lifespan)


def db():
    s = SessionLocal()
    try:
        yield s
    finally:
        s.close()


def save_upload(file: UploadFile):
    """Copy the uploaded photo to a temporary file (the models read from a file path)."""
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED:
        raise HTTPException(415, f"Please upload an image ({', '.join(sorted(ALLOWED))}).")
    d = Path(tempfile.mkdtemp())
    f = d / ("upload" + ext)
    with f.open("wb") as out:
        shutil.copyfileobj(file.file, out)
    if f.stat().st_size > MAX_MB * 1024 * 1024:
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(413, f"Image larger than {MAX_MB} MB.")
    return f


def clean(v):
    return None if v is None or (isinstance(v, float) and pd.isna(v)) else v


# =============================================================================================== health
@app.get("/health", tags=["system"])
def health():
    """Is the service up, is the database reachable, are the models loaded, is the local LLM available?"""
    try:
        db_ok = ping()
    except Exception as e:                                        # noqa: BLE001
        db_ok = f"error: {type(e).__name__}"
    llm = False
    if ml_on():
        from nutriguard.genai.summary import ollama_ready
        llm = ollama_ready()
    p = STATE["pipeline"]
    return {"status": "ok", "database": describe(), "database_ok": db_ok, "ml_enabled": ml_on(),
            "models_loaded": sorted(p._m) if p else [], "model_load_seconds": STATE["load_seconds"], "local_llm_available": llm}


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/demo")


@app.get("/demo", response_class=HTMLResponse, include_in_schema=False)
def demo():
    return (ROOT / "app" / "dashboard" / "demo.html").read_text(encoding="utf-8")


# =============================================================================================== single steps
@app.post("/quality", tags=["pipeline steps"])
def quality(file: UploadFile = File(...)):
    """M1: is the photo usable (sharp, bright and large enough to read)?"""
    f = save_upload(file)
    try:
        with LOCK:
            return pipeline().quality(f)
    finally:
        shutil.rmtree(f.parent, ignore_errors=True)


@app.post("/detect-panel", tags=["pipeline steps"])
def detect_panel(file: UploadFile = File(...)):
    """M2: where is the Supplement Facts panel? Boxes in pixels (x0, y0, x1, y1) with confidence."""
    f = save_upload(file)
    try:
        with LOCK:
            boxes = pipeline().panels(f)
        return {"panels": [{"x0": round(b[0]), "y0": round(b[1]), "x1": round(b[2]), "y1": round(b[3]), "conf": round(b[4], 3)} for b in boxes]}
    finally:
        shutil.rmtree(f.parent, ignore_errors=True)


# =============================================================================================== the whole pipeline
@app.post("/analyze", tags=["labels"])
def analyze(file: UploadFile = File(..., description="Photo of the label"),
            form: Literal["tablets", "powders", "liquids", "softgels", "gummies"] = Form(...),
            use_llm: bool = Form(False, description="Summary by the local LLM (Ollama) with guardrails; template otherwise"),
            similar_form: str = Form("same", description="same | other | any | a form name"),
            s: Session = Depends(db)):
    """The whole pipeline on one photo. The report is saved; items sent to review join the review queue."""
    f = save_upload(file)
    try:
        with LOCK:
            rep = pipeline().analyze(f, form, use_llm=use_llm, similar_form=similar_form)
    except ValueError as e:
        raise HTTPException(422, str(e))
    finally:
        shutil.rmtree(f.parent, ignore_errors=True)
    ex = Extraction(filename=file.filename, form=form, status=rep["status"], p_not_usable=rep["quality"]["p_not_usable"],
                    n_panels=len(rep.get("panels", [])), n_items=rep["n_items"], n_review=rep["n_review"], summary=rep["summary"],
                    summary_source=rep["summary_source"], seconds=round(rep["seconds"], 2),
                    timings=json.dumps({k: round(v, 2) for k, v in rep["timings"].items()}), similar=json.dumps(rep["similar"]))
    for it in rep["items"]:
        ex.items.append(ExtractionItem(name=str(it["name"])[:300], name_std=it["name_std"], amount=clean(it["amount"]), unit=it["unit"],
                                       operator=it["operator"], line=it["line"], rule_flags=it["rule_flags"] or None,
                                       mandatory_review=it["mandatory_review"], p_wrong=it["p_wrong"], review=it["review"],
                                       ul_ratio=clean(it["ul_ratio"]), status="pending" if it["review"] else "auto"))
    s.add(ex)
    s.commit()
    return extraction_json(ex)


def extraction_json(ex):
    return {"extraction_id": ex.id, "created_at": ex.created_at, "filename": ex.filename, "form": ex.form, "status": ex.status,
            "p_not_usable": ex.p_not_usable, "n_panels": ex.n_panels, "n_items": ex.n_items, "n_review": ex.n_review,
            "summary": ex.summary, "summary_source": ex.summary_source, "seconds": ex.seconds,
            "timings": json.loads(ex.timings or "{}"), "similar": json.loads(ex.similar or "[]"),
            "items": [{"item_id": i.id, "name": i.name, "name_std": i.name_std, "amount": i.amount, "unit": i.unit,
                       "operator": i.operator, "rule_flags": i.rule_flags, "mandatory_review": i.mandatory_review,
                       "p_wrong": i.p_wrong, "review": i.review, "ul_ratio": i.ul_ratio, "status": i.status} for i in ex.items]}


@app.get("/extractions", tags=["labels"])
def list_extractions(limit: int = Query(20, le=200), s: Session = Depends(db)):
    """The most recent analysed photos."""
    rows = s.scalars(select(Extraction).order_by(Extraction.id.desc()).limit(limit)).all()
    return [{"extraction_id": e.id, "created_at": e.created_at, "filename": e.filename, "form": e.form, "status": e.status,
             "n_items": e.n_items, "n_review": e.n_review, "seconds": e.seconds} for e in rows]


@app.get("/extractions/{extraction_id}", tags=["labels"])
def get_extraction(extraction_id: int, s: Session = Depends(db)):
    """One saved report, with each item's review status."""
    ex = s.get(Extraction, extraction_id, options=[selectinload(Extraction.items)])
    if ex is None:
        raise HTTPException(404, "No such extraction.")
    return extraction_json(ex)


class SummaryRequest(BaseModel):
    extraction_id: int
    use_llm: bool = False


@app.post("/summary", tags=["labels"])
def summary(req: SummaryRequest, s: Session = Depends(db)):
    """Write the plain-language summary again for a saved report (template, or the local LLM with guardrails)."""
    from nutriguard.genai.summary import Guardrails, build_report, summarize, template_summary
    ex = s.get(Extraction, req.extraction_id, options=[selectinload(Extraction.items)])
    if ex is None:
        raise HTTPException(404, "No such extraction.")
    if not ex.items:
        return {"extraction_id": ex.id, "summary": ex.summary, "summary_source": ex.summary_source}
    rows = pd.DataFrame([{"dsld_id": str(ex.id), "form": ex.form, "name": i.name, "amount": i.amount, "unit_std": i.unit,
                          "name_std": i.name_std, "rule_flags": i.rule_flags, "review": i.review, "p_wrong": i.p_wrong,
                          "ul_ratio": i.ul_ratio} for i in ex.items])
    rep = build_report(rows)
    if req.use_llm:
        p = STATE["pipeline"]
        guard = p._get("guard") if p else Guardrails(REF)
        out = summarize(rep, guard, use_llm=True)
        text, source = out["text"], out["source"]
    else:
        text, source = template_summary(rep), "template"
    ex.summary, ex.summary_source = text, source
    s.commit()
    return {"extraction_id": ex.id, "summary": text, "summary_source": source}


# =============================================================================================== catalogue
@app.get("/products", tags=["catalogue"])
def products(form: Optional[str] = None, q: Optional[str] = Query(None, description="text in the name or brand"),
             limit: int = Query(50, le=500), offset: int = 0, s: Session = Depends(db)):
    """Browse the 3,000 catalogue products."""
    st = select(Product)
    if form:
        st = st.where(Product.form == form)
    if q:
        like = f"%{q.lower()}%"
        st = st.where(or_(func.lower(Product.name).like(like), func.lower(Product.brand).like(like)))
    total = s.scalar(select(func.count()).select_from(st.subquery()))
    rows = s.scalars(st.order_by(Product.name).offset(offset).limit(limit)).all()
    return {"total": total, "products": [{"product_id": p.id, "name": p.name, "brand": p.brand, "form": p.form,
                                          "product_type": p.product_type} for p in rows]}


@app.get("/products/{product_id}", tags=["catalogue"])
def product(product_id: str, s: Session = Depends(db)):
    """One product with its ingredient rows (from the NIH record)."""
    p = s.get(Product, product_id, options=[selectinload(Product.ingredients)])
    if p is None:
        raise HTTPException(404, "No such product.")
    return {"product_id": p.id, "name": p.name, "brand": p.brand, "form": p.form, "product_type": p.product_type,
            "market_status": p.market_status,
            "ingredients": [{"name": i.name, "name_std": i.name_std, "amount": i.amount, "unit": i.unit, "operator": i.operator}
                            for i in p.ingredients]}


@app.get("/products/{product_id}/similar", tags=["catalogue"])
def similar(product_id: str, form: str = Query("same", description="same | other | any | tablets | powders | liquids | softgels | gummies"),
            k: int = Query(5, ge=1, le=20)):
    """M4: products with a similar composition, from other brands. form=other: the same composition in another form
    (e.g. when the gummy is out of stock)."""
    if form not in {"same", "other", "any", *FORMS}:
        raise HTTPException(422, "form must be same, other, any or one of " + ", ".join(FORMS))
    try:
        with LOCK:
            return {"product_id": product_id, "form_filter": form, "similar": pipeline(need_photo_models=False).similar(product_id=product_id, k=k, form_filter=form)}
    except KeyError:
        raise HTTPException(404, "No such product in the recommendation catalogue.")


@app.get("/ingredients/{name}", tags=["catalogue"])
def ingredient(name: str, s: Session = Depends(db)):
    """Typical dose (p5 / median / p95 from training-brand labels), the adult safe upper limit, and how many
    catalogue products contain it."""
    key = name.lower().strip()
    ref = REF[REF["name_std"] == key]
    if not len(ref):
        from nutriguard.validation.rules import NameStandardiser
        std, how, score = NameStandardiser(pd.read_csv(PROCESSED / "ingredient_synonyms.csv"), REF)(name)
        if std is None:
            raise HTTPException(404, "Ingredient not in the dose reference.")
        key, ref = std, REF[REF["name_std"] == std]
    n = s.scalar(select(func.count(func.distinct(Ingredient.product_id))).where(Ingredient.name_std == key))
    lim = UL["limits"].get(key)
    return {"name_std": key, "catalogue_products": n,
            "typical_dose": [{"unit": r.std_unit, "p5": r.p5, "median": r.p50, "p95": r.p95, "labels": int(r.n)} for r in ref.itertuples()],
            "adult_upper_limit_mg": lim["amount_mg"] if lim else None,
            "note": "Reference values describe labels, not advice on what to take."}


# =============================================================================================== review queue
@app.get("/reviews/pending", tags=["review queue"])
def pending(limit: int = Query(50, le=500), s: Session = Depends(db)):
    """Items waiting for a person, most likely wrong first."""
    rows = s.execute(select(ExtractionItem, Extraction).join(Extraction).where(ExtractionItem.status == "pending")
                     .order_by(ExtractionItem.mandatory_review.desc(), ExtractionItem.p_wrong.desc()).limit(limit)).all()
    total = s.scalar(select(func.count()).select_from(ExtractionItem).where(ExtractionItem.status == "pending"))
    return {"total_pending": total, "items": [
        {"item_id": i.id, "extraction_id": e.id, "filename": e.filename, "form": e.form, "name": i.name, "amount": i.amount,
         "unit": i.unit, "line": i.line, "rule_flags": i.rule_flags, "mandatory_review": i.mandatory_review, "p_wrong": i.p_wrong}
        for i, e in rows]}


class ReviewIn(BaseModel):
    item_id: int
    decision: Literal["approve", "correct"]
    corrected_name: Optional[str] = None
    corrected_amount: Optional[float] = Field(None, ge=0)
    corrected_unit: Optional[str] = None
    reviewer: Optional[str] = None


@app.post("/reviews", tags=["review queue"])
def review(r: ReviewIn, s: Session = Depends(db)):
    """A person approves an item as read, or corrects it. The original reading is kept; the correction is stored
    with the review (an audit trail: who changed what, when)."""
    it = s.get(ExtractionItem, r.item_id)
    if it is None:
        raise HTTPException(404, "No such item.")
    if it.status not in ("pending", "auto"):
        raise HTTPException(409, f"Item already reviewed ({it.status}).")
    if r.decision == "correct" and r.corrected_name is None and r.corrected_amount is None and r.corrected_unit is None:
        raise HTTPException(422, "A correction needs at least one corrected value.")
    rv = Review(item_id=it.id, decision=r.decision, corrected_name=r.corrected_name, corrected_amount=r.corrected_amount,
                corrected_unit=r.corrected_unit, reviewer=r.reviewer)
    it.status = "approved" if r.decision == "approve" else "corrected"
    s.add(rv)
    s.commit()
    final = {"name": r.corrected_name or it.name,
             "amount": r.corrected_amount if r.corrected_amount is not None else it.amount,
             "unit": r.corrected_unit or it.unit}
    return {"review_id": rv.id, "item_id": it.id, "status": it.status, "final_value": final}
