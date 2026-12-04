"""The whole NutriGuard pipeline for ONE label photo (Step 14): the same code and settings as notebooks 06-13.

    photo ──► M1 quality CNN ── not usable? stop: "please retake the photo"
          ──► M2 YOLOv8n: Supplement Facts panel(s) ──► crops
          ──► EasyOCR on each crop (turned if sideways) + OCR cleanup ──► text lines
          ──► M3 BiLSTM tagger ──► items (name, amount, unit, confidences); duplicate panels merged
          ──► rules: standard name, units, dose range, mg/mcg mix-up, safe upper limit (mandatory flags)
          ──► M5 LightGBM + calibration: P(wrong); review = mandatory flag OR P(wrong) >= 0.05 (cost-optimal)
          ──► Gen AI summary (template; or the local LLM + guardrails when asked and Ollama is running)
          ──► M4: 5 similar catalogue products (form option: same | other | any | a form name)

Models are loaded once, on first use (loading takes several seconds; analysing a label then reuses them).
The product FORM is given by the user (the photo alone does not say if it is a tablet or a softgel); it is a
model input of M5 and the default filter of M4.
"""
import json
import shutil
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from nutriguard.config import CFG, FORMS, MODELS, PROCESSED

M5_META = json.loads((MODELS / "m5_review_gate.json").read_text())


class LabelPipeline:
    def __init__(self, threshold="cost_optimal"):
        self.threshold_name = threshold
        self._m = {}

    # ------------------------------------------------------------------------------------------- loading
    def _get(self, name):
        if name not in self._m:
            self._m[name] = getattr(self, "_load_" + name)()
        return self._m[name]

    def _load_m1(self):
        from nutriguard.models.quality_cnn import load_model
        return load_model(MODELS / "m1_quality_cnn.pt")          # (model, threshold 0.34)

    def _load_m2(self):
        from nutriguard.models.panel_detector import load
        return load()

    def _load_m3(self):
        import torch
        from nutriguard.models.tagger import BiLSTMTagger, Vocab
        vocab = Vocab.from_json(json.loads((MODELS / "m3_vocab.json").read_text()))
        model = BiLSTMTagger(len(vocab.words), len(vocab.chars))
        model.load_state_dict(torch.load(MODELS / "m3_tagger.pt", map_location="cpu"))
        model.eval()
        return model, vocab

    def _load_rules(self):
        return (pd.read_csv(PROCESSED / "ingredient_synonyms.csv"), pd.read_csv(PROCESSED / "ingredient_reference.csv"))

    def _load_m5(self):
        import joblib
        import lightgbm as lgb
        return lgb.Booster(model_file=str(MODELS / "m5_review_gate.txt")), joblib.load(MODELS / "m5_calibrator.joblib")

    def _load_m4(self):
        import torch
        from nutriguard.recommendation.recommender import CompositionVectorizer, build_autoencoder
        cfg = json.loads((MODELS / "m4_recommender.json").read_text())
        vec = CompositionVectorizer.from_dict(cfg["vectorizer"])
        ck = torch.load(MODELS / "m4_autoencoder.pt", map_location="cpu")
        ae = build_autoencoder(ck["n_in"], ck["hidden"], ck["latent"])
        ae.load_state_dict(ck["state_dict"]); ae.eval()
        cat = pd.read_csv(PROCESSED / "recommendation" / "catalogue.csv", dtype={"dsld_id": str})
        v = np.load(PROCESSED / "recommendation" / "catalogue_vectors.npz")
        cat["brand"] = cat["brand"].fillna("")
        return {"cfg": cfg, "vec": vec, "ae": ae, "cat": cat, "X": v["X"], "Z": v["Z"]}

    def _load_guard(self):
        from nutriguard.genai.summary import Guardrails
        return Guardrails(self._get("rules")[1])

    def load_all(self):
        """Load every model now (the API calls this at start-up, so the first request is not slow)."""
        t = time.time()
        for n in ["m1", "m2", "m3", "rules", "m5", "m4", "guard"]:
            self._get(n)
        from nutriguard.ocr.reader import get_reader
        get_reader()
        return time.time() - t

    # ------------------------------------------------------------------------------------------- stages
    def quality(self, image_path):
        from nutriguard.models.quality_cnn import load_scaled, score_image
        model, thr = self._get("m1")
        return score_image(model, load_scaled(image_path), thr)

    def panels(self, image_path):
        from nutriguard.models.panel_detector import predict
        return predict(self._get("m2"), image_path, CFG["m2_panel"]["conf"])

    def read_items(self, image_path, boxes, form, label_id):
        """Crops -> OCR -> lines -> M3 items (duplicates merged). Returns (items DataFrame, n_lines, ocr info)."""
        from nutriguard.data.tagging import lines_from_crops, tokenize
        from nutriguard.models.panel_detector import crop
        from nutriguard.models.tagger import decode_items, predict
        from nutriguard.ocr.crops import read_crop
        from nutriguard.validation.rules import merge_duplicates
        crops, record = crop(image_path, boxes, label_id), {"crops": []}
        try:
            for c in crops:
                b, deg = read_crop(c["crop_path"])
                record["crops"].append({"crop": c["crop"], "rotated": deg, "boxes": b})
        finally:
            for c in crops:
                Path(c["crop_path"]).unlink(missing_ok=True)
        recs = [{**ln, "tokens": tokenize(ln["text"]), "dsld_id": label_id, "form": form} for ln in lines_from_crops(record)]
        model, vocab = self._get("m3")
        items = []
        if recs:
            tags, probs = predict(model, recs, vocab)
            items = [{"dsld_id": label_id, "form": form, **it} for r, t, p in zip(recs, tags, probs) for it in decode_items(r, t, p)]
        df = pd.DataFrame(items)
        if len(df):
            df = merge_duplicates(df)
        return df, len(recs), [{"crop": c["crop"], "rotated": c["rotated"]} for c in record["crops"]]

    def check(self, items):
        """Rules + M5 review decision for each item."""
        from nutriguard.validation.review_gate import decide, features
        from nutriguard.validation.rules import check_items
        syn, ref = self._get("rules")
        c = check_items(items, syn, ref)
        booster, cal = self._get("m5")
        X = features(c)[M5_META["features"]]
        c["p_wrong"] = cal.predict(booster.predict(X))
        thr = M5_META["threshold_cost_optimal" if self.threshold_name == "cost_optimal" else "threshold_review_cap_25"]
        c["review"] = decide(c["p_wrong"], c["mandatory_review"], thr)
        return c

    def summary(self, checked, use_llm=False):
        from nutriguard.genai.summary import build_report, summarize, template_summary
        rep = build_report(checked)
        if not use_llm:
            return {"text": template_summary(rep), "source": "template"}
        out = summarize(rep, self._get("guard"), use_llm=True)
        return {"text": out["text"], "source": out["source"], "reason": out.get("reason")}

    def similar(self, items=None, form=None, product_id=None, k=5, form_filter="same", exclude_brand=""):
        """5 similar catalogue products, for extracted items (a photo) or for a catalogue product."""
        from nutriguard.recommendation.recommender import embed, scores, top_k
        m = self._get("m4")
        cat, X, Z, kind, alpha = m["cat"], m["X"], m["Z"], m["cfg"]["kind"], m["cfg"]["alpha"]
        if product_id is not None:
            idx = cat.index[cat["dsld_id"] == str(product_id)]
            if not len(idx):
                raise KeyError(product_id)
            i = idx[0]
            q, QZ = X[[i]], Z[[i]]
            qm = cat.loc[[i], ["dsld_id", "form", "brand"]].reset_index(drop=True)
        else:
            q = (m["vec"].transform(items.assign(dsld_id="query"), ["query"])[0] if items is not None and len(items)
                 else np.zeros((1, X.shape[1]), np.float32))
            QZ = embed(m["ae"], q, kind) if kind else q
            qm = pd.DataFrame({"dsld_id": ["query"], "form": [form], "brand": [exclude_brand or "<no brand given>"]})
        S = scores(q, X, QZ, Z, alpha) if kind else scores(q, X)
        idx = top_k(S, qm, cat, k=k, form=form_filter)[0]
        return [{"product_id": cat.at[j, "dsld_id"], "name": cat.at[j, "product_name"], "brand": cat.at[j, "brand"],
                 "form": cat.at[j, "form"], "score": round(float(S[0, j]), 4)} for j in idx]

    # ------------------------------------------------------------------------------------------- everything
    def analyze(self, image_path, form, use_llm=False, similar_form="same", skip_quality=False):
        """Run the whole pipeline on one photo. Returns a JSON-ready report."""
        if form not in FORMS:
            raise ValueError(f"form must be one of {FORMS}")
        T, t0 = {}, time.time()
        label_id = "api_" + uuid.uuid4().hex[:10]
        tmp = Path(tempfile.mkdtemp())
        try:
            img = tmp / ("label" + Path(str(image_path)).suffix.lower())
            shutil.copy(image_path, img)
            rep = {"label_id": label_id, "form": form}
            t = time.time(); q = self.quality(img); T["quality"] = time.time() - t
            rep["quality"] = q
            if not q["usable"] and not skip_quality:
                rep.update(status="rejected_quality", items=[], n_items=0, n_review=0, summary=q["message"],
                           summary_source="quality check", similar=[], timings=T, seconds=time.time() - t0)
                return rep
            t = time.time(); boxes = self.panels(img); T["panel"] = time.time() - t
            rep["panels"] = [{"x0": round(b[0]), "y0": round(b[1]), "x1": round(b[2]), "y1": round(b[3]), "conf": round(b[4], 3)} for b in boxes]
            t = time.time(); items, n_lines, ocr = self.read_items(img, boxes, form, label_id); T["ocr_and_tagger"] = time.time() - t
            rep.update(n_lines=n_lines, crops=ocr)
            if not len(items):
                rep.update(status="no_text", items=[], n_items=0, n_review=0, similar=[], timings=T,
                           summary="No ingredient amounts could be read from this photo. Please retake it closer to the Supplement Facts panel.",
                           summary_source="template", seconds=time.time() - t0)
                return rep
            t = time.time(); c = self.check(items); T["rules_and_review"] = time.time() - t
            t = time.time(); s = self.summary(c, use_llm); T["summary"] = time.time() - t
            t = time.time(); sim = self.similar(c, form, form_filter=similar_form); T["similar"] = time.time() - t
            cols = ["name", "name_std", "operator", "amount", "unit_std", "line", "rule_flags", "mandatory_review", "p_wrong", "review", "ul_ratio"]
            out = c[cols].rename(columns={"unit_std": "unit"}).astype(object).where(c[cols].rename(columns={"unit_std": "unit"}).notna(), None)
            rep.update(status="done", items=out.to_dict("records"), n_items=len(c), n_review=int(c["review"].sum()),
                       summary=s["text"], summary_source=s["source"], similar=sim, timings=T, seconds=time.time() - t0)
            for it in rep["items"]:
                it["p_wrong"] = round(float(it["p_wrong"]), 4)
                it["review"], it["mandatory_review"] = bool(it["review"]), bool(it["mandatory_review"])
            return rep
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
