# NutriGuard AI — Project Charter

**Label Intelligence for Nutraceuticals and Functional Foods**
Capstone Project 2 · Sasirekha Kumar · Due 6 November 2026

This charter is written before any modelling. The final results are judged against it.

---

## 1. Problem statement

Supplement and functional-food labels are written for people, not computers.

- **Labels are inconsistent.** Every manufacturer uses its own layout, wording and units, so no fixed rule reads them all.
- **Units are easy to misread.** Micrograms (mcg) and milligrams (mg) look alike but differ by a factor of 1,000; labels mix them with IU, CFU, grams and % Daily Value.
- **Manual entry does not scale.** Online retailers type thousands of labels into product listings by hand, and brands check new labels by eye before printing. Errors reach product pages, cause complaints and returns, and can mislead consumers about doses.

**Formal statement.** Build a system that takes a photo of a supplement label, finds the Supplement Facts panel, extracts every ingredient with its amount and unit, converts them to a standard form, flags uncertain or implausible values for human review, recommends products with similar composition, explains the result in plain language, and serves all of this through a REST API backed by a database.

**Core question.** Can deep learning and machine learning read a label photo into checked, structured data, and know when they are unsure?

## 2. Objectives

| # | Objective | Measured by |
|---|---|---|
| O1 | Reject unusable photos before processing | M1 recall of "not usable" |
| O2 | Locate the Supplement Facts panel | M2 mean IoU |
| O3 | Read the panel text | OCR amount recall, CER |
| O4 | Extract ingredient, amount and unit | M3 F1 per tag, item exact match |
| O5 | Standardise units and check doses | Planted mg/mcg errors caught |
| O6 | Send likely-wrong values to a person, and only those | M5 recall of wrong values at a limited review rate |
| O7 | Recommend products with similar composition, filterable by form | M4 Precision@5 |
| O8 | Explain each report in plain language without advice | Gen AI faithfulness, no-advice rate |
| O9 | Serve, store and deploy the system | API endpoints working live, seconds per label |
| O10 | Measure the value created | Minutes and rupees saved per label, errors caught |

## 3. Stakeholders

| Stakeholder | Loss they face today | How NutriGuard helps |
|---|---|---|
| Online retailers and marketplaces | Staff time typing labels (about ₹10 per label; about ₹20,000 a month at 2,000 labels); wrong listings causing complaints and returns | Reads a label in seconds, flags only doubtful values; "similar products" for out-of-stock items |
| Manufacturers and brands | Reprinting a batch after a label error (₹20,000 to ₹3 lakh); penalties or recall | A check before printing catches unit errors |
| Compliance consultants | Hours of first-pass label reading | A structured first draft to verify |
| Consumers (indirect) | Risk of a wrong dose from a wrong listing | Fewer unit errors reach product pages |

Estimates are illustrative (data entry ≈ ₹2.50 per minute, ≈ 4 minutes per label) and are replaced by the measured timing test.

## 4. Market size

| Market | Size | Forecast | Growth | Source |
|---|---|---|---|---|
| Global dietary supplements | ≈ $209.5 billion (2025) | ≈ $393.6 billion (2033) | 8.1% a year | Grand View Research |
| India nutraceuticals | ≈ $37–38 billion (2026, projected) | ≈ $55–57 billion (2030) | 10–11% a year | CareEdge Ratings |
| Recommendation engine software | ≈ $9.15 billion (2025) | ≈ $38.18 billion (2030) | ≈ 33% a year | Mordor Intelligence |

The first two rows are product sales, not software revenue. NutriGuard serves this industry as a tool for retailers and brands; its similar-product feature belongs to the recommendation software market.

## 5. Scope

**In scope**
- US supplement labels from the NIH Dietary Supplement Label Database (DSLD), English text.
- Five forms: tablets, powders, liquids, softgels, gummies; 600 labels each (3,000).
- Five trained models (M1–M5), OCR, rules, Gen AI summary, PostgreSQL database, FastAPI REST API, demo page, Docker deployment.
- Human review workflow (queue, approve, correct).

**Out of scope**
- Medicines and prescription products; any medical, dosing or health advice.
- Judging whether a health claim is true.
- Saying which product a person should take.
- Large-scale real phone photos (a small check of 30 is included); Indian (FSSAI) labels; non-English labels. These are future work.

## 6. Assumptions

| # | Assumption | Check |
|---|---|---|
| A1 | The DSLD record of each label (ingredients, amounts, units) is correct | 50-record truth audit measures its error rate |
| A2 | Page 1 of each label PDF shows the Supplement Facts panel | Checked during data collection |
| A3 | 600 labels per form is a fair sample | Forms balanced by design |
| A4 | Blurring, darkening, over-exposing, rotating and shrinking clean scans imitate unusable photos | Tested on 30 real phone photos |
| A5 | A dose is unusual if it is below half the 5th percentile or above twice the 95th percentile of that ingredient (training split) | Planted-error test |
| A6 | Splitting by brand, with related labels kept together, prevents template leakage | Checked in the split |
| A7 | A value is wrong if it differs from the DSLD record (name, amount within 1%, or unit) | Used to label the review-gate data automatically |
| A8 | Products with similar ingredient amounts are similar products | Precision@5 |
| A9 | The Gen AI summary uses only the report and the reference ranges it is given | Faithfulness check |

## 7. Constraints and risks

| Risk | Effect | Mitigation |
|---|---|---|
| Time (due 6 November) | Features unfinished | Dated plan; cut order fixed in advance |
| Colab GPU limits | Training delayed | Small models (YOLOv8n); OCR overnight on laptop if needed |
| Annotation effort (300 boxes) | Detector delayed | A full day reserved |
| OCR quality on small text | Errors in every later stage | Panel crop; error budget; review gate |
| Noisy DSLD records | Accuracy ceiling | Truth audit; ceiling reported |
| Duplicate products (same product, different image) | Leakage between splits | Related labels grouped from `labelRelationships` |

## 8. Solution overview

```
Label photo
 └─► M1 Quality CNN ──── not usable → "retake photo"
      └─► M2 YOLO ─────── crop the Supplement Facts panel
           └─► EasyOCR ─── panel text, line by line
                └─► M3 BiLSTM ─── ingredient / amount / unit
                     └─► Rules ───── standard units, dose range, mg/mcg check (mandatory flags)
                          └─► M5 ML review gate ── risky value → review queue (person)
                               ├─► M4 Autoencoder ── 5 similar products (form filter)
                               └─► Gen AI ────────── plain-language summary
                                    └─► JSON report, saved in PostgreSQL
```

## 9. Models and baselines

| # | Model | Type | Baseline it must beat |
|---|---|---|---|
| M1 | Image quality checker | CNN from scratch | Accept every photo |
| M2 | Panel detector | YOLOv8n, fine-tuned | Whole image |
| — | Text reader | EasyOCR (ready-made) | OCR on the whole label |
| M3 | Ingredient tagger | Bidirectional LSTM | Regex; logistic regression |
| M5 | Review gate | LightGBM (machine learning) | Confidence threshold; logistic regression |
| M4 | Recommender | Denoising autoencoder | Cosine similarity |
| — | Summary writer | Language model with grounding | Template summary |

## 10. Metrics and acceptance criteria

Each criterion sits between a measured baseline and the ceiling set by label noise; its level comes from the cost of a mistake at that stage. All are measured once, on the frozen brand-held-out test split, and reported with their margin of error.

| Stage | Main metric | Guardrail | Acceptance criterion |
|---|---|---|---|
| M1 Quality | Recall of "not usable" | Precision ≥ 0.80 | ≥ 0.95 |
| M2 Panel | Mean IoU | Better than whole image | ≥ 0.80 |
| OCR | Amount recall on crops | — | ≥ 0.85 |
| M3 Tagger | Macro F1 (ING, AMT, UNIT) | Item exact match reported | Baseline + 0.05 |
| M5 Review gate | Recall of wrong values | Review rate ≤ 25% | ≥ 0.90 |
| Rules | Planted mg/mcg errors caught | False alarms reported | ≥ 95% |
| M4 Recommender | Precision@5 | Also with reading errors | Above cosine baseline |
| Gen AI | Faithfulness | No-advice rate 100% | ≥ 0.95 |
| API | Seconds per label (CPU) | — | ≤ 10 |

**Value metrics:** minutes saved per label (timing test on 30 labels), rupees saved per month, share of the system's own errors it flags, share of values sent to a person.

**Cost assumption:** a wrong value passed as correct costs about 20 times a needless review. Thresholds are chosen by expected cost, not accuracy.

## 11. Workflow

| # | Notebook | Purpose |
|---|---|---|
| 00 | 00_setup_check | Environment and folders ready |
| 01 | 01_data_audit | Inspect label JSON, completeness, duplicate groups |
| 02 | 02_data_collection | Sample 600 per form, download images, truth audit |
| 03 | 03_eda_and_data_cleaning | EDA, cleaning, frozen split, dose reference |
| 04 | 04_end_to_end_baseline | OCR + regex: the bar every model must beat |
| 05 | 05_panel_annotation | 300 panel boxes → YOLO dataset |
| 06 | 06_image_quality_cnn | M1 |
| 07 | 07_panel_detection | M2, panel crops |
| 08 | 08_ocr_and_tagging_data | OCR, crop ablation, tagger dataset |
| 09 | 09_ingredient_extraction | M3 vs baselines |
| 10 | 10_rule_based_validation | Rules, planted errors, pipeline outputs |
| 11 | 11_ml_review_gate | M5 |
| 12 | 12_recommendation_engine | M4 |
| 13 | 13_genai_explanation | Grounded summary and checks |
| 14 | 14_database_and_api | PostgreSQL load, endpoint tests |
| 15 | 15_final_evaluation | All results, value metrics, error analysis |

Every notebook saves its datasets for reuse, and every result table (T) and figure (F) separately under `reports/<notebook>/`, listed in `reports/00_results_index.csv`.

## 12. System design

**API (FastAPI):** `/health`, `/quality`, `/detect-panel`, `/analyze`, `/extractions/{id}`, `/products`, `/products/{id}`, `/products/{id}/similar`, `/summary`, `/ingredients/{name}`, `/reviews/pending`, `/reviews`; docs at `/docs`, demo at `/demo`.

**Database (PostgreSQL):** `products`, `product_ingredients`, `ingredient_reference`, `extractions`, `reviews`.

**Deployment:** Docker image on AWS EC2 (m7i-flex.large, Singapore; planned: Hugging Face Spaces, see Changes from the plan); Neon hosted PostgreSQL; secrets as environment variables.

## 13. Responsible use

- Every response carries "Not medical advice."
- NutriGuard reads labels, checks them and lists products with similar composition. It does not diagnose, say what anyone should take, or judge health claims.
- Mandatory rule flags always go to a person; the ML gate only adds catches.
- Values that were not verified are marked as such and excluded from matching.

## 14. Timeline

| Date | Work |
|---|---|
| 26 Oct | Setup; data audit; image download |
| 27 Oct | Truth audit; EDA; cleaning; frozen split; reference |
| 28 Oct | End-to-end baseline; start annotation |
| 29 Oct | Finish annotation; M1 |
| 30 Oct | M2; panel crops; OCR overnight |
| 31 Oct | Tagger dataset; M3 |
| 1 Nov | Rules; pipeline outputs on validation and test |
| 2 Nov | M5 review gate |
| 3 Nov | Database; M4 |
| 4 Nov | Gen AI; API; Docker; deployment |
| 5 Nov | Final evaluation; error analysis; report and deck |
| 6 Nov | Buffer, then submit |

**Changes from the plan** (the acceptance criteria and the test split were not changed):
- **Timeline:** the work ran to 20 Nov 2026 (submission 29 Nov), not 6 Nov; the order of the steps stayed the same.
- **Deployment:** AWS EC2 m7i-flex.large in Singapore instead of Hugging Face Spaces, because Docker Spaces need a paid PRO plan since mid-2026. Paid from AWS free-plan credits; stopped between demos. Live: http://18.140.254.23/demo
- **Gen AI:** runs locally and free with Ollama (`llama3.2:3b`); the cloud server uses the checked template summary.
- **M4:** a form option was added (same form, other forms, any form, or a named form).

**Cut order if time runs short:** autoencoder (keep cosine), then the phone-photo check, then the LLM (keep the template). The frozen test split, baselines and error analysis are never cut.

## 15. Success criteria

The project is complete when: every acceptance criterion is reported (met or not, with causes), the live API and demo work from a public link, every result table is saved and indexed, and the final report links each objective O1–O10 to its result.

## Sources

- Grand View Research, dietary supplements market (via press release, 2025 base year).
- CareEdge Ratings, India nutraceutical industry report (reported by IndiaMedToday, June 2026).
- Mordor Intelligence, recommendation engine market report (2025–2030).
- NIH Office of Dietary Supplements, Dietary Supplement Label Database: https://dsld.od.nih.gov/
