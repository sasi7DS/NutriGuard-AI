# NutriGuard AI

**Label Intelligence for Nutraceuticals and Functional Foods** · Capstone Project 2 · Sasirekha Kumar

NutriGuard AI reads a supplement label photo and returns checked, structured data: every ingredient with its amount
and unit in standard form, a risk score per value, the values a person should check, products with similar
composition, and a plain-language summary. It is served through a FastAPI REST API with a PostgreSQL database.
Not medical advice.

**Live demo:** http://18.140.254.23/demo · API docs: http://18.140.254.23/docs
(AWS EC2, Singapore; the server is stopped between demos to save credits, so the link works only while it is running.)

**Final report:** [reports/final_report/NutriGuard_AI_Final_Report.pdf](reports/final_report/NutriGuard_AI_Final_Report.pdf) (also as .docx)

Full introduction (problem, objectives, scope, assumptions, metrics, stakeholders, market, workflow):
**[docs/00_project_charter.md](docs/00_project_charter.md)**

## Models
| # | Model | Type |
|---|---|---|
| M1 | Image quality checker | CNN from scratch |
| M2 | Panel detector | Fine-tuned YOLOv8n |
| M3 | Ingredient tagger | Bidirectional LSTM |
| M4 | Recommender | Denoising autoencoder |
| M5 | Review gate | LightGBM |
| — | Summary | Grounded language model |

## Setup (VS Code)
```
python -m venv .venv
.venv\Scripts\activate            # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```
Then open `notebooks/00_setup_check.ipynb`, select the `.venv` kernel and run all cells.

## Data
Put the five folders of DSLD label JSON files in `data/raw/tablets/`, `powders/`, `liquids/`, `softgels/`, `gummies/`.

## Results
Every table and figure is saved under `reports/<notebook>/` and listed in `reports/00_results_index.csv`.
The final scorecard is in `reports/15_final_evaluation/` (notebook 15). **5 of 10 acceptance criteria met**,
each one measured once on a frozen, brand-held-out test set (450 labels):

| Component | Result | Target | Met? |
|---|---|---|---|
| M1 quality CNN | recall 1.000, precision 0.996 | recall >= 0.95 | met |
| M2 panel detector | mean IoU 0.820 (whole image 0.185) | >= 0.80 | met |
| OCR on panel crops | amount recall 0.769 | >= 0.85 | not met (small print) |
| M3 BiLSTM tagger | item F1 0.725; +0.052 vs rules, significant | rules + 0.05 | met |
| Rules | 98% of planted mg/mcg errors caught | >= 0.95 | met |
| M5 review gate | recall 0.939 at 63.5% review; -32% cost vs rules | 0.90 at <= 25% review | not met (review rate) |
| M4 recommender | P@5 0.758 vs cosine 0.756 | above cosine | not met (tie) |
| Gen AI, LLM alone | faithful 0.90 on a fresh sample | >= 0.95 | not met |
| Gen AI, what users see | faithful 1.00 (guardrails + template) | >= 0.95 | met |
| API | 27.8 s per label (OCR 98%) | <= 10 s | not met |

End to end: 63.5% of true rows read correctly; 93.9% of wrong values are sent to a person; 6.2 slip through per
100 labels. Illustrative value: 3.1 vs 4.0 minutes per label (22% saved; range -31% to +42% across assumptions).

## Notebooks
| # | Notebook | # | Notebook |
|---|---|---|---|
| 00 | Setup check | 08 | OCR and tagging data |
| 01 | Data audit | 09 | M3 ingredient extraction |
| 02 | Data collection | 10 | Rule-based validation |
| 03 | EDA, cleaning, frozen split | 11 | M5 review gate |
| 04 | End-to-end baseline | 12 | M4 recommendation engine |
| 05 | Panel annotation | 13 | Gen AI summary |
| 06 | M1 image quality CNN | 14 | Database and API |
| 07 | M2 panel detection | 15 | Final evaluation |

## Run the API locally
```
copy .env.example .env               # then put your Neon DATABASE_URL in .env (without it, a local SQLite file is used)
uvicorn app.api.main:app --port 8000
```
Open http://localhost:8000/demo. Tests: `pytest tests` (13 tests, on a throw-away SQLite database).
The Gen AI summary uses a local LLM if Ollama is running (`ollama pull llama3.2:3b`); otherwise the checked template summary is used.

## Deployment (Docker on AWS EC2)
`python deploy/make_bundle.py` builds a 41 MB bundle (no secrets). On an EC2 m7i-flex.large (Ubuntu 24.04, 30 GB),
`bash deploy/setup_ec2.sh` installs Docker, builds the image and runs it on port 80 with `--restart unless-stopped`.
Step by step: **[deploy/AWS_DEPLOY_GUIDE.md](deploy/AWS_DEPLOY_GUIDE.md)**. Never commit `.env` or the `.pem` key.
