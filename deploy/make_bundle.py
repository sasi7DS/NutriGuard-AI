"""Run ON YOUR LAPTOP, from the project folder:   python deploy/make_bundle.py
Makes nutriguard_deploy.zip: only what the server needs (code, settings, trained models, reference data),
about 45 MB instead of the whole project. .env is NOT included (copy it to the server separately).
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ["Dockerfile", ".dockerignore", "pyproject.toml", "deploy/requirements-docker.txt", "deploy/setup_ec2.sh",
         "models/m1_quality_cnn.pt", "models/m1_quality_cnn.json", "models/m2_panel_yolov8n.pt",
         "models/m3_tagger.pt", "models/m3_vocab.json", "models/m4_autoencoder.pt", "models/m4_recommender.json",
         "models/m5_review_gate.txt", "models/m5_review_gate.json", "models/m5_calibrator.joblib",
         "data/processed/ingredient_reference.csv", "data/processed/ingredient_synonyms.csv",
         "data/processed/recommendation/catalogue.csv", "data/processed/recommendation/catalogue_vectors.npz"]
FOLDERS = ["config", "src", "app"]


def main():
    out = ROOT / "nutriguard_deploy.zip"
    missing = [f for f in FILES if not (ROOT / f).exists()]
    if missing:
        raise SystemExit("Missing files: " + ", ".join(missing))
    paths = [ROOT / f for f in FILES]
    for d in FOLDERS:
        paths += [p for p in (ROOT / d).rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in paths:
            arc = p.relative_to(ROOT).as_posix()
            if arc == "deploy/setup_ec2.sh":           # keep Linux line endings, whatever the editor saved
                z.writestr(arc, p.read_bytes().replace(b"\r\n", b"\n"))
            else:
                z.write(p, arc)
    print(f"wrote {out.name}: {len(paths)} files, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
