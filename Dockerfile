# NutriGuard AI: the REST API with all models, in one image (Step 14b).
#   build:  docker build -t nutriguard:1.0 .
#   run:    docker run -d --name nutriguard --restart unless-stopped --env-file .env -p 80:8000 nutriguard:1.0
# The database password is NOT in the image: it comes from .env at run time (--env-file).
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    NUTRIGUARD_ROOT=/app \
    PYTHONPATH=/app/src:/app

# System libraries needed by OpenCV (used by YOLO and EasyOCR); curl for the health check
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 1. Python packages (the slowest layer; cached while requirements do not change)
#    PyTorch from its CPU-only index: about 200 MB instead of about 2 GB of GPU libraries the server cannot use
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 torchvision==0.29.2
COPY deploy/requirements-docker.txt /tmp/requirements-docker.txt
RUN pip install -r /tmp/requirements-docker.txt

# 2. EasyOCR's text models, downloaded now so the server never downloads at start-up
RUN python -c "import easyocr; easyocr.Reader(['en'], gpu=False, verbose=False)"

# 3. The project: code, settings, trained models, reference data
COPY pyproject.toml ./
COPY config ./config
COPY src ./src
COPY app ./app
COPY models ./models
COPY data/processed ./data/processed
RUN mkdir -p data/interim

EXPOSE 8000
HEALTHCHECK --interval=60s --timeout=10s --start-period=120s CMD curl -fs http://localhost:8000/health || exit 1
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
