# DQ-Recommender: one Dockerfile, two images.
#   docker build --target api -t dq-recommender-api .    FastAPI service on :8000
#   docker build --target ui  -t dq-recommender-ui  .    Streamlit app on :8501
# CPU-only PyTorch keeps the image ~1.5 GB smaller than the default CUDA wheels; the models here run fine on CPU.

FROM python:3.11-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf
WORKDIR /app
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2"
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt
# Bake the Sentence-BERT weights into the image so containers start without internet access.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
ENV HF_HUB_OFFLINE=1
RUN useradd --create-home --uid 1000 dq && mkdir -p /data && chown dq /data
COPY dq/ dq/
COPY artifacts/ artifacts/

# ---------------------------------------------------------------- REST API
FROM base AS api
COPY api/ api/
USER dq
ENV DQ_LLM_CACHE=/data/llm_judge_cache.jsonl \
    WEB_CONCURRENCY=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status == 200 else 1)"
# One worker per container: each worker holds its own copy of the models, so scale with replicas instead.
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers ${WEB_CONCURRENCY}"]

# ---------------------------------------------------------------- Streamlit UI
FROM base AS ui
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY app.py .
COPY .streamlit/ .streamlit/
COPY sample_data/ sample_data/
USER dq
# /app is read-only for this user, so the LLM decision cache must live in /data
ENV DQ_LLM_CACHE=/data/llm_judge_cache.jsonl
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health').status == 200 else 1)"
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
