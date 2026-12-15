FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    FINROUTE_MODEL_DIR=/app/models/transformer/distilbert_product_classifier_v3 \
    FINROUTE_CALIBRATION_REPORT=/app/outputs/experiments/v3/distilbert_calibrated/calibrated_report.json

WORKDIR /app

COPY requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt

COPY .streamlit/ ./.streamlit/
COPY app/ ./app/
COPY api/ ./api/
COPY src/ ./src/
COPY models/transformer/distilbert_product_classifier_v3/ ./models/transformer/distilbert_product_classifier_v3/
COPY outputs/experiments/v3/distilbert_calibrated/calibrated_report.json ./outputs/experiments/v3/distilbert_calibrated/calibrated_report.json

USER 10001:10001

FROM runtime AS streamlit-ui

EXPOSE 8501
CMD ["streamlit", "run", "app/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]

FROM runtime AS api

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)" || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
