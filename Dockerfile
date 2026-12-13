FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY api ./api
COPY src ./src
COPY data ./data
COPY models ./models

# Download the public Telco Customer Churn CSV and train the model artifact
# if no pre-trained model is present in models/churn_model.joblib.
RUN if [ ! -f models/churn_model.joblib ]; then \
      curl -fsSL "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv" \
        -o data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv && \
      python -m src.train --data-path data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv; \
    fi

EXPOSE 8000

CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
