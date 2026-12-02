# 🛡️ SentinelGuard — Real-Time Banking Fraud Intelligence & Explainable Risk Scoring

An end-to-end ML project: imbalanced-data handling (SMOTE), model comparison (LogReg / Random Forest / XGBoost),
cost-sensitive threshold optimisation, SHAP explanations, a FastAPI scoring service (<100 ms) and a Streamlit analyst dashboard.

## Targets (from the brief)
Fraud recall > 80% · False-positive rate < 5% · Latency < 100 ms · Explainable decisions (PSD2 / PCI DSS)

## Structure
```
src/sentinelguard/   data_gen.py, train.py, predict.py, config.py
app/main.py          FastAPI service
dashboard/           Streamlit analyst dashboard
tests/               pytest
docs/roadmap.md      Basic -> Advanced -> SOTA upgrades
Dockerfile, docker-compose.yml
```

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export PYTHONPATH=src                                  # Windows: set PYTHONPATH=src

python -m sentinelguard.data_gen --rows 50000          # synthetic data (~1% fraud)
python -m sentinelguard.train                          # trains, tunes threshold, saves models/
uvicorn app.main:app --reload                          # API  -> http://localhost:8000/docs
streamlit run dashboard/streamlit_app.py               # dashboard
pytest
```

## Example API call
```bash
curl -X POST localhost:8000/score -H "Content-Type: application/json" -d '{
 "amount": 2400, "hour": 2, "txn_type": "online", "merchant_category": "crypto",
 "country": "NG", "device_risk_score": 0.8, "ip_risk_score": 0.7,
 "is_new_device": 1, "txn_count_24h": 7}'
```
Response: `risk_score` (0-100), `decision` (APPROVE / REVIEW / BLOCK), SHAP-based `reasons`, `latency_ms`.

## Using real data
Swap `data/transactions.csv` with the Kaggle *Credit Card Fraud* or *IEEE-CIS* dataset and adjust the
column lists in `src/sentinelguard/config.py`.

## Deployment
`docker compose up --build` (API :8000, dashboard :8501). For AWS: EC2 free tier, S3 for model artefacts, Lambda + API Gateway for serverless inference.
