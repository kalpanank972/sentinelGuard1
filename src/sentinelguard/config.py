from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "transactions.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
META_PATH = ROOT / "models" / "meta.json"
REPORT_PATH = ROOT / "models" / "metrics.json"

CATEGORICAL = ["txn_type", "merchant_category", "country"]
NUMERIC = ["amount", "hour", "device_risk_score", "ip_risk_score",
           "is_new_device", "txn_count_24h"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "is_fraud"

# Cost-sensitive threshold optimisation (a missed fraud costs far more than a false alert)
COST_FN = 500.0   # missed fraud
COST_FP = 5.0     # manual review of a legitimate txn

SEED = 42
