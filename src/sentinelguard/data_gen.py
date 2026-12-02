"""Synthetic, highly imbalanced banking transaction generator (~1% fraud)."""
import argparse
import numpy as np
import pandas as pd
from .config import DATA_PATH, SEED

TXN_TYPES = ["card_present", "online", "upi", "transfer", "atm"]
MERCHANTS = ["grocery", "electronics", "travel", "fuel", "gaming", "jewelry", "restaurant", "crypto"]
COUNTRIES = ["IN", "US", "GB", "AE", "SG", "NG", "RU"]


def generate(n=50_000, fraud_rate=0.01, seed=SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < fraud_rate).astype(int)
    # only ~90% of fraud looks 'obviously' different; the rest is stealthy (hard cases, overlap)
    f = (y == 1) & (rng.random(n) < 0.9)

    amount = np.where(f, rng.lognormal(6.5, 1.1, n), rng.lognormal(4.3, 1.0, n))
    hour = np.where(f, rng.choice([0, 1, 2, 3, 4, 23, 12, 18], n), rng.integers(6, 23, n))
    device = np.clip(np.where(f, rng.normal(0.65, 0.2, n), rng.normal(0.2, 0.12, n)), 0, 1)
    ip = np.clip(np.where(f, rng.normal(0.6, 0.22, n), rng.normal(0.18, 0.12, n)), 0, 1)
    new_dev = np.where(f, rng.random(n) < 0.7, rng.random(n) < 0.08).astype(int)
    cnt = np.where(f, rng.poisson(6, n), rng.poisson(1.5, n))

    txn_type = np.where(f, rng.choice(TXN_TYPES, n, p=[.05, .5, .15, .25, .05]),
                        rng.choice(TXN_TYPES, n, p=[.4, .25, .2, .1, .05]))
    merchant = np.where(f, rng.choice(MERCHANTS, n, p=[.03, .3, .12, .02, .15, .15, .03, .2]),
                        rng.choice(MERCHANTS, n, p=[.3, .1, .08, .15, .03, .02, .3, .02]))
    country = np.where(f, rng.choice(COUNTRIES, n, p=[.2, .15, .1, .1, .05, .2, .2]),
                       rng.choice(COUNTRIES, n, p=[.9, .03, .02, .02, .02, .005, .005]))

    return pd.DataFrame({
        "transaction_id": np.arange(1, n + 1),
        "amount": amount.round(2), "hour": hour, "txn_type": txn_type,
        "merchant_category": merchant, "country": country,
        "device_risk_score": device.round(3), "ip_risk_score": ip.round(3),
        "is_new_device": new_dev, "txn_count_24h": cnt, "is_fraud": y,
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, default=50_000)
    a = p.parse_args()
    DATA_PATH.parent.mkdir(exist_ok=True)
    df = generate(a.rows)
    df.to_csv(DATA_PATH, index=False)
    print(f"Wrote {len(df)} rows ({df.is_fraud.mean():.2%} fraud) -> {DATA_PATH}")
