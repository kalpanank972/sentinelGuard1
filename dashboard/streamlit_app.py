"""Analyst dashboard.  Run: streamlit run dashboard/streamlit_app.py"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sentinelguard import config as C
from sentinelguard.predict import score_transaction

st.set_page_config(page_title="SentinelGuard", page_icon="🛡️", layout="wide")
st.title("🛡️ SentinelGuard — Fraud Intelligence Dashboard")

if not C.MODEL_PATH.exists():
    st.error("Model not found. Run `python -m sentinelguard.data_gen` then `python -m sentinelguard.train`.")
    st.stop()

tab1, tab2, tab3 = st.tabs(["Score a transaction", "Batch scoring", "Model performance"])

with tab1:
    c1, c2, c3 = st.columns(3)
    amount = c1.number_input("Amount", 0.0, 1_000_000.0, 250.0)
    hour = c1.slider("Hour of day", 0, 23, 14)
    txn_type = c1.selectbox("Type", ["card_present", "online", "upi", "transfer", "atm"])
    merchant = c2.selectbox("Merchant", ["grocery", "electronics", "travel", "fuel", "gaming", "jewelry", "restaurant", "crypto"])
    country = c2.selectbox("Country", ["IN", "US", "GB", "AE", "SG", "NG", "RU"])
    cnt = c2.number_input("Txns in last 24h", 0, 100, 1)
    dev = c3.slider("Device risk", 0.0, 1.0, 0.2)
    ip = c3.slider("IP risk", 0.0, 1.0, 0.2)
    new_dev = c3.checkbox("New device")
    if st.button("Score", type="primary"):
        r = score_transaction(dict(amount=amount, hour=hour, txn_type=txn_type, merchant_category=merchant,
                                   country=country, device_risk_score=dev, ip_risk_score=ip,
                                   is_new_device=int(new_dev), txn_count_24h=cnt))
        m1, m2, m3 = st.columns(3)
        m1.metric("Risk score (0-100)", r["risk_score"])
        m2.metric("Decision", r["decision"])
        m3.metric("Latency (ms)", r["latency_ms"])
        if r["decision"] == "BLOCK":
            st.error("🚨 High risk — alert raised for analyst review")
        elif r["decision"] == "REVIEW":
            st.warning("⚠️ Medium risk — manual review recommended")
        else:
            st.success("✅ Approved")
        st.subheader("Why this score? (explainability)")
        st.dataframe(pd.DataFrame(r["reasons"]), use_container_width=True)

with tab2:
    up = st.file_uploader("Upload CSV with transaction columns", type="csv")
    if up:
        df = pd.read_csv(up)
        out = [score_transaction(row.to_dict()) for _, row in df.head(500).iterrows()]
        df["risk_score"] = [o["risk_score"] for o in out]
        df["decision"] = [o["decision"] for o in out]
        st.dataframe(df.sort_values("risk_score", ascending=False), use_container_width=True)
        st.bar_chart(df["decision"].value_counts())

with tab3:
    if C.REPORT_PATH.exists():
        m = json.loads(C.REPORT_PATH.read_text())
        a, b, c, d = st.columns(4)
        a.metric("Fraud recall", f"{m['fraud_recall']:.2%}")
        b.metric("False positive rate", f"{m['false_positive_rate']:.2%}")
        c.metric("PR-AUC", f"{m['test_pr_auc']:.3f}")
        d.metric("ROC-AUC", f"{m['test_roc_auc']:.3f}")
        st.json(m)
