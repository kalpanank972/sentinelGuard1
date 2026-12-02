# Upgrade Roadmap (from the project brief)

**Basic (Weeks 1-2)**: Logistic Regression + Random Forest, SMOTE, Streamlit dashboard  -> implemented
**Intermediate (Week 3)**: XGBoost + tuning (Optuna/GridSearchCV), SHAP, FastAPI, cost-sensitive threshold -> implemented (tuning left as an exercise)
**Advanced (Week 4)**: Isolation Forest/Autoencoders, GNNs (PyTorch Geometric), Evidently AI drift monitoring, AWS Lambda + API Gateway, alerting dashboard
**SOTA**: Federated learning, VLM cheque-fraud via AWS Bedrock, multi-agent system, online learning with River

## Suggested next steps
1. Add Optuna tuning in `train.py`
2. Add `IsolationForest` as an unsupervised second signal in `predict.py`
3. Add Prometheus metrics endpoint to `app/main.py` + Grafana
4. Add Evidently drift report notebook in `notebooks/`
