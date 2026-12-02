# 🛡️ SentinelGuard – AI-Powered Banking Fraud Detection System

SentinelGuard is an end-to-end AI/ML banking fraud detection and risk intelligence platform designed to identify suspicious financial transactions and support faster fraud prevention decisions.

## 🚀 Key Features

- **Fraud Detection:** Machine learning-based transaction classification.
- **Model Comparison:** Logistic Regression, Random Forest, and XGBoost.
- **Risk Scoring:** Calculates fraud probability and risk score for transactions.
- **Explainable AI:** Provides lightweight explanations using model coefficients.
- **Real-Time API:** FastAPI-based transaction scoring.
- **Interactive Dashboard:** Streamlit dashboard for transaction analysis.
- **Batch Scoring:** Upload CSV files to analyze multiple transactions.
- **Model Evaluation:** Performance metrics and confusion matrix.

## 🧠 Machine Learning Performance

The trained Logistic Regression model achieved the following test results:

| Metric | Result |
|---|---:|
| ROC-AUC | 0.9290 |
| PR-AUC | 0.8251 |
| Fraud Recall | 80.77% |
| Precision | 96.33% |
| False Positive Rate | 0.03% |

**Best Model:** Logistic Regression

## 🛠️ Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- FastAPI
- Streamlit
- Joblib
- Pytest

## 📂 Project Structure

```text
SentinelGuard/
│
├── app/
│   └── main.py
│
├── dashboard/
│   └── streamlit_app.py
│
├── data/
│
├── docs/
│   └── roadmap.md
│
├── models/
│   ├── meta.json
│   └── metrics.json
│
├── notebooks/
│
├── src/
│   └── sentinelguard/
│       ├── __init__.py
│       ├── config.py
│       ├── data_gen.py
│       ├── predict.py
│       └── train.py
│
├── tests/
│   └── test_pipeline.py
│
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/kalpanank972/sentinelGuard1.git
cd sentinelGuard1
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment (Windows)

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Configure Python path (PowerShell)

```powershell
$env:PYTHONPATH = "$PWD\src"
```

### 6. Generate transaction data

```bash
python -m sentinelguard.data_gen --rows 50000
```

### 7. Train the machine learning model

```bash
python -m sentinelguard.train
```

## ▶️ Running the Application

### Start the FastAPI server

```bash
python -m uvicorn app.main:app --reload
```

API documentation:

http://127.0.0.1:8000/docs

Health endpoint:

http://127.0.0.1:8000/health

### Start the Streamlit dashboard

Open a second terminal, activate the virtual environment, navigate to the project directory, and run:

```bash
streamlit run dashboard/streamlit_app.py
```

Dashboard:

http://localhost:8501

## 🔍 API Endpoint

**POST** `/score`

Example transaction:

```json
{
  "amount": 2400,
  "hour": 2,
  "txn_type": "online",
  "merchant_category": "crypto",
  "country": "NG",
  "device_risk_score": 0.8,
  "ip_risk_score": 0.7,
  "is_new_device": 1,
  "txn_count_24h": 7
}
```

The API returns:

- Fraud risk score
- Fraud probability
- Transaction decision (APPROVE, REVIEW, or BLOCK)
- Risk explanation
- Prediction latency

## 🧪 Testing

Run the project tests using:

```bash
pytest
```

## 🎯 Project Objective

The main objective of SentinelGuard is to demonstrate how machine learning, explainable predictions, and real-time APIs can work together to identify potentially fraudulent banking transactions.

## 👩‍💻 Author

**Kalpana N K**

GitHub: https://github.com/kalpanank972

---

⭐ If you find this project interesting, consider giving the repository a star!