"""Train baseline (LogReg, RandomForest) and XGBoost models, pick the best by PR-AUC,
optimise the decision threshold using business costs, and save artefacts."""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve,
                             confusion_matrix, recall_score, precision_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C
from .data_gen import generate

try:
    from xgboost import XGBClassifier
except ImportError:  # keep the project runnable without xgboost
    XGBClassifier = None
try:
    from imblearn.over_sampling import SMOTE
except ImportError:
    SMOTE = None


def build_preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), C.NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), C.CATEGORICAL),
    ])


def candidate_models(pos_weight):
    models = {
        "logreg": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(n_estimators=200, n_jobs=-1,
                                                class_weight="balanced_subsample",
                                                random_state=C.SEED),
    }
    if XGBClassifier is not None:
        models["xgboost"] = XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.08,
                                          subsample=0.9, colsample_bytree=0.9,
                                          scale_pos_weight=pos_weight, eval_metric="aucpr",
                                          random_state=C.SEED, n_jobs=-1)
    else:
        models["hist_gb"] = HistGradientBoostingClassifier(random_state=C.SEED)
    return models


def best_threshold(y_true, proba):
    """Minimise COST_FN * FN + COST_FP * FP over candidate thresholds."""
    _, _, th = precision_recall_curve(y_true, proba)
    best_t, best_cost = 0.5, np.inf
    for t in np.unique(np.r_[th, 0.5]):
        pred = proba >= t
        fn = int(((~pred) & (y_true == 1)).sum())
        fp = int((pred & (y_true == 0)).sum())
        cost = C.COST_FN * fn + C.COST_FP * fp
        if cost < best_cost:
            best_t, best_cost = float(t), cost
    return best_t, best_cost


def main(use_smote=True):
    df = pd.read_csv(C.DATA_PATH) if C.DATA_PATH.exists() else generate()
    X, y = df[C.FEATURES], df[C.TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=C.SEED)
    X_tr, X_val, y_tr, y_val = train_test_split(X_tr, y_tr, test_size=0.2, stratify=y_tr, random_state=C.SEED)

    pre = build_preprocessor()
    Xtr_t = pre.fit_transform(X_tr)
    Xval_t, Xte_t = pre.transform(X_val), pre.transform(X_te)

    pos_weight = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
    if use_smote and SMOTE is not None:
        Xtr_t, y_fit = SMOTE(random_state=C.SEED).fit_resample(Xtr_t, y_tr)
        pos_weight = 1.0  # already balanced by SMOTE
        print("Applied SMOTE ->", dict(pd.Series(y_fit).value_counts()))
    else:
        y_fit = y_tr

    results, fitted = {}, {}
    for name, model in candidate_models(pos_weight).items():
        model.fit(Xtr_t, y_fit)
        p = model.predict_proba(Xval_t)[:, 1]
        results[name] = float(average_precision_score(y_val, p))
        fitted[name] = model
        print(f"{name:14s} val PR-AUC = {results[name]:.4f}")

    best = max(results, key=results.get)
    model = fitted[best]
    thr, _ = best_threshold(y_val.values, model.predict_proba(Xval_t)[:, 1])

    p_te = model.predict_proba(Xte_t)[:, 1]
    pred = p_te >= thr
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    metrics = {
        "best_model": best, "threshold": thr, "val_pr_auc": results,
        "test_roc_auc": float(roc_auc_score(y_te, p_te)),
        "test_pr_auc": float(average_precision_score(y_te, p_te)),
        "fraud_recall": float(recall_score(y_te, pred)),
        "precision": float(precision_score(y_te, pred, zero_division=0)),
        "false_positive_rate": float(fp / (fp + tn)),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "targets_met": {"recall>0.80": bool(recall_score(y_te, pred) > 0.8),
                        "fpr<0.05": bool(fp / (fp + tn) < 0.05)},
    }
    C.MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"pre": pre, "model": model}, C.MODEL_PATH)
    C.META_PATH.write_text(json.dumps({"threshold": thr, "model": best}, indent=2))
    C.REPORT_PATH.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
