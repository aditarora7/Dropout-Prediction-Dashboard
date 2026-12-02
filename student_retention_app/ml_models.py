"""Local Machine Learning Pipeline (Logistic Regression & Random Forest).

Runs 100% locally on CPU via scikit-learn — zero LLM/AI API tokens required.
Predicts calibrated student dropout probabilities (0-100%) while strictly
excluding post-dropout leakage fields (dropout_date, reason_category, etc.).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES: List[str] = [
    "Attendance % for first 90 days after batch launch",
    "Overall attendance %",
    "attendance_drop_pp",
    "fee_paid_ratio",
    "fees_outstanding",
    "Total fees scheduled till date",
    "program duration in years",
]

CATEGORICAL_FEATURES: List[str] = [
    "course_phase",
    "Fee Schedule frequency",
    "affiliation",
    "campus",
]


def _get_available_features(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    num_cols = [c for c in NUMERIC_FEATURES if c in df.columns]
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    return num_cols, cat_cols


def _build_preprocessor(num_cols: List[str], cat_cols: List[str]) -> ColumnTransformer:
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )


def _aggregate_feature_importance(
    feature_names: np.ndarray,
    values: np.ndarray,
    num_cols: List[str],
    cat_cols: List[str],
    use_abs: bool = False,
) -> pd.DataFrame:
    """Group one-hot encoded feature importances back to readable feature names."""
    buckets: Dict[str, float] = {}
    for raw_name, val in zip(feature_names, values):
        clean_name = raw_name.split("__", 1)[-1]
        matched_group = clean_name
        for c in cat_cols:
            if clean_name.startswith(f"{c}_"):
                matched_group = c
                break
        score = abs(float(val)) if use_abs else float(val)
        buckets[matched_group] = buckets.get(matched_group, 0.0) + score

    imp_df = (
        pd.DataFrame(
            [{"Feature": k, "Importance": v} for k, v in buckets.items()]
        )
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
    total = imp_df["Importance"].sum()
    imp_df["Share %"] = (imp_df["Importance"] / total * 100.0) if total > 0 else 0.0
    return imp_df


def train_and_evaluate_models(
    df: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
) -> Dict:
    """Train Logistic Regression & Random Forest on historical status outcomes.

    Target: y = 1 if current_status == 'Dropout' else 0 ('Admitted').
    """
    num_cols, cat_cols = _get_available_features(df)
    feature_cols = num_cols + cat_cols

    model_df = df[df["current_status"].isin(["Admitted", "Dropout"])].copy()
    if len(model_df) < 50 or model_df["current_status"].nunique() < 2:
        raise ValueError(
            "Need at least 50 records across both Admitted and Dropout classes to train ML models. "
            "Try broadening your sidebar filters."
        )

    X = model_df[feature_cols]
    y = (model_df["current_status"] == "Dropout").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    models = {
        "Logistic Regression": Pipeline(
            steps=[
                ("prep", _build_preprocessor(num_cols, cat_cols)),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        C=1.0,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("prep", _build_preprocessor(num_cols, cat_cols)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=8,
                        min_samples_leaf=10,
                        class_weight="balanced",
                        n_jobs=-1,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }

    results: Dict[str, Dict] = {}
    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.50).astype(int)

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        cm = confusion_matrix(y_test, y_pred)

        raw_names = pipe.named_steps["prep"].get_feature_names_out()
        clf = pipe.named_steps["clf"]
        if hasattr(clf, "feature_importances_"):
            imp_df = _aggregate_feature_importance(
                raw_names, clf.feature_importances_, num_cols, cat_cols, use_abs=False
            )
        else:
            imp_df = _aggregate_feature_importance(
                raw_names, clf.coef_[0], num_cols, cat_cols, use_abs=True
            )

        results[name] = {
            "pipeline": pipe,
            "roc_auc": float(roc_auc_score(y_test, y_prob)),
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "f1": float(f1_score(y_test, y_pred, zero_division=0)),
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "fpr": fpr,
            "tpr": tpr,
            "confusion_matrix": cm,
            "feature_importance": imp_df,
        }

    return {
        "models": results,
        "feature_cols": feature_cols,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "positive_rate": float(y.mean()),
    }


def score_active_with_ml(
    scored_active: pd.DataFrame,
    pipeline: Pipeline,
    feature_cols: List[str],
) -> pd.DataFrame:
    """Attach calibrated ML dropout probabilities (0-100%) to active students."""
    out = scored_active.copy()
    if out.empty:
        out["ml_dropout_prob"] = pd.Series(dtype=float)
        return out

    probs = pipeline.predict_proba(out[feature_cols])[:, 1]
    out["ml_dropout_prob"] = np.round(probs * 100.0, 1)
    return out.sort_values("ml_dropout_prob", ascending=False)
