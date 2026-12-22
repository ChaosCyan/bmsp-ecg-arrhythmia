"""Leakage-controlled feature encoding, model fitting, and patient-wise CV."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import TARGET_CLASSES
from .features import HANDCRAFTED_FEATURES
from .evaluation import fold_metrics, classification_metrics

SEED = 2026


def feature_names(n_components: int = 20, use_pca: bool = True) -> list[str]:
    if use_pca:
        shape_names = [f"shape_pc{i + 1:02d}" for i in range(n_components)]
    else:
        shape_names = [f"shape_{i:03d}" for i in range(234)]
    return list(HANDCRAFTED_FEATURES) + shape_names


def build_preprocessor(
    n_components: int = 20,
    seed: int = SEED,
    use_pca: bool = True,
) -> ColumnTransformer:
    """Impute/scale handcrafted features and PCA-encode normalized beat shapes.

    Every transformation that learns from data lives inside this object, so it
    is re-fitted from scratch within each cross-validation training fold.
    """

    handcrafted = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    shape_steps: list[tuple[str, Any]] = [
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ]
    if use_pca:
        shape_steps.append(
            ("pca", PCA(n_components=n_components, svd_solver="randomized", random_state=seed))
        )
    shape = Pipeline(shape_steps)
    return ColumnTransformer(
        [
            ("handcrafted", handcrafted, list(HANDCRAFTED_FEATURES)),
            ("shape", shape, [f"shape_{i:03d}" for i in range(234)]),
        ],
        verbose_feature_names_out=False,
    )


MODEL_DISPLAY_NAMES = {
    "logreg_balanced": "Logistic regression (balanced)",
    "rf_balanced": "Random forest (balanced subsample)",
    "rf_unweighted": "Random forest (unweighted)",
    "hgb_balanced": "Hist. gradient boosting (balanced weights)",
    "lgbm_tuned": "LightGBM (tuned, cost-sensitive option explored)",
}


def class_weights(y: np.ndarray, power: float) -> dict[str, float]:
    """Inverse-frequency weights normalized so class N has weight 1.

    ``power=0`` is unweighted; ``power=1`` approximates balanced weighting;
    intermediate values soften the emphasis on extremely rare classes.
    """

    values, counts = np.unique(y, return_counts=True)
    counts_map = dict(zip(values, counts))
    n_count = counts_map.get("N", max(counts))
    return {
        str(cls): float((n_count / counts_map[str(cls)]) ** power)
        for cls in TARGET_CLASSES
        if str(cls) in counts_map
    }


def make_pipeline(
    model_name: str,
    n_components: int = 20,
    seed: int = SEED,
    *,
    use_pca: bool = True,
    weight_power: float | None = None,
) -> Pipeline:
    """Create one unfitted candidate pipeline."""

    preprocessor = build_preprocessor(n_components, seed, use_pca)
    if weight_power is None:
        weight_power = 1.0 if model_name in {"logreg_balanced", "rf_balanced", "hgb_balanced"} else 0.0
    if model_name.startswith("logreg"):
        classifier = LogisticRegression(
            C=1.0,
            solver="lbfgs",
            max_iter=3000,
            random_state=seed,
        )
    elif model_name.startswith("rf_"):
        classifier = RandomForestClassifier(
            n_estimators=500,
            max_features="sqrt",
            min_samples_leaf=1,
            n_jobs=-1,
            random_state=seed,
        )
    elif model_name == "hgb_balanced":
        classifier = HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.08,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=seed,
        )
    elif model_name == "lgbm_tuned":
        from lightgbm import LGBMClassifier

        classifier = LGBMClassifier(
            objective="multiclass",
            num_class=len(TARGET_CLASSES),
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            n_jobs=-1,
            random_state=seed,
            verbose=-1,
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")
    pipeline = Pipeline([("preprocess", preprocessor), ("classifier", classifier)])
    pipeline.bmsp_weight_power = float(weight_power)
    return pipeline


def fit_pipeline(pipeline: Pipeline, X: Any, y: np.ndarray) -> Pipeline:
    """Fit a pipeline, supplying balanced sample weights for HGB when needed."""

    model_name = getattr(pipeline, "name", None)
    classifier = pipeline.named_steps["classifier"]
    power = float(getattr(pipeline, "bmsp_weight_power", 0.0))
    weights_map = class_weights(y, power) if power > 0 else None
    if isinstance(classifier, (LogisticRegression, RandomForestClassifier)) or classifier.__class__.__name__ == "LGBMClassifier":
        if classifier.__class__.__name__ == "LGBMClassifier":
            classifier.set_params(num_class=len(np.unique(y)))
        classifier.set_params(class_weight=weights_map)
        pipeline.fit(X, y)
    elif isinstance(classifier, HistGradientBoostingClassifier):
        weights = (
            np.asarray([weights_map[str(label)] for label in y], dtype=np.float64)
            if weights_map is not None
            else None
        )
        pipeline.fit(X, y, classifier__sample_weight=weights)
    else:
        pipeline.fit(X, y)
    return pipeline


@dataclass
class ModelRun:
    name: str
    pipeline: Pipeline
    train_time_s: float
    fold_metrics: list[dict[str, float]]


def fit_and_predict(
    pipeline: Pipeline,
    X_train: Any,
    y_train: np.ndarray,
    X_eval: Any,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit one model and return hard labels, probabilities, and fit time."""

    start = time.perf_counter()
    fit_pipeline(pipeline, X_train, y_train)
    elapsed = time.perf_counter() - start
    pred = pipeline.predict(X_eval)
    prob = pipeline.predict_proba(X_eval)
    # sklearn orders classes_ lexicographically; align columns to N,S,V,F.
    fitted_classes = list(pipeline.named_steps["classifier"].classes_)
    prob = np.asarray(prob)[:, [fitted_classes.index(cls) for cls in TARGET_CLASSES]]
    return np.asarray(pred), np.asarray(prob), float(elapsed)


def random_forest_importance(
    pipeline: Pipeline, n_components: int = 20, use_pca: bool = True
) -> list[dict[str, Any]]:
    """Return impurity-based importances aligned with transformed features."""

    clf = pipeline.named_steps["classifier"]
    if not hasattr(clf, "feature_importances_"):
        raise TypeError("The fitted classifier has no impurity-based feature importances.")
    importance = np.asarray(clf.feature_importances_, dtype=np.float64)
    names = feature_names(n_components, use_pca)
    if len(names) != len(importance):
        raise ValueError((len(names), len(importance)))
    order = np.argsort(importance)[::-1]
    return [
        {
            "rank": int(rank + 1),
            "feature": names[i],
            "importance": float(importance[i]),
        }
        for rank, i in enumerate(order)
    ]


def pca_explained_variance(pipeline: Pipeline) -> dict[str, Any]:
    """Extract PCA explained-variance diagnostics from a fitted pipeline."""

    pca: PCA = pipeline.named_steps["preprocess"].named_transformers_["shape"].named_steps["pca"]
    ratio = np.asarray(pca.explained_variance_ratio_, dtype=np.float64)
    return {
        "n_components": int(pca.n_components_),
        "explained_variance_ratio": ratio.tolist(),
        "cumulative_explained_variance": float(np.sum(ratio)),
    }


def logistic_coefficients(
    pipeline: Pipeline, n_components: int = 20, use_pca: bool = True
) -> list[dict[str, Any]]:
    """Mean absolute standardized coefficient across the four one-vs-rest rows."""

    clf = pipeline.named_steps["classifier"]
    coef = np.asarray(clf.coef_, dtype=np.float64)
    names = feature_names(n_components, use_pca)
    if coef.shape[1] != len(names):
        raise ValueError((coef.shape, len(names)))
    magnitude = np.mean(np.abs(coef), axis=0)
    order = np.argsort(magnitude)[::-1]
    return [
        {
            "rank": int(rank + 1),
            "feature": names[i],
            "mean_abs_coefficient": float(magnitude[i]),
        }
        for rank, i in enumerate(order)
    ]


def lightgbm_gain_importance(
    pipeline: Pipeline, n_components: int = 20, use_pca: bool = True
) -> list[dict[str, Any]]:
    """Return LightGBM total-gain importance aligned with input columns."""

    classifier = pipeline.named_steps["classifier"]
    values = np.asarray(classifier.booster_.feature_importance(importance_type="gain"), dtype=np.float64)
    names = feature_names(n_components, use_pca)
    if len(names) != len(values):
        raise ValueError((len(names), len(values)))
    total = float(values.sum())
    order = np.argsort(values)[::-1]
    return [
        {
            "rank": int(rank + 1),
            "feature": names[i],
            "gain": float(values[i]),
            "gain_share": float(values[i] / total) if total > 0 else 0.0,
        }
        for rank, i in enumerate(order)
    ]
