"""Búsqueda de hiperparámetros con Optuna (TPE + MedianPruner)."""

from __future__ import annotations

import numpy as np
import optuna
import xgboost as xgb
from loguru import logger
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from src.preprocessing.pipeline import build_preprocessor, get_feature_cols


optuna.logging.set_verbosity(optuna.logging.WARNING)


def _suggest_params(trial: optuna.Trial, search_space: dict) -> dict:
    params = {}
    for name, cfg in search_space.items():
        if cfg["type"] == "int":
            params[name] = trial.suggest_int(
                name, cfg["low"], cfg["high"], step=cfg.get("step", 1)
            )
        elif cfg["type"] == "float":
            params[name] = trial.suggest_float(
                name, cfg["low"], cfg["high"], log=cfg.get("log", False)
            )
    return params


def _objective(
    trial: optuna.Trial,
    X: "pd.DataFrame",
    y: np.ndarray,
    search_space: dict,
    cv_folds: int,
    scale_pos_weight: float,
    num_cols: list[str],
    cat_cols: list[str],
) -> float:
    params = _suggest_params(trial, search_space)

    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    auc_scores: list[float] = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]  # DataFrame slicing preserva column names
        y_tr, y_val = y[train_idx], y[val_idx]

        preprocessor = build_preprocessor(num_cols, cat_cols)
        X_tr_t = preprocessor.fit_transform(X_tr)
        X_val_t = preprocessor.transform(X_val)

        model = xgb.XGBClassifier(
            **params,
            scale_pos_weight=scale_pos_weight,
            objective="binary:logistic",
            eval_metric="auc",
            early_stopping_rounds=30,
            use_label_encoder=False,
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        )
        model.fit(X_tr_t, y_tr, eval_set=[(X_val_t, y_val)], verbose=False)

        y_pred = model.predict_proba(X_val_t)[:, 1]
        auc = roc_auc_score(y_val, y_pred)
        auc_scores.append(auc)

        trial.report(float(np.mean(auc_scores)), fold)
        if trial.should_prune():
            raise optuna.TrialPruned()

    return float(np.mean(auc_scores))


def run_study(
    X: "pd.DataFrame",
    y: np.ndarray,
    search_space: dict,
    n_trials: int,
    cv_folds: int,
    timeout: int,
    num_cols: list[str],
    cat_cols: list[str],
    study_name: str = "ec-omnicanal-hpo",
) -> tuple[optuna.Study, dict]:
    n_neg = (y == 0).sum()
    n_pos = (y == 1).sum()
    scale_pos_weight = float(n_neg / n_pos)

    study = optuna.create_study(
        study_name=study_name,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=5),
    )

    study.optimize(
        lambda trial: _objective(
            trial, X, y, search_space, cv_folds, scale_pos_weight, num_cols, cat_cols
        ),
        n_trials=n_trials,
        timeout=timeout,
        show_progress_bar=True,
    )

    best = study.best_trial
    logger.success(
        f"HPO completo | best_trial={best.number} | AUC-CV={best.value:.4f} | "
        f"params={best.params}"
    )
    return study, best.params
