import argparse
import json
from datetime import datetime

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMRegressor
from scipy.stats import loguniform, randint, uniform
from sklearn.cluster import KMeans
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src import config as C

PARAM_SPACES = {
    "RandomForest": {
        "regressor__model__n_estimators": randint(200, 600),
        "regressor__model__max_depth": [None, 6, 10, 16],
        "regressor__model__min_samples_leaf": randint(1, 8),
        "regressor__model__max_features": ["sqrt", 0.5, 0.8, 1.0],
    },
    "XGBoost": {
        "regressor__model__n_estimators": randint(200, 700),
        "regressor__model__learning_rate": loguniform(0.02, 0.2),
        "regressor__model__max_depth": randint(2, 8),
        "regressor__model__subsample": uniform(0.6, 0.4),
        "regressor__model__colsample_bytree": uniform(0.5, 0.5),
        "regressor__model__min_child_weight": randint(1, 8),
        "regressor__model__reg_lambda": loguniform(0.1, 10),
    },
    "LightGBM": {
        "regressor__model__n_estimators": randint(200, 700),
        "regressor__model__learning_rate": loguniform(0.02, 0.2),
        "regressor__model__num_leaves": randint(8, 64),
        "regressor__model__min_child_samples": randint(5, 30),
        "regressor__model__subsample": uniform(0.6, 0.4),
        "regressor__model__colsample_bytree": uniform(0.5, 0.5),
        "regressor__model__reg_lambda": loguniform(0.1, 10),
    },
}


def make_estimator(name):
    seed = C.RANDOM_STATE
    if name == "RandomForest":
        return RandomForestRegressor(n_jobs=-1, random_state=seed)
    if name == "XGBoost":
        return XGBRegressor(tree_method="hist", n_jobs=-1, random_state=seed, verbosity=0)
    if name == "LightGBM":
        return LGBMRegressor(subsample_freq=1, n_jobs=-1, random_state=seed, verbose=-1)
    raise ValueError(f"Unknown model: {name}")


def wrap(name):
    pipeline = Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", make_estimator(name))])
    return TransformedTargetRegressor(regressor=pipeline, func=np.log1p, inverse_func=np.expm1)


def spatial_blocks(x, y, n_blocks):
    coords = np.column_stack([x, y])
    return KMeans(n_clusters=n_blocks, n_init=10, random_state=C.RANDOM_STATE).fit_predict(coords)


def make_search(name, n_iter, cv):
    return RandomizedSearchCV(
        wrap(name), PARAM_SPACES[name], n_iter=n_iter, cv=cv,
        scoring="neg_root_mean_squared_error", random_state=C.RANDOM_STATE,
        refit=True, n_jobs=1, error_score="raise",
    )


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def spatial_cv_evaluate(name, X, y, groups, n_iter):
    oof = np.full(len(y), np.nan)
    fold_r2, fold_rmse = [], []
    for train, test in GroupKFold(C.CV_FOLDS).split(X, y, groups):
        search = make_search(name, n_iter, GroupKFold(C.INNER_FOLDS))
        search.fit(X.iloc[train], y.iloc[train], groups=groups[train])
        pred = search.predict(X.iloc[test])
        oof[test] = pred
        fold_r2.append(r2_score(y.iloc[test], pred))
        fold_rmse.append(rmse(y.iloc[test], pred))
    return oof, {
        "model": name,
        "r2_mean": float(np.mean(fold_r2)),
        "r2_std": float(np.std(fold_r2)),
        "rmse_tl_m2_mean": float(np.mean(fold_rmse)),
        "rmse_tl_m2_std": float(np.std(fold_rmse)),
        "r2_oof": float(r2_score(y, oof)),
        "rmse_tl_m2_oof": rmse(y, oof),
        "mae_tl_m2_oof": float(mean_absolute_error(y, oof)),
    }


def shap_outputs(model, X):
    imputer = model.regressor_.named_steps["imputer"]
    estimator = model.regressor_.named_steps["model"]
    transformed = pd.DataFrame(imputer.transform(X), columns=X.columns)
    values = shap.TreeExplainer(estimator).shap_values(transformed)
    shap.summary_plot(values, transformed, show=False, max_display=20)
    fig = plt.gcf()
    plt.xlabel("SHAP value (impact on log1p unit price)")
    plt.title("SHAP summary - " + C.PROJECT_TITLE, fontsize=9)
    fig.text(0.5, 0.002, f"{C.SUPERVISOR} | {'; '.join(C.GROUP_MEMBERS)}", ha="center", fontsize=5.5)
    fig.savefig(C.SHAP_PNG, dpi=200, bbox_inches="tight")
    plt.close(fig)
    importance = pd.DataFrame({"feature": X.columns, "mean_abs_shap": np.abs(values).mean(axis=0)})
    importance.sort_values("mean_abs_shap", ascending=False).to_csv(C.SHAP_IMPORTANCE, index=False)


def read_metadata():
    if C.MODEL_METADATA.exists():
        return json.loads(C.MODEL_METADATA.read_text(encoding="utf-8"))
    return None


def append_history(row):
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame([row])
    if C.MODEL_HISTORY.exists():
        frame = pd.concat([pd.read_csv(C.MODEL_HISTORY), frame], ignore_index=True)
    frame.to_csv(C.MODEL_HISTORY, index=False)


def save_versioned(model, metadata, promote):
    C.VERSIONS_DIR.mkdir(parents=True, exist_ok=True)
    version = metadata["version"]
    joblib.dump(model, C.VERSIONS_DIR / f"{version}.joblib")
    (C.VERSIONS_DIR / f"{version}.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    if promote:
        joblib.dump(model, C.BEST_MODEL)
        C.MODEL_METADATA.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    append_history({
        "version": version, "trained_at": metadata["trained_at"], "action": "train",
        "model": metadata["best_model"], "n_samples": metadata["n_samples"],
        "r2": metadata["cv"]["r2_oof"], "rmse_tl_m2": metadata["cv"]["rmse_tl_m2_oof"],
        "mae_tl_m2": metadata["cv"]["mae_tl_m2_oof"], "promoted": bool(promote),
    })


def run_training(frame, n_iter=C.TUNING_ITERS, models=None, promote="always"):
    models = models or C.MODEL_NAMES
    frame = frame.dropna(subset=[C.TARGET, "x", "y"]).reset_index(drop=True)
    if len(frame) < 50:
        raise ValueError("At least 50 valid listings are required for spatial block cross-validation.")
    X, y = frame[C.MODEL_FEATURES], frame[C.TARGET]
    n_blocks = max(C.CV_FOLDS, min(C.CV_BLOCKS, len(frame) // 15))
    groups = spatial_blocks(frame["x"], frame["y"], n_blocks)

    rows, oofs = [], {}
    for name in models:
        oofs[name], metrics = spatial_cv_evaluate(name, X, y, groups, n_iter)
        rows.append(metrics)
    comparison = pd.DataFrame(rows).sort_values("rmse_tl_m2_oof").reset_index(drop=True)
    best_name = comparison.loc[0, "model"]

    final = make_search(best_name, n_iter, GroupKFold(C.CV_FOLDS)).fit(X, y, groups=groups)
    model = final.best_estimator_
    best_params = {k.replace("regressor__model__", ""): (v.item() if hasattr(v, "item") else v) for k, v in final.best_params_.items()}
    comparison["selected"] = comparison["model"] == best_name
    comparison["best_params"] = [json.dumps(best_params) if m == best_name else "" for m in comparison["model"]]

    oof = oofs[best_name]
    ratio = (y / oof).to_numpy()
    cv = comparison.iloc[0].to_dict()
    now = datetime.now()
    metadata = {
        "version": now.strftime("v%Y%m%d_%H%M%S"),
        "trained_at": now.isoformat(timespec="seconds"),
        "best_model": best_name,
        "best_params": best_params,
        "features": C.MODEL_FEATURES,
        "target": C.TARGET,
        "n_samples": int(len(frame)),
        "spatial_cv": {"folds": C.CV_FOLDS, "blocks": int(n_blocks), "method": "KMeans coordinate blocks + GroupKFold, nested tuning"},
        "cv": {k: cv[k] for k in ("r2_mean", "r2_std", "rmse_tl_m2_mean", "rmse_tl_m2_std", "r2_oof", "rmse_tl_m2_oof", "mae_tl_m2_oof")},
        "ratio_q10": float(np.quantile(ratio, 0.10)),
        "ratio_q90": float(np.quantile(ratio, 0.90)),
        "data_hash": str(int(pd.util.hash_pandas_object(frame, index=False).sum())),
        "project": C.PROJECT_TITLE,
        "supervisor": C.SUPERVISOR,
        "group_members": C.GROUP_MEMBERS,
        "disclaimer": C.DISCLAIMER,
    }

    current = read_metadata()
    better = current is None or metadata["cv"]["rmse_tl_m2_oof"] < current["cv"]["rmse_tl_m2_oof"]
    promoted = promote == "always" or (promote == "if_better" and better)

    C.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    if promoted:
        comparison.to_csv(C.MODEL_COMPARISON, index=False)
        pd.DataFrame({"actual_tl_m2": y, "predicted_tl_m2": oof, "model": best_name}).to_csv(C.OOF_PREDICTIONS, index=False)
        shap_outputs(model, X)
    save_versioned(model, metadata, promoted)
    return metadata, comparison, promoted


def main():
    parser = argparse.ArgumentParser(description="Train RF/XGBoost/LightGBM with spatial block CV.")
    parser.add_argument("--n-iter", type=int, default=C.TUNING_ITERS)
    parser.add_argument("--quick", action="store_true", help="4 tuning iterations per model")
    parser.add_argument("--models", nargs="+", default=C.MODEL_NAMES, choices=C.MODEL_NAMES)
    parser.add_argument("--promote", choices=["always", "if_better", "never"], default="always")
    args = parser.parse_args()
    frame = pd.read_csv(C.REGRESSION_DATASET)
    metadata, comparison, promoted = run_training(frame, 4 if args.quick else args.n_iter, args.models, args.promote)
    print(comparison.drop(columns="best_params").to_string(index=False))
    print(f"Best: {metadata['best_model']} ({metadata['version']}), promoted={promoted}")


if __name__ == "__main__":
    main()
