from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeRegressor

INDEX_COLUMNS = ["unit_number", "time_cycles"]
SETTING_COLUMNS = ["setting_1", "setting_2", "setting_3"]
SENSOR_COLUMNS = [f"s_{i}" for i in range(1, 22)]
ALL_COLUMNS = INDEX_COLUMNS + SETTING_COLUMNS + SENSOR_COLUMNS

DROP_SENSOR_COLUMNS = {"s_1", "s_5", "s_6", "s_10", "s_16", "s_18", "s_19"}
FEATURE_COLUMNS = [col for col in SENSOR_COLUMNS if col not in DROP_SENSOR_COLUMNS]

if len(FEATURE_COLUMNS) != 14:
    raise ValueError(f"Expected 14 feature columns, got {len(FEATURE_COLUMNS)}")


@dataclass
class CVResult:
    train_rmse_mean: float
    val_rmse_mean: float
    train_rmse_folds: List[float]
    val_rmse_folds: List[float]


@dataclass
class GridSearchResult:
    best_params: Dict[str, Any]
    best_cv: CVResult
    result_table: pd.DataFrame


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def add_rul_for_train(train_df: pd.DataFrame) -> pd.DataFrame:
    train_df = train_df.copy()
    max_cycles = train_df.groupby("unit_number")["time_cycles"].transform("max")
    train_df["RUL"] = max_cycles - train_df["time_cycles"]
    return train_df


def add_rul_for_test(test_df: pd.DataFrame, test_rul_offset: pd.Series) -> pd.DataFrame:
    test_df = test_df.copy()
    max_cycles = test_df.groupby("unit_number")["time_cycles"].transform("max")
    base_rul = max_cycles - test_df["time_cycles"]

    rul_map = pd.Series(test_rul_offset.values, index=np.arange(1, len(test_rul_offset) + 1))
    unit_offset = test_df["unit_number"].map(rul_map)

    if unit_offset.isna().any():
        missing_units = test_df.loc[unit_offset.isna(), "unit_number"].unique().tolist()
        raise ValueError(f"Missing RUL offset for units: {missing_units}")

    test_df["RUL"] = base_rul + unit_offset
    return test_df


def load_or_create_preprocessed_data(root: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    processed_dir = root / "processed"
    processed_dir.mkdir(exist_ok=True)

    train_processed_path = processed_dir / "train_with_rul.csv"
    test_processed_path = processed_dir / "test_with_rul.csv"

    if train_processed_path.exists() and test_processed_path.exists():
        train_df = pd.read_csv(train_processed_path)
        test_df = pd.read_csv(test_processed_path)
        return train_df, test_df

    data_dir = root / "datasets"
    train_raw = pd.read_csv(data_dir / "train.txt", sep=r"\s+", header=None, names=ALL_COLUMNS)
    test_raw = pd.read_csv(data_dir / "test.txt", sep=r"\s+", header=None, names=ALL_COLUMNS)
    test_rul_offset = pd.read_csv(data_dir / "RUL.txt", sep=r"\s+", header=None)[0]

    train_df = add_rul_for_train(train_raw)
    test_df = add_rul_for_test(test_raw, test_rul_offset)

    train_df.to_csv(train_processed_path, index=False)
    test_df.to_csv(test_processed_path, index=False)
    return train_df, test_df


def standardize_train_val(
    x_train: np.ndarray, x_val: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0, ddof=0)
    std = np.where(std == 0.0, 1.0, std)
    return (x_train - mean) / std, (x_val - mean) / std, mean, std


def cross_validate_model(
    x: np.ndarray,
    y: np.ndarray,
    model_factory: Callable[[], Any],
    n_splits: int = 5,
    random_state: int = 42,
    normalize: bool = True,
) -> CVResult:
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    train_fold_rmses: List[float] = []
    val_fold_rmses: List[float] = []

    for train_idx, val_idx in kf.split(x):
        x_train_raw = x[train_idx]
        y_train = y[train_idx]
        x_val_raw = x[val_idx]
        y_val = y[val_idx]

        if normalize:
            x_train, x_val, _, _ = standardize_train_val(x_train_raw, x_val_raw)
        else:
            x_train, x_val = x_train_raw, x_val_raw

        model = model_factory()
        model.fit(x_train, y_train)

        train_pred = model.predict(x_train)
        val_pred = model.predict(x_val)

        train_fold_rmses.append(rmse(y_train, train_pred))
        val_fold_rmses.append(rmse(y_val, val_pred))

    return CVResult(
        train_rmse_mean=float(np.mean(train_fold_rmses)),
        val_rmse_mean=float(np.mean(val_fold_rmses)),
        train_rmse_folds=train_fold_rmses,
        val_rmse_folds=val_fold_rmses,
    )


def evaluate_train_test(
    x_train_raw: np.ndarray,
    y_train: np.ndarray,
    x_test_raw: np.ndarray,
    y_test: np.ndarray,
    model_factory: Callable[[], Any],
    normalize: bool = True,
) -> Tuple[float, float]:
    if normalize:
        x_train, x_test, _, _ = standardize_train_val(x_train_raw, x_test_raw)
    else:
        x_train, x_test = x_train_raw, x_test_raw

    model = model_factory()
    model.fit(x_train, y_train)

    train_pred = model.predict(x_train)
    test_pred = model.predict(x_test)

    return rmse(y_train, train_pred), rmse(y_test, test_pred)


def expand_grid(param_grid: Dict[str, Iterable[Any]]) -> List[Dict[str, Any]]:
    keys = list(param_grid.keys())
    values = [list(param_grid[k]) for k in keys]
    return [dict(zip(keys, combo)) for combo in product(*values)]


def grid_search_cv(
    x: np.ndarray,
    y: np.ndarray,
    param_list: List[Dict[str, Any]],
    model_builder: Callable[[Dict[str, Any]], Any],
    normalize: bool = True,
) -> GridSearchResult:
    rows: List[Dict[str, Any]] = []
    best_params: Dict[str, Any] | None = None
    best_cv: CVResult | None = None

    for params in param_list:
        result = cross_validate_model(
            x,
            y,
            model_factory=lambda p=params: model_builder(p),
            normalize=normalize,
        )
        row = {**params, "cv_train_rmse": result.train_rmse_mean, "cv_val_rmse": result.val_rmse_mean}
        rows.append(row)

        if best_cv is None or result.val_rmse_mean < best_cv.val_rmse_mean:
            best_params = dict(params)
            best_cv = result

    if best_params is None or best_cv is None:
        raise ValueError("Grid search received empty parameter list")

    table = pd.DataFrame(rows).sort_values(by="cv_val_rmse", ascending=True).reset_index(drop=True)
    return GridSearchResult(best_params=best_params, best_cv=best_cv, result_table=table)


def format_params(params: Dict[str, Any]) -> str:
    return ", ".join([f"{k}={v}" for k, v in params.items()])


def main() -> None:
    root = Path(__file__).resolve().parent
    result_dir = root / "processed" / "tree_forest"
    result_dir.mkdir(parents=True, exist_ok=True)

    train_df, test_df = load_or_create_preprocessed_data(root)

    x_train_all = train_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y_train_all = train_df["RUL"].to_numpy(dtype=np.float64)
    x_test = test_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y_test = test_df["RUL"].to_numpy(dtype=np.float64)

    print("Data summary")
    print(f"train rows: {len(train_df)}")
    print(f"test rows: {len(test_df)}")
    print(f"feature count: {len(FEATURE_COLUMNS)}")
    print(f"features: {FEATURE_COLUMNS}")
    print()

    no_pruning_params = {
        "max_depth": None,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "ccp_alpha": 0.0,
    }
    no_pruning_cv = cross_validate_model(
        x_train_all,
        y_train_all,
        model_factory=lambda: DecisionTreeRegressor(random_state=42, **no_pruning_params),
        normalize=True,
    )
    no_pruning_train_rmse, no_pruning_test_rmse = evaluate_train_test(
        x_train_all,
        y_train_all,
        x_test,
        y_test,
        model_factory=lambda: DecisionTreeRegressor(random_state=42, **no_pruning_params),
        normalize=True,
    )

    pre_pruning_grid = expand_grid(
        {
            "max_depth": [5, 8, 12, 16, 24, None],
            "min_samples_split": [2, 5, 10, 20],
            "min_samples_leaf": [1, 2, 4, 8],
        }
    )
    pre_pruning_search = grid_search_cv(
        x_train_all,
        y_train_all,
        param_list=pre_pruning_grid,
        model_builder=lambda p: DecisionTreeRegressor(random_state=42, ccp_alpha=0.0, **p),
        normalize=True,
    )
    best_pre_pruning_train_rmse, best_pre_pruning_test_rmse = evaluate_train_test(
        x_train_all,
        y_train_all,
        x_test,
        y_test,
        model_factory=lambda p=pre_pruning_search.best_params: DecisionTreeRegressor(
            random_state=42,
            ccp_alpha=0.0,
            **p,
        ),
        normalize=True,
    )

    post_pruning_alpha_grid = [0.0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]
    post_pruning_search = grid_search_cv(
        x_train_all,
        y_train_all,
        param_list=[{"ccp_alpha": alpha} for alpha in post_pruning_alpha_grid],
        model_builder=lambda p: DecisionTreeRegressor(
            random_state=42,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            ccp_alpha=p["ccp_alpha"],
        ),
        normalize=True,
    )
    best_post_pruning_train_rmse, best_post_pruning_test_rmse = evaluate_train_test(
        x_train_all,
        y_train_all,
        x_test,
        y_test,
        model_factory=lambda p=post_pruning_search.best_params: DecisionTreeRegressor(
            random_state=42,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            ccp_alpha=p["ccp_alpha"],
        ),
        normalize=True,
    )

    decision_tree_summary = pd.DataFrame(
        [
            {
                "regime": "no_pruning",
                "params": format_params(no_pruning_params),
                "cv_train_rmse": no_pruning_cv.train_rmse_mean,
                "cv_val_rmse": no_pruning_cv.val_rmse_mean,
                "full_train_rmse": no_pruning_train_rmse,
                "test_rmse": no_pruning_test_rmse,
            },
            {
                "regime": "pre_pruning_best",
                "params": format_params({**pre_pruning_search.best_params, "ccp_alpha": 0.0}),
                "cv_train_rmse": pre_pruning_search.best_cv.train_rmse_mean,
                "cv_val_rmse": pre_pruning_search.best_cv.val_rmse_mean,
                "full_train_rmse": best_pre_pruning_train_rmse,
                "test_rmse": best_pre_pruning_test_rmse,
            },
            {
                "regime": "post_pruning_best",
                "params": format_params(
                    {
                        "max_depth": None,
                        "min_samples_split": 2,
                        "min_samples_leaf": 1,
                        **post_pruning_search.best_params,
                    }
                ),
                "cv_train_rmse": post_pruning_search.best_cv.train_rmse_mean,
                "cv_val_rmse": post_pruning_search.best_cv.val_rmse_mean,
                "full_train_rmse": best_post_pruning_train_rmse,
                "test_rmse": best_post_pruning_test_rmse,
            },
        ]
    )

    random_forest_grid = expand_grid(
        {
            "n_estimators": [50, 100, 200, 300],
            "max_features": ["sqrt", "log2", 0.5, 1.0],
        }
    )
    random_forest_search = grid_search_cv(
        x_train_all,
        y_train_all,
        param_list=random_forest_grid,
        model_builder=lambda p: RandomForestRegressor(random_state=42, n_jobs=-1, **p),
        normalize=True,
    )

    random_forest_train_rmse, random_forest_test_rmse = evaluate_train_test(
        x_train_all,
        y_train_all,
        x_test,
        y_test,
        model_factory=lambda p=random_forest_search.best_params: RandomForestRegressor(
            random_state=42,
            n_jobs=-1,
            **p,
        ),
        normalize=True,
    )

    random_forest_summary = pd.DataFrame(
        [
            {
                "model": "random_forest_best",
                "params": format_params(random_forest_search.best_params),
                "cv_train_rmse": random_forest_search.best_cv.train_rmse_mean,
                "cv_val_rmse": random_forest_search.best_cv.val_rmse_mean,
                "full_train_rmse": random_forest_train_rmse,
                "test_rmse": random_forest_test_rmse,
            }
        ]
    )

    random_forest_result_table = random_forest_search.result_table.copy()
    random_forest_result_table["max_features_label"] = random_forest_result_table["max_features"].astype(str)
    effect_n_estimators = (
        random_forest_result_table.groupby("n_estimators", as_index=False)["cv_val_rmse"].mean().sort_values("n_estimators")
    )
    effect_max_features = (
        random_forest_result_table.groupby("max_features_label", as_index=False)["cv_val_rmse"].mean()
        .sort_values("cv_val_rmse")
        .reset_index(drop=True)
    )

    rf_heatmap_table = random_forest_result_table.pivot_table(
        index="n_estimators",
        columns="max_features_label",
        values="cv_val_rmse",
        aggfunc="mean",
    )

    decision_tree_summary.to_csv(result_dir / "decision_tree_summary.csv", index=False)
    pre_pruning_search.result_table.to_csv(result_dir / "decision_tree_pre_pruning_search.csv", index=False)
    post_pruning_search.result_table.to_csv(result_dir / "decision_tree_post_pruning_search.csv", index=False)

    random_forest_summary.to_csv(result_dir / "random_forest_summary.csv", index=False)
    random_forest_result_table.to_csv(result_dir / "random_forest_grid_search.csv", index=False)
    effect_n_estimators.to_csv(result_dir / "random_forest_effect_n_estimators.csv", index=False)
    effect_max_features.to_csv(result_dir / "random_forest_effect_max_features.csv", index=False)
    rf_heatmap_table.to_csv(result_dir / "random_forest_val_rmse_heatmap.csv")

    print("Decision Tree performance (RMSE)")
    print(decision_tree_summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print()

    print("Top 8 pre-pruning settings by validation RMSE")
    print(pre_pruning_search.result_table.head(8).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print()

    print("Post-pruning alpha results")
    print(post_pruning_search.result_table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print()

    print("Random Forest best model (RMSE)")
    print(random_forest_summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print()

    print("Random Forest: average validation RMSE by n_estimators")
    print(effect_n_estimators.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print()

    print("Random Forest: average validation RMSE by max_features")
    print(effect_max_features.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print()

    print("Saved files under:")
    print(result_dir)


if __name__ == "__main__":
    main()
