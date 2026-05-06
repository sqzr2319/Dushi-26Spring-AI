from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold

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


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def load_split_data(data_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    train_path = data_dir / "train.txt"
    test_path = data_dir / "test.txt"
    rul_path = data_dir / "RUL.txt"

    train_df = pd.read_csv(train_path, sep=r"\s+", header=None, names=ALL_COLUMNS)
    test_df = pd.read_csv(test_path, sep=r"\s+", header=None, names=ALL_COLUMNS)
    test_rul_offset = pd.read_csv(rul_path, sep=r"\s+", header=None)[0]
    return train_df, test_df, test_rul_offset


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
    model_factory: Callable[[], object],
    n_splits: int = 5,
    random_state: int = 42,
) -> CVResult:
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    train_fold_rmses: List[float] = []
    val_fold_rmses: List[float] = []

    for train_idx, val_idx in kf.split(x):
        x_train_raw = x[train_idx]
        y_train = y[train_idx]
        x_val_raw = x[val_idx]
        y_val = y[val_idx]

        x_train, x_val, _, _ = standardize_train_val(x_train_raw, x_val_raw)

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
    model_factory: Callable[[], object],
) -> Tuple[float, float]:
    x_train, x_test, _, _ = standardize_train_val(x_train_raw, x_test_raw)
    model = model_factory()
    model.fit(x_train, y_train)

    train_pred = model.predict(x_train)
    test_pred = model.predict(x_test)

    return rmse(y_train, train_pred), rmse(y_test, test_pred)


def tune_alpha(
    x: np.ndarray,
    y: np.ndarray,
    model_name: str,
    alphas: List[float],
) -> Tuple[float, CVResult, Dict[float, CVResult]]:
    all_results: Dict[float, CVResult] = {}

    for alpha in alphas:
        if model_name == "lasso":
            result = cross_validate_model(
                x,
                y,
                model_factory=lambda a=alpha: Lasso(alpha=a, max_iter=200000),
            )
        elif model_name == "ridge":
            result = cross_validate_model(
                x,
                y,
                model_factory=lambda a=alpha: Ridge(alpha=a),
            )
        else:
            raise ValueError(f"Unsupported model_name: {model_name}")

        all_results[alpha] = result

    best_alpha = min(all_results, key=lambda a: all_results[a].val_rmse_mean)
    return best_alpha, all_results[best_alpha], all_results


def build_alpha_result_table(name: str, results: Dict[float, CVResult]) -> pd.DataFrame:
    rows = []
    for alpha, result in results.items():
        rows.append(
            {
                "model": name,
                "alpha": alpha,
                "cv_train_rmse": result.train_rmse_mean,
                "cv_val_rmse": result.val_rmse_mean,
            }
        )
    table = pd.DataFrame(rows)
    return table.sort_values(by="cv_val_rmse", ascending=True).reset_index(drop=True)


def main() -> None:
    root = Path(__file__).resolve().parent
    data_dir = root / "datasets"
    output_dir = root / "processed"
    output_dir.mkdir(exist_ok=True)

    train_raw, test_raw, test_rul_offset = load_split_data(data_dir)
    train_df = add_rul_for_train(train_raw)
    test_df = add_rul_for_test(test_raw, test_rul_offset)

    train_df.to_csv(output_dir / "train_with_rul.csv", index=False)
    test_df.to_csv(output_dir / "test_with_rul.csv", index=False)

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

    baseline_cv = cross_validate_model(
        x_train_all,
        y_train_all,
        model_factory=lambda: LinearRegression(),
    )
    baseline_train_rmse, baseline_test_rmse = evaluate_train_test(
        x_train_all,
        y_train_all,
        x_test,
        y_test,
        model_factory=lambda: LinearRegression(),
    )

    alpha_grid = np.logspace(-4, 2, 13).tolist()

    best_lasso_alpha, best_lasso_cv, lasso_all = tune_alpha(
        x_train_all,
        y_train_all,
        model_name="lasso",
        alphas=alpha_grid,
    )
    lasso_train_rmse, lasso_test_rmse = evaluate_train_test(
        x_train_all,
        y_train_all,
        x_test,
        y_test,
        model_factory=lambda: Lasso(alpha=best_lasso_alpha, max_iter=200000),
    )

    best_ridge_alpha, best_ridge_cv, ridge_all = tune_alpha(
        x_train_all,
        y_train_all,
        model_name="ridge",
        alphas=alpha_grid,
    )
    ridge_train_rmse, ridge_test_rmse = evaluate_train_test(
        x_train_all,
        y_train_all,
        x_test,
        y_test,
        model_factory=lambda: Ridge(alpha=best_ridge_alpha),
    )

    summary = pd.DataFrame(
        [
            {
                "model": "LinearRegression",
                "best_alpha": np.nan,
                "cv_train_rmse": baseline_cv.train_rmse_mean,
                "cv_val_rmse": baseline_cv.val_rmse_mean,
                "full_train_rmse": baseline_train_rmse,
                "test_rmse": baseline_test_rmse,
            },
            {
                "model": "Lasso",
                "best_alpha": best_lasso_alpha,
                "cv_train_rmse": best_lasso_cv.train_rmse_mean,
                "cv_val_rmse": best_lasso_cv.val_rmse_mean,
                "full_train_rmse": lasso_train_rmse,
                "test_rmse": lasso_test_rmse,
            },
            {
                "model": "Ridge",
                "best_alpha": best_ridge_alpha,
                "cv_train_rmse": best_ridge_cv.train_rmse_mean,
                "cv_val_rmse": best_ridge_cv.val_rmse_mean,
                "full_train_rmse": ridge_train_rmse,
                "test_rmse": ridge_test_rmse,
            },
        ]
    )

    summary_path = output_dir / "rmse_summary.csv"
    summary.to_csv(summary_path, index=False)

    lasso_table = build_alpha_result_table("Lasso", lasso_all)
    ridge_table = build_alpha_result_table("Ridge", ridge_all)
    lasso_table.to_csv(output_dir / "lasso_alpha_search.csv", index=False)
    ridge_table.to_csv(output_dir / "ridge_alpha_search.csv", index=False)

    print("Model performance (RMSE)")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print()

    print("Top 5 Lasso alphas by validation RMSE")
    print(lasso_table.head(5).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print()

    print("Top 5 Ridge alphas by validation RMSE")
    print(ridge_table.head(5).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print()

    print(f"Saved files under: {output_dir}")


if __name__ == "__main__":
    main()
