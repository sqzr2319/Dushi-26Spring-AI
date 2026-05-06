from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_predActual(y_test: pd.Series, y_test_hat: np.ndarray, save_path: Path | None = None) -> None:
    """Replicate notebook style: overlapped blue/red bars with very large canvas."""
    indices = np.arange(len(y_test_hat))
    wth = 0.6
    plt.figure(figsize=(70, 30))
    true_values = [int(x) for x in y_test.values]
    predicted_values = list(y_test_hat)

    plt.bar(indices, true_values, width=wth, color="b", label="True RUL")
    plt.bar([i for i in indices], predicted_values, width=0.5 * wth, color="r", alpha=0.7, label="Predicted RUL")

    plt.legend(prop={"size": 40})
    plt.tick_params(labelsize=40)

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    plt.show()
    plt.close()


def main() -> None:
    root = Path(__file__).resolve().parent
    data_dir = root / "datasets"
    pred_path = root / "processed" / "tree_forest" / "final_model_test_predictions.csv"

    y_valid = pd.read_csv(data_dir / "RUL.txt", sep=r"\s+", header=None)[0]
    pred_df = pd.read_csv(pred_path)

    # y_lr_valid[x] = mean((RUL_pred - RUL_true) for unit=x) + RUL.txt[x]
    mean_diff = (pred_df["RUL_pred"] - pred_df["RUL_true"]).groupby(pred_df["unit_number"]).mean()
    unit_index = pd.Index(np.arange(1, len(y_valid) + 1), name="unit_number")
    mean_diff = mean_diff.reindex(unit_index)

    if mean_diff.isna().any():
        missing_units = mean_diff[mean_diff.isna()].index.tolist()
        raise ValueError(f"Missing unit(s) in prediction file: {missing_units}")

    y_lr_valid = mean_diff.to_numpy() + y_valid.to_numpy()

    out_dir = root / "processed" / "tree_forest"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save computed 100-point prediction for reproducibility.
    result_df = pd.DataFrame(
        {
            "unit_number": np.arange(1, len(y_valid) + 1),
            "y_valid": y_valid.to_numpy(),
            "y_lr_valid": y_lr_valid,
        }
    )
    result_df.to_csv(out_dir / "y_valid_vs_y_lr_valid.csv", index=False)

    plot_predActual(
        y_test=y_valid,
        y_test_hat=y_lr_valid,
        save_path=out_dir / "final_model_predActual_style.png",
    )

    print("Saved plot:", out_dir / "final_model_predActual_style.png")
    print("Saved values:", out_dir / "y_valid_vs_y_lr_valid.csv")


if __name__ == "__main__":
    main()
