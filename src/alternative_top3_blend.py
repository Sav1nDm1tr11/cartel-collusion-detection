from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, average_precision_score, roc_auc_score

from alternative_experiments import (
    load_notebook_namespace,
    no_target_encoding_columns,
)


def fast_blend(
    y: np.ndarray,
    names: list[str],
    oof_list: list[np.ndarray],
    test_list: list[np.ndarray],
    step: float = 0.05,
) -> tuple[str, np.ndarray, np.ndarray, dict]:
    units = int(round(1.0 / step))
    best = None
    for a in range(units + 1):
        for b in range(units - a + 1):
            weights = np.array([a, b, units - a - b], dtype=float) / units
            probs = sum(w * p for w, p in zip(weights, oof_list))
            threshold_table, best_row = threshold_metrics_fast(y, probs)
            threshold = float(best_row["threshold"])
            pred = (probs >= threshold).astype(int)
            f1 = float(f1_score(y, pred, zero_division=0))
            if best is None or f1 > best["f1"]:
                best = {
                    "f1": f1,
                    "threshold": threshold,
                    "weights": weights,
                    "positive_rate": float(pred.mean()),
                }
    assert best is not None
    oof = sum(w * p for w, p in zip(best["weights"], oof_list))
    test = sum(w * p for w, p in zip(best["weights"], test_list))
    pred = (oof >= best["threshold"]).astype(int)
    best.update(
        {
            "components": names,
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y, oof)),
            "pr_auc": float(average_precision_score(y, oof)),
        }
    )
    return "alt_top3_fast_blend", oof, test, best


def threshold_metrics_fast(y: np.ndarray, probabilities: np.ndarray):
    # Reuse the notebook implementation through a light local copy would be
    # slower to import repeatedly; this keeps the blend loop cheap.
    y_array = np.asarray(y, dtype=int)
    probability_array = np.asarray(probabilities, dtype=float)
    order = np.argsort(probability_array, kind="mergesort")
    sorted_probabilities = probability_array[order]
    sorted_targets = y_array[order]
    positive_prefix = np.concatenate([[0], np.cumsum(sorted_targets, dtype=np.int64)])
    total_positives = int(positive_prefix[-1])
    threshold_values = np.unique(
        np.concatenate(
            [
                np.arange(0.02, 0.981, 0.01),
                np.clip(np.quantile(probability_array, np.linspace(0.01, 0.99, 199)), 0.001, 0.999),
            ]
        )
    )
    first_predicted = np.searchsorted(sorted_probabilities, threshold_values, side="left")
    positive_predictions = len(y_array) - first_predicted
    true_positives = total_positives - positive_prefix[first_predicted]
    false_positives = positive_predictions - true_positives
    false_negatives = total_positives - true_positives
    precision = np.divide(
        true_positives,
        true_positives + false_positives,
        out=np.zeros_like(true_positives, dtype=float),
        where=(true_positives + false_positives) != 0,
    )
    recall = np.divide(
        true_positives,
        true_positives + false_negatives,
        out=np.zeros_like(true_positives, dtype=float),
        where=(true_positives + false_negatives) != 0,
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) != 0,
    )
    table = pd.DataFrame({"threshold": threshold_values, "f1": f1})
    best = table.sort_values(["f1", "threshold"], ascending=[False, True]).iloc[0].to_dict()
    return table, best


def run() -> None:
    root = Path.cwd()
    ns = load_notebook_namespace(root / "final_notebook.ipynb")
    output_dir = root / "outputs" / "alternative_top3_blend"
    output_dir.mkdir(parents=True, exist_ok=True)
    train_raw, test_raw = ns["load_raw_data"](root)
    bundle = ns["build_base_matrices"](train_raw, test_raw)
    y = bundle["y"]
    base_params = ns["BASELINE_LGBM_PARAMS"].copy()
    config_base = ns["ExperimentConfig"](
        name="top3_base",
        params=base_params,
        folds=5,
        bags=1,
        noise_remove=800,
        bag_weight_step=1.0,
    )
    feature_sets = {
        "legacy_noise_800": bundle["legacy_feature_columns"],
        "legacy_no_te_noise_800": [
            column for column in bundle["legacy_feature_columns"]
            if not column.startswith("te_")
        ],
        "extended_no_te_noise_800": no_target_encoding_columns(bundle),
    }
    rows = []
    names = []
    oofs = []
    tests = []
    started = time.perf_counter()
    for name, columns in feature_sets.items():
        print(f"Running {name}", flush=True)
        result = ns["run_cv_experiment"](
            bundle,
            replace(config_base, name=name),
            feature_columns=columns,
        )
        names.append(name)
        oofs.append(result.oof_probabilities)
        tests.append(result.test_probabilities)
        rows.append(
            {
                "candidate": name,
                "feature_count": len(columns),
                **{
                    key: result.metrics.get(key)
                    for key in ["f1", "precision", "recall", "roc_auc", "pr_auc", "threshold", "positive_rate"]
                },
            }
        )
    blend_name, blend_oof, blend_test, blend_metrics = fast_blend(y, names, oofs, tests, step=0.05)
    rows.append(
        {
            "candidate": blend_name,
            "feature_count": np.nan,
            **{key: blend_metrics.get(key) for key in ["f1", "precision", "recall", "roc_auc", "pr_auc", "threshold", "positive_rate"]},
        }
    )
    table = pd.DataFrame(rows).sort_values("f1", ascending=False).reset_index(drop=True)
    table.to_csv(output_dir / "results.csv", index=False, encoding="utf-8-sig")
    pred = (blend_test >= blend_metrics["threshold"]).astype(int)
    pd.DataFrame({"id": np.arange(len(pred)), ns["TARGET_COL"]: pred}).to_csv(
        output_dir / "submission_alt_top3_fast_blend.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame({"row_id": np.arange(len(blend_test)), "p_final": blend_test}).to_csv(
        output_dir / "submission_alt_top3_probabilities.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary = {
        "blend_metrics": {
            **blend_metrics,
            "weights": blend_metrics["weights"].tolist(),
        },
        "elapsed_sec": time.perf_counter() - started,
    }
    ns["write_json"](summary, output_dir / "summary.json")
    print(table.to_string(index=False), flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str), flush=True)


if __name__ == "__main__":
    run()
