from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from alternative_experiments import load_notebook_namespace


ABSOLUTE_DATE_COLUMNS = {
    "pub_year",
    "pub_month",
    "pub_weekday",
    "pub_hour",
    "pub_days_since_2012",
    "date_pub_quarter",
    "date_pub_is_month_end",
    "date_pub_is_quarter_end",
    "date_pub_weekofyear",
}


def remove_columns(columns: list[str], banned: set[str]) -> list[str]:
    return [column for column in columns if column not in banned]


def run() -> None:
    root = Path.cwd()
    ns = load_notebook_namespace(root / "final_notebook.ipynb")
    output_dir = root / "outputs" / "date_ablation"
    output_dir.mkdir(parents=True, exist_ok=True)
    train_raw, test_raw = ns["load_raw_data"](root)
    bundle = ns["build_base_matrices"](train_raw, test_raw)
    y = bundle["y"]
    base_params = ns["BASELINE_LGBM_PARAMS"].copy()
    base_config = ns["ExperimentConfig"](
        name="date_ablation_base",
        params=base_params,
        folds=5,
        bags=1,
        noise_remove=800,
        bag_weight_step=1.0,
    )
    feature_sets = {
        "legacy_full_dates": bundle["legacy_feature_columns"],
        "legacy_no_absolute_dates": remove_columns(bundle["legacy_feature_columns"], ABSOLUTE_DATE_COLUMNS),
        "legacy_no_dates": [
            column for column in bundle["legacy_feature_columns"]
            if "date" not in column.lower()
            and not column.startswith("pub_")
            and column not in {
                "application_window_hours",
                "selection_delay_hours",
                "protocol_delay_days",
            }
        ],
    }
    rows = []
    candidates = {}
    started = time.perf_counter()
    for name, columns in feature_sets.items():
        print(f"Running {name} with {len(columns)} features", flush=True)
        result = ns["run_cv_experiment"](
            bundle,
            replace(base_config, name=name),
            feature_columns=columns,
        )
        candidates[name] = result
        rows.append(
            {
                "candidate": name,
                "feature_count": len(columns),
                **{
                    key: result.metrics.get(key)
                    for key in ["f1", "precision", "recall", "roc_auc", "pr_auc", "threshold", "positive_rate"]
                },
                "elapsed_sec": result.elapsed_sec,
            }
        )
        pd.DataFrame(rows).sort_values("f1", ascending=False).to_csv(
            output_dir / "results.csv",
            index=False,
            encoding="utf-8-sig",
        )
    table = pd.DataFrame(rows).sort_values("f1", ascending=False).reset_index(drop=True)
    best_name = table.iloc[0]["candidate"]
    best = candidates[best_name]
    pred = (best.test_probabilities >= best.metrics["threshold"]).astype(int)
    pd.DataFrame({"id": np.arange(len(pred)), ns["TARGET_COL"]: pred}).to_csv(
        output_dir / f"submission_{best_name}.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame({"row_id": np.arange(len(best.test_probabilities)), "p_final": best.test_probabilities}).to_csv(
        output_dir / f"probabilities_{best_name}.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary = {
        "best_candidate": best_name,
        "best_metrics": best.metrics,
        "elapsed_sec": time.perf_counter() - started,
    }
    ns["write_json"](summary, output_dir / "summary.json")
    print(table.to_string(index=False), flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str), flush=True)


if __name__ == "__main__":
    run()
