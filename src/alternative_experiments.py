from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd


def load_notebook_namespace(notebook_path: Path) -> dict:
    nb = json.loads(notebook_path.read_text(encoding="utf-8"))
    namespace: dict = {"__name__": "__main__"}
    code_cells = [cell for cell in nb["cells"] if cell.get("cell_type") == "code"]
    # Cells 1-10 contain imports, feature builders, CV helpers and diagnostics.
    # Checkpoint cells that launch the long notebook run start after that.
    for cell in code_cells[:10]:
        exec(compile("".join(cell.get("source", [])), str(notebook_path), "exec"), namespace)
    return namespace


def structural_columns(bundle: dict) -> list[str]:
    historical_tokens = (
        "supplier_lot_count",
        "winner_lot_count",
        "organizer_lot_count",
        "org_supplier_pair_count",
        "participant_lot_count",
        "cobid_pair_count",
        "cobid_exclusivity",
        "winner_win_rate",
        "part_win_rate",
        "cold_",
        "group_",
        "te_",
    )
    columns = []
    for column in bundle["extended_feature_columns"]:
        if column.startswith("cat_"):
            columns.append(column)
            continue
        if column.startswith("coal_"):
            columns.append(column)
            continue
        if any(token in column for token in historical_tokens):
            continue
        columns.append(column)
    return columns


def no_target_encoding_columns(bundle: dict) -> list[str]:
    return [
        column for column in bundle["extended_feature_columns"]
        if not column.startswith("te_")
    ]


def conservative_legacy_columns(bundle: dict) -> list[str]:
    return [
        column for column in bundle["legacy_feature_columns"]
        if not column.startswith("te_")
        and "win_rate" not in column
        and "cobid_exclusivity" not in column
    ]


def run() -> None:
    root = Path.cwd()
    ns = load_notebook_namespace(root / "final_notebook.ipynb")
    output_dir = root / "outputs" / "alternative_experiments"
    output_dir.mkdir(parents=True, exist_ok=True)

    train_raw, test_raw = ns["load_raw_data"](root)
    bundle = ns["build_base_matrices"](train_raw, test_raw)
    y = bundle["y"]

    baseline_params = ns["BASELINE_LGBM_PARAMS"].copy()
    config_base = ns["ExperimentConfig"](
        name="alt_base",
        params=baseline_params,
        folds=5,
        bags=1,
        noise_remove=0,
        bag_weight_step=1.0,
        early_stopping_rounds=0,
    )

    feature_sets = {
        "legacy": bundle["legacy_feature_columns"],
        "legacy_no_te": [
            column for column in bundle["legacy_feature_columns"]
            if not column.startswith("te_")
        ],
        "conservative_legacy": conservative_legacy_columns(bundle),
        "structure_only": structural_columns(bundle),
        "extended_no_te": no_target_encoding_columns(bundle),
    }

    candidates: dict[str, object] = {}
    rows = []
    started = time.perf_counter()
    for feature_name, columns in feature_sets.items():
        for noise_remove in (0, 400, 800):
            name = f"{feature_name}_noise_{noise_remove}"
            print(f"Running {name} with {len(columns)} features", flush=True)
            config = replace(
                config_base,
                name=name,
                noise_remove=noise_remove,
            )
            result = ns["run_cv_experiment"](bundle, config, feature_columns=columns)
            candidates[name] = result
            rows.append(
                {
                    "candidate": name,
                    "feature_set": feature_name,
                    "feature_count": len(columns),
                    "noise_remove": noise_remove,
                    **{
                        key: result.metrics.get(key)
                        for key in [
                            "f1",
                            "precision",
                            "recall",
                            "roc_auc",
                            "pr_auc",
                            "threshold",
                            "positive_rate",
                        ]
                    },
                    "elapsed_sec": result.elapsed_sec,
                }
            )
            pd.DataFrame(rows).sort_values("f1", ascending=False).to_csv(
                output_dir / "screening_results.csv",
                index=False,
                encoding="utf-8-sig",
            )

    screening = pd.DataFrame(rows).sort_values("f1", ascending=False).reset_index(drop=True)
    print(screening.to_string(index=False), flush=True)

    # Blend only the top few candidates to avoid over-searching.
    top_names = screening["candidate"].head(5).tolist()
    blend_pool = {name: candidates[name] for name in top_names}
    blend = ns["create_blend_result"]("alt_top5_blend", blend_pool, y, step=0.05)
    candidates["alt_top5_blend"] = blend

    final_rows = rows + [
        {
            "candidate": "alt_top5_blend",
            "feature_set": "blend",
            "feature_count": np.nan,
            "noise_remove": np.nan,
            **{
                key: blend.metrics.get(key)
                for key in [
                    "f1",
                    "precision",
                    "recall",
                    "roc_auc",
                    "pr_auc",
                    "threshold",
                    "positive_rate",
                ]
            },
            "elapsed_sec": blend.elapsed_sec,
        }
    ]
    final_table = pd.DataFrame(final_rows).sort_values("f1", ascending=False).reset_index(drop=True)
    final_table.to_csv(output_dir / "final_results.csv", index=False, encoding="utf-8-sig")

    best_name = final_table.iloc[0]["candidate"]
    best = candidates[best_name]
    probabilities = pd.DataFrame(
        {
            "row_id": np.arange(len(best.test_probabilities)),
            "p_final": best.test_probabilities,
        }
    )
    probabilities.to_csv(output_dir / "best_submission_probabilities.csv", index=False, encoding="utf-8-sig")
    prediction = (best.test_probabilities >= best.metrics["threshold"]).astype(int)
    submission = pd.DataFrame({"id": np.arange(len(prediction)), ns["TARGET_COL"]: prediction})
    submission.to_csv(output_dir / "best_submission.csv", index=False, encoding="utf-8-sig")

    summary = {
        "best_candidate": best_name,
        "best_metrics": best.metrics,
        "top_names_for_blend": top_names,
        "elapsed_sec": time.perf_counter() - started,
        "output_dir": str(output_dir),
    }
    ns["write_json"](summary, output_dir / "summary.json")
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str), flush=True)


if __name__ == "__main__":
    run()
