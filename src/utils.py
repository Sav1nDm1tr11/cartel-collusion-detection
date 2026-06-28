"""Low-level helpers for the transparent final LightGBM notebook.

Model features, target encoding, LightGBM training, Optuna and final prediction
intentionally stay in ``final_notebook.ipynb``.  This module only contains
mechanical parsing, EDA, plotting and artifact helpers.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score


TARGET_COL = "Картель"
ROW_ID_COL = "row_id"
RANDOM_STATE = 42

DEFAULT_ENTITY_COLUMNS = [
    "Название поставщика",
    "Название победителя",
    "Размещает  закупку",
]

_LEGAL_FORMS = [
    (r"общество с ограниченной ответственностью", "ооо"),
    (r"индивидуальный предприниматель", "ип"),
    (r"акционерное общество", "ао"),
    (r"закрытое ао", "зао"),
    (r"открытое ао", "оао"),
    (r"публичное ао", "пао"),
]


def _normalize_number_string(value: object) -> str:
    text = str(value).strip()
    return text.replace("\u00a0", " ").replace(" ", "").replace("−", "-").replace(",", ".")


def parse_number(value: object) -> float:
    """Parse a numeric value written with Russian or plain decimal separators."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    text = _normalize_number_string(value)
    if text == "" or text.lower() in {"nan", "none", "...", "неуказано"}:
        return np.nan
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    return float(match.group(0)) if match else np.nan


def parse_contract_security(value: object, nmc: object) -> float:
    """Convert a contract-security amount or percentage to an absolute amount."""
    amount_or_percent = parse_number(value)
    if np.isnan(amount_or_percent):
        return np.nan
    nmc_value = parse_number(nmc)
    if "%" in str(value) and not np.isnan(nmc_value):
        return nmc_value * amount_or_percent / 100.0
    return amount_or_percent


def parse_percent_ratio(value: object) -> float:
    """Return percentage-like input as a ratio in the ``0..1`` scale."""
    number = parse_number(value)
    if np.isnan(number):
        return np.nan
    if "%" in str(value) or number > 1.0:
        return number / 100.0
    return number


def normalize_company_name(name: object) -> str | None:
    """Normalize a company name while preserving stable identity information."""
    if not isinstance(name, str) or not name.strip():
        return None
    text = name.lower().replace("«", '"').replace("»", '"').replace("''", '"')
    for pattern, short in _LEGAL_FORMS:
        text = re.sub(pattern, short, text)
    text = re.sub(r"[^\w]+", " ", text).strip()
    return text or None


@dataclass
class ParsedParticipant:
    inn_prefix: str | None
    name: str | None
    bid: float


@dataclass
class LotParticipants:
    participants: list[ParsedParticipant] = field(default_factory=list)

    @property
    def names(self) -> list[str]:
        return [participant.name for participant in self.participants if participant.name]

    @property
    def bids(self) -> list[float]:
        return [participant.bid for participant in self.participants if not math.isnan(participant.bid)]

    @property
    def inn_prefixes(self) -> list[str]:
        return [participant.inn_prefix for participant in self.participants if participant.inn_prefix]


def parse_participant_lines(text: object) -> LotParticipants:
    """Parse ``ИНН-префикс; компания; ставка`` lines from a participant cell."""
    lot = LotParticipants()
    if not isinstance(text, str) or not text.strip():
        return lot
    for line in text.splitlines():
        parts = [part.strip() for part in line.split(";")]
        if len(parts) < 2:
            continue
        inn_match = re.match(r"(\d{4})", parts[0])
        inn_prefix = inn_match.group(1) if inn_match else None
        if len(parts) >= 3:
            name = normalize_company_name(";".join(parts[1:-1]))
            bid = float(parse_number(parts[-1]))
        else:
            name = normalize_company_name(parts[1])
            bid = np.nan
        lot.participants.append(ParsedParticipant(inn_prefix=inn_prefix, name=name, bid=bid))
    return lot


def extract_organizer_id(value: object) -> str | None:
    """Prefer the masked ``ИНН-КПП`` organizer identifier when available."""
    if not isinstance(value, str) or not value.strip():
        return None
    first_line = value.split("\n", 1)[0].strip()
    match = re.match(r"([\d░]+-[\d░]+)", first_line)
    return match.group(1) if match else normalize_company_name(first_line)


def load_raw_data(root: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load bundled contest Excel files."""
    root_path = Path(root)
    train_path = root_path / "Train.xlsx"
    test_path = root_path / "Test.xlsx"
    missing = [str(path) for path in (train_path, test_path) if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing input files: {missing}")
    return pd.read_excel(train_path), pd.read_excel(test_path)


def ensure_output_dirs(root: str | Path) -> dict[str, Path]:
    """Create the deterministic artifact directory tree."""
    root_path = Path(root)
    paths = {
        "root": root_path,
        "plots": root_path / "plots",
        "optuna": root_path / "optuna",
        "metrics": root_path / "metrics",
        "oof": root_path / "oof",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def class_balance_table(train: pd.DataFrame, target_col: str = TARGET_COL) -> pd.DataFrame:
    """Return class counts and shares."""
    result = (
        train[target_col]
        .astype(int)
        .value_counts()
        .sort_index()
        .rename_axis(target_col)
        .reset_index(name="count")
    )
    result["share"] = result["count"] / len(train)
    return result


def missing_values_table(
    train: pd.DataFrame,
    test: pd.DataFrame,
    target_col: str = TARGET_COL,
) -> pd.DataFrame:
    """Compare missing-value shares in raw train and test."""
    rows: list[dict[str, Any]] = []
    for column in train.columns:
        rows.append(
            {
                "column": column,
                "train_missing_share": float(train[column].isna().mean()),
                "test_missing_share": (
                    float(test[column].isna().mean())
                    if column != target_col and column in test.columns
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("train_missing_share", ascending=False).reset_index(drop=True)


def entity_overlap_table(
    train: pd.DataFrame,
    test: pd.DataFrame,
    entity_columns: Iterable[str] = DEFAULT_ENTITY_COLUMNS,
) -> pd.DataFrame:
    """Measure how many unique test entities have appeared in train."""
    rows = []
    for column in entity_columns:
        if column not in train.columns or column not in test.columns:
            continue
        train_values = set(train[column].dropna().astype(str))
        test_values = set(test[column].dropna().astype(str))
        seen = len(train_values & test_values)
        rows.append(
            {
                "entity_column": column,
                "train_unique": len(train_values),
                "test_unique": len(test_values),
                "test_unique_seen_in_train": seen,
                "test_unique_seen_in_train_rate": seen / max(len(test_values), 1),
            }
        )
    return pd.DataFrame(rows)


def price_target_summary(
    train: pd.DataFrame,
    columns: Iterable[str] = ("НМЦ", "Цена договора", "Предложение победителя", "Процент снижения"),
    target_col: str = TARGET_COL,
) -> pd.DataFrame:
    """Create compact per-class summaries for important monetary columns."""
    rows = []
    target = train[target_col].astype(int)
    for column in columns:
        if column not in train.columns:
            continue
        values = pd.to_numeric(train[column], errors="coerce")
        for target_value, group in values.groupby(target):
            rows.append(
                {
                    "feature": column,
                    target_col: int(target_value),
                    "count": int(group.notna().sum()),
                    "missing_share": float(group.isna().mean()),
                    "median": float(group.median()) if group.notna().any() else np.nan,
                    "mean": float(group.mean()) if group.notna().any() else np.nan,
                }
            )
    return pd.DataFrame(rows)


def category_target_summary(
    train: pd.DataFrame,
    column: str,
    target_col: str = TARGET_COL,
    top_n: int = 15,
) -> pd.DataFrame:
    """Summarize volume and target rate for frequent categorical values."""
    if column not in train.columns:
        return pd.DataFrame(columns=[column, "count", "cartel_rate"])
    categories = train[column].fillna("missing").astype(str)
    top_values = categories.value_counts().head(top_n).index
    result = (
        train.assign(_category=categories)
        .loc[lambda frame: frame["_category"].isin(top_values)]
        .groupby("_category")[target_col]
        .agg(count="count", cartel_rate="mean")
        .reset_index()
        .rename(columns={"_category": column})
        .sort_values("count", ascending=False)
    )
    return result


def participants_summary(
    participant_counts: pd.Series,
    target: pd.Series,
) -> pd.DataFrame:
    """Aggregate target rate by a compact participant-count bucket."""
    buckets = pd.cut(
        participant_counts,
        bins=[-1, 0, 1, 2, 3, 5, 10, np.inf],
        labels=["0", "1", "2", "3", "4-5", "6-10", "10+"],
    )
    return (
        pd.DataFrame({"participants_bucket": buckets, TARGET_COL: target.astype(int)})
        .groupby("participants_bucket", observed=False)[TARGET_COL]
        .agg(count="count", cartel_rate="mean")
        .reset_index()
    )


def threshold_metrics(
    y_true: np.ndarray | pd.Series,
    probabilities: np.ndarray | pd.Series,
    thresholds: np.ndarray | None = None,
) -> tuple[pd.DataFrame, dict[str, float | int]]:
    """Evaluate classification metrics over thresholds and return the best row.

    F1 ties are resolved by the lower threshold to preserve minority recall.
    Confusion counts are calculated from one sorted probability array instead
    of rescanning every row for every threshold.
    """
    y_array = np.asarray(y_true, dtype=int)
    probability_array = np.asarray(probabilities, dtype=float)
    if y_array.shape != probability_array.shape:
        raise ValueError("y_true and probabilities must have the same shape")
    if y_array.ndim != 1:
        raise ValueError("y_true and probabilities must be one-dimensional")
    if len(y_array) == 0:
        raise ValueError("y_true and probabilities must not be empty")
    if not np.isfinite(probability_array).all():
        raise ValueError("probabilities must contain only finite values")

    order = np.argsort(probability_array, kind="mergesort")
    sorted_probabilities = probability_array[order]
    sorted_targets = y_array[order]
    positive_prefix = np.concatenate([[0], np.cumsum(sorted_targets, dtype=np.int64)])
    total_positives = int(positive_prefix[-1])

    def calculate(threshold_values: np.ndarray) -> pd.DataFrame:
        threshold_values = np.unique(np.asarray(threshold_values, dtype=float))
        threshold_values.sort()
        first_predicted = np.searchsorted(
            sorted_probabilities,
            threshold_values,
            side="left",
        )
        positive_predictions = len(y_array) - first_predicted
        true_positives = total_positives - positive_prefix[first_predicted]
        false_positives = positive_predictions - true_positives
        false_negatives = total_positives - true_positives

        precision_denominator = true_positives + false_positives
        recall_denominator = true_positives + false_negatives
        precision = np.divide(
            true_positives,
            precision_denominator,
            out=np.zeros_like(true_positives, dtype=float),
            where=precision_denominator != 0,
        )
        recall = np.divide(
            true_positives,
            recall_denominator,
            out=np.zeros_like(true_positives, dtype=float),
            where=recall_denominator != 0,
        )
        f1_denominator = precision + recall
        f1 = np.divide(
            2.0 * precision * recall,
            f1_denominator,
            out=np.zeros_like(precision),
            where=f1_denominator != 0,
        )
        return pd.DataFrame(
            {
                "threshold": threshold_values,
                "f1": f1,
                "precision": precision,
                "recall": recall,
                "positive_predictions": positive_predictions.astype(int),
                "positive_rate": positive_predictions / len(y_array),
            }
        )

    if thresholds is None:
        quantiles = np.quantile(probability_array, np.linspace(0.01, 0.99, 199))
        coarse_thresholds = np.unique(
            np.concatenate(
                [
                    np.arange(0.02, 0.981, 0.01),
                    np.clip(quantiles, 0.001, 0.999),
                ]
            )
        )
        coarse_table = calculate(coarse_thresholds)
        coarse_best = float(
            coarse_table.sort_values(
                ["f1", "threshold"],
                ascending=[False, True],
            ).iloc[0]["threshold"]
        )
        local_thresholds = np.arange(
            max(0.001, coarse_best - 0.05),
            min(0.999, coarse_best + 0.0501),
            0.001,
        )
        threshold_values = np.unique(
            np.concatenate([coarse_thresholds, local_thresholds])
        )
    else:
        threshold_values = np.asarray(thresholds, dtype=float)

    table = calculate(threshold_values)
    best = table.sort_values(["f1", "threshold"], ascending=[False, True]).iloc[0].to_dict()
    return table, best


def save_figure(fig: Any, output_path: str | Path, dpi: int = 160) -> Path:
    """Save a Matplotlib figure with consistent presentation defaults."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path


def _json_default(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def write_json(data: dict[str, Any], output_path: str | Path) -> Path:
    """Write UTF-8 JSON that accepts common NumPy and Path values."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )
    return path


def validate_submission(path: str | Path, expected_rows: int) -> dict[str, Any]:
    """Validate the contest schema and binary predictions."""
    submission_path = Path(path)
    submission = pd.read_csv(submission_path)
    if submission.columns.tolist() != ["id", TARGET_COL]:
        raise AssertionError(f"Unexpected submission columns: {submission.columns.tolist()}")
    if len(submission) != expected_rows:
        raise AssertionError(f"Expected {expected_rows} rows, got {len(submission)}")
    unique_targets = set(submission[TARGET_COL].dropna().unique().tolist())
    if not unique_targets <= {0, 1}:
        raise AssertionError(f"Submission target must be binary, got {sorted(unique_targets)}")
    if submission["id"].duplicated().any():
        raise AssertionError("Submission id values must be unique")
    return {
        "path": str(submission_path),
        "rows": int(len(submission)),
        "positive_predictions": int(submission[TARGET_COL].sum()),
        "positive_rate": float(submission[TARGET_COL].mean()),
    }
