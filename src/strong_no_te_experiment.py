from __future__ import annotations

import json
import math
import os
import time
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from alternative_experiments import load_notebook_namespace


def _numeric_col(df: pd.DataFrame, name: str) -> pd.Series:
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce")
    return pd.Series(np.nan, index=df.index, dtype=float)


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator / denominator.replace(0, np.nan)


def _stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {
            "min": np.nan,
            "max": np.nan,
            "mean": np.nan,
            "std": np.nan,
            "median": np.nan,
            "q25": np.nan,
            "q75": np.nan,
        }
    arr = np.asarray(values, dtype=float)
    return {
        "min": float(np.nanmin(arr)),
        "max": float(np.nanmax(arr)),
        "mean": float(np.nanmean(arr)),
        "std": float(np.nanstd(arr)),
        "median": float(np.nanmedian(arr)),
        "q25": float(np.nanquantile(arr, 0.25)),
        "q75": float(np.nanquantile(arr, 0.75)),
    }


def _count_stats(values: list[int | float]) -> dict[str, float]:
    if not values:
        return {
            "max": np.nan,
            "top2": np.nan,
            "top3": np.nan,
            "mean": np.nan,
            "std": np.nan,
            "q75": np.nan,
            "known_share": np.nan,
            "new_share": np.nan,
            "repeat2_share": np.nan,
            "repeat5_share": np.nan,
            "log_mean": np.nan,
        }
    arr = np.asarray(values, dtype=float)
    sorted_arr = np.sort(arr)[::-1]
    return {
        "max": float(sorted_arr[0]),
        "top2": float(sorted_arr[1]) if len(sorted_arr) > 1 else np.nan,
        "top3": float(sorted_arr[2]) if len(sorted_arr) > 2 else np.nan,
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "q75": float(np.quantile(arr, 0.75)),
        "known_share": float(np.mean(arr > 0)),
        "new_share": float(np.mean(arr == 0)),
        "repeat2_share": float(np.mean(arr >= 2)),
        "repeat5_share": float(np.mean(arr >= 5)),
        "log_mean": float(np.log1p(arr).mean()),
    }


def _as_signature(items: list[str]) -> tuple[str, ...] | None:
    normalized = sorted({item for item in items if isinstance(item, str) and item})
    return tuple(normalized) if normalized else None


def _value_counts(values: pd.Series) -> dict[Any, int]:
    return values.dropna().value_counts().to_dict()


def _list_counts(values: pd.Series) -> dict[Any, int]:
    counts: dict[Any, int] = {}
    for items in values:
        for item in items:
            counts[item] = counts.get(item, 0) + 1
    return counts


def _list_pair_counts(keys: pd.Series, values: pd.Series) -> dict[str, int]:
    counts: dict[str, int] = {}
    for key, items in zip(keys, values):
        if not isinstance(key, str):
            continue
        for item in items:
            counts[f"{key}||{item}"] = counts.get(f"{key}||{item}", 0) + 1
    return counts


def _combo_counts(frames: list[pd.DataFrame], columns: list[str]) -> dict[str, int]:
    parts = []
    for frame in frames:
        if not all(column in frame.columns for column in columns):
            continue
        parts.append(
            frame[columns]
            .fillna("__missing__")
            .astype(str)
            .agg("||".join, axis=1)
        )
    if not parts:
        return {}
    return pd.concat(parts).value_counts().to_dict()


def _combo_key(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    if not all(column in frame.columns for column in columns):
        return pd.Series("__missing__", index=frame.index)
    return frame[columns].fillna("__missing__").astype(str).agg("||".join, axis=1)


def _round_share(values: np.ndarray, unit: float) -> float:
    if len(values) == 0:
        return np.nan
    scaled = values / unit
    return float(np.mean(np.isclose(scaled, np.round(scaled), atol=1e-8)))


def _bid_features_for_lot(lot: Any, nmc: float, winner: str | None, supplier: str | None) -> dict[str, float]:
    participants = getattr(lot, "participants", [])
    bids_by_name: dict[str, float] = {}
    bids = []
    for participant in participants:
        bid = float(getattr(participant, "bid", np.nan))
        name = getattr(participant, "name", None)
        if math.isnan(bid):
            continue
        bids.append(bid)
        if isinstance(name, str):
            bids_by_name[name] = min(bids_by_name.get(name, bid), bid)

    if not bids:
        return {
            "nte_bid_valid_count": 0.0,
            "nte_bid_unique_count": np.nan,
            "nte_bid_gap_min_to_nmc": np.nan,
            "nte_bid_gap_mean_to_nmc": np.nan,
        }

    arr = np.sort(np.asarray(bids, dtype=float))
    finite_nmc = float(nmc) if not math.isnan(float(nmc)) and float(nmc) > 0 else np.nan
    denom = finite_nmc if not math.isnan(finite_nmc) else max(float(arr[0]), 1.0)
    gaps = np.diff(arr)
    rel_gaps = gaps / denom if len(gaps) else np.asarray([], dtype=float)
    gap_stats = _stats(rel_gaps.tolist())
    bid_min = float(arr[0])
    bid_max = float(arr[-1])
    bid_range = bid_max - bid_min
    result = {
        "nte_bid_valid_count": float(len(arr)),
        "nte_bid_unique_count": float(len(np.unique(arr))),
        "nte_bid_unique_share": float(len(np.unique(arr)) / len(arr)),
        "nte_bid_duplicate_share": float(1.0 - len(np.unique(arr)) / len(arr)),
        "nte_bid_gap_min_to_nmc": gap_stats["min"],
        "nte_bid_gap_max_to_nmc": gap_stats["max"],
        "nte_bid_gap_mean_to_nmc": gap_stats["mean"],
        "nte_bid_gap_std_to_nmc": gap_stats["std"],
        "nte_bid_gap_median_to_nmc": gap_stats["median"],
        "nte_bid_gap_q25_to_nmc": gap_stats["q25"],
        "nte_bid_gap_q75_to_nmc": gap_stats["q75"],
        "nte_bid_gap_cv": gap_stats["std"] / gap_stats["mean"] if gap_stats["mean"] and not math.isnan(gap_stats["mean"]) else np.nan,
        "nte_bid_range_to_nmc": bid_range / denom,
        "nte_bid_second_to_min_ratio": float(arr[1] / bid_min) if len(arr) > 1 and bid_min else np.nan,
        "nte_bid_third_to_min_ratio": float(arr[2] / bid_min) if len(arr) > 2 and bid_min else np.nan,
        "nte_bid_top3_span_to_nmc": float((arr[2] - arr[0]) / denom) if len(arr) > 2 else np.nan,
        "nte_bid_top4_span_to_nmc": float((arr[3] - arr[0]) / denom) if len(arr) > 3 else np.nan,
        "nte_bid_second_gap_share_of_range": float((arr[1] - arr[0]) / bid_range) if len(arr) > 1 and bid_range > 0 else np.nan,
        "nte_bid_round_100_share": _round_share(arr, 100.0),
        "nte_bid_round_1000_share": _round_share(arr, 1000.0),
        "nte_bid_round_10000_share": _round_share(arr, 10000.0),
    }
    if not math.isnan(finite_nmc):
        ratios = arr / finite_nmc
        result.update(
            {
                "nte_bid_to_nmc_mean": float(ratios.mean()),
                "nte_bid_to_nmc_std": float(ratios.std()),
                "nte_bid_to_nmc_q25": float(np.quantile(ratios, 0.25)),
                "nte_bid_to_nmc_q75": float(np.quantile(ratios, 0.75)),
                "nte_bid_near_nmc_1pct_share": float(np.mean(ratios >= 0.99)),
                "nte_bid_near_nmc_2pct_share": float(np.mean(ratios >= 0.98)),
                "nte_bid_near_nmc_5pct_share": float(np.mean(ratios >= 0.95)),
                "nte_bid_near_nmc_10pct_share": float(np.mean(ratios >= 0.90)),
                "nte_weak_competition_low_discount": float(len(arr) <= 3 and bid_min / finite_nmc >= 0.97),
                "nte_aggressive_discount_flag": float(bid_min / finite_nmc <= 0.70),
            }
        )
    for tolerance in (0.001, 0.005, 0.01, 0.02, 0.05):
        result[f"nte_bid_close_to_min_{str(tolerance).replace('.', 'p')}_share"] = float(
            np.mean(arr <= bid_min * (1.0 + tolerance))
        )

    for prefix, name in (("winner", winner), ("supplier", supplier)):
        bid = bids_by_name.get(name) if isinstance(name, str) else None
        if bid is None:
            result[f"nte_{prefix}_bid_rank"] = np.nan
            result[f"nte_{prefix}_bid_percentile"] = np.nan
            result[f"nte_{prefix}_bid_gap_to_min_to_nmc"] = np.nan
            result[f"nte_{prefix}_bid_to_lot_min"] = np.nan
            continue
        rank = int(np.searchsorted(arr, bid, side="left")) + 1
        result[f"nte_{prefix}_bid_rank"] = float(rank)
        result[f"nte_{prefix}_bid_percentile"] = float((rank - 1) / max(len(arr) - 1, 1))
        result[f"nte_{prefix}_bid_gap_to_min_to_nmc"] = float((bid - bid_min) / denom)
        result[f"nte_{prefix}_bid_to_lot_min"] = float(bid / bid_min) if bid_min else np.nan
    return result


def build_bid_features(df: pd.DataFrame, parsed: pd.Series, entities: Any) -> pd.DataFrame:
    nmc = _numeric_col(df, "НМЦ")
    rows = [
        _bid_features_for_lot(lot, float(n), winner, supplier)
        for lot, n, winner, supplier in zip(parsed, nmc, entities.winner, entities.supplier)
    ]
    return pd.DataFrame(rows, index=df.index)


def _pair_exclusivity(pair: tuple[str, str], pair_counts: dict[Any, int], participant_counts: dict[Any, int]) -> float:
    together = pair_counts.get(pair, 0)
    denominator = min(participant_counts.get(pair[0], 0), participant_counts.get(pair[1], 0))
    if together < 2 or denominator <= 0:
        return np.nan
    return float(together / denominator)


def build_group_features(train_entities: Any, test_entities: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
    all_names = pd.concat([train_entities.participant_names, test_entities.participant_names])
    all_pairs = pd.concat([train_entities.participant_pairs, test_entities.participant_pairs])
    train_group_signature = train_entities.participant_names.map(_as_signature)
    test_group_signature = test_entities.participant_names.map(_as_signature)
    all_group_signature = pd.concat([train_group_signature, test_group_signature])

    participant_counts_all = _list_counts(all_names)
    participant_counts_train = _list_counts(train_entities.participant_names)
    pair_counts_all = _list_counts(all_pairs)
    pair_counts_train = _list_counts(train_entities.participant_pairs)
    group_counts_all = _value_counts(all_group_signature)
    group_counts_train = _value_counts(train_group_signature)
    org_participant_counts_train = _list_pair_counts(train_entities.organizer, train_entities.participant_names)
    org_participant_counts_all = _list_pair_counts(
        pd.concat([train_entities.organizer, test_entities.organizer]),
        all_names,
    )
    org_supplier_counts_all = _value_counts(
        pd.concat([
            train_entities.organizer.fillna("?").astype(str) + "||" + train_entities.supplier.fillna("?").astype(str),
            test_entities.organizer.fillna("?").astype(str) + "||" + test_entities.supplier.fillna("?").astype(str),
        ])
    )
    organizer_counts_all = _value_counts(pd.concat([train_entities.organizer, test_entities.organizer]))
    supplier_counts_all = _value_counts(pd.concat([train_entities.supplier, test_entities.supplier]))
    winner_counts_all = _value_counts(pd.concat([train_entities.winner, test_entities.winner]))

    def _frame(entities: Any, group_signature: pd.Series) -> pd.DataFrame:
        out = pd.DataFrame(index=entities.supplier.index)
        total_pairs = entities.participant_pairs.map(len).replace(0, np.nan).astype(float)
        out["nte_group_signature_count_all"] = group_signature.map(group_counts_all).fillna(0).astype(float)
        out["nte_group_signature_count_train"] = group_signature.map(group_counts_train).fillna(0).astype(float)
        out["nte_group_signature_is_new_train"] = (out["nte_group_signature_count_train"] == 0).astype(float)
        out["nte_group_signature_log_count_all"] = np.log1p(out["nte_group_signature_count_all"])
        out["nte_group_signature_log_count_train"] = np.log1p(out["nte_group_signature_count_train"])

        pair_train_lists = entities.participant_pairs.map(lambda pairs: [pair_counts_train.get(pair, 0) for pair in pairs])
        pair_all_lists = entities.participant_pairs.map(lambda pairs: [pair_counts_all.get(pair, 0) for pair in pairs])
        for prefix, lists in (("train", pair_train_lists), ("all", pair_all_lists)):
            stats = lists.map(_count_stats)
            for key in ("max", "top2", "top3", "mean", "std", "q75", "known_share", "new_share", "repeat2_share", "repeat5_share", "log_mean"):
                out[f"nte_pair_{prefix}_{key}"] = stats.map(lambda item, k=key: item[k])
        out["nte_pair_train_repeated_count"] = pair_train_lists.map(lambda values: float(sum(value >= 2 for value in values)) if values else np.nan)
        out["nte_pair_train_strong_count"] = pair_train_lists.map(lambda values: float(sum(value >= 5 for value in values)) if values else np.nan)
        out["nte_pair_train_repeated_density"] = out["nte_pair_train_repeated_count"] / total_pairs
        out["nte_pair_train_strong_density"] = out["nte_pair_train_strong_count"] / total_pairs

        exclusivity_lists = entities.participant_pairs.map(
            lambda pairs: [
                value for value in (
                    _pair_exclusivity(pair, pair_counts_all, participant_counts_all) for pair in pairs
                )
                if not math.isnan(value)
            ]
        )
        exclusivity_stats = exclusivity_lists.map(_stats)
        out["nte_pair_exclusivity_mean"] = exclusivity_stats.map(lambda item: item["mean"])
        out["nte_pair_exclusivity_std"] = exclusivity_stats.map(lambda item: item["std"])
        out["nte_pair_exclusivity_q75"] = exclusivity_stats.map(lambda item: item["q75"])
        out["nte_pair_exclusivity_closed_share"] = exclusivity_lists.map(
            lambda values: float(np.mean(np.asarray(values) >= 0.8)) if values else np.nan
        )

        participant_all_lists = entities.participant_names.map(lambda names: [participant_counts_all.get(name, 0) for name in names])
        participant_train_lists = entities.participant_names.map(lambda names: [participant_counts_train.get(name, 0) for name in names])
        for prefix, lists in (("participant_all", participant_all_lists), ("participant_train", participant_train_lists)):
            stats = lists.map(_count_stats)
            out[f"nte_{prefix}_std"] = stats.map(lambda item: item["std"])
            out[f"nte_{prefix}_q75"] = stats.map(lambda item: item["q75"])
            out[f"nte_{prefix}_top2"] = stats.map(lambda item: item["top2"])
            out[f"nte_{prefix}_repeat2_share"] = stats.map(lambda item: item["repeat2_share"])

        def _hhi(values: list[int]) -> float:
            if not values:
                return np.nan
            arr = np.asarray(values, dtype=float)
            total = arr.sum()
            if total <= 0:
                return np.nan
            shares = arr / total
            return float(np.sum(shares * shares))

        out["nte_participant_all_count_hhi"] = participant_all_lists.map(_hhi)
        org_part_train_lists = [
            [org_participant_counts_train.get(f"{org}||{name}", 0) for name in names]
            if isinstance(org, str) else []
            for org, names in zip(entities.organizer, entities.participant_names)
        ]
        org_part_all_lists = [
            [org_participant_counts_all.get(f"{org}||{name}", 0) for name in names]
            if isinstance(org, str) else []
            for org, names in zip(entities.organizer, entities.participant_names)
        ]
        for prefix, lists in (("org_part_train", org_part_train_lists), ("org_part_all", org_part_all_lists)):
            stats = pd.Series(lists, index=out.index).map(_count_stats)
            out[f"nte_{prefix}_top2"] = stats.map(lambda item: item["top2"])
            out[f"nte_{prefix}_std"] = stats.map(lambda item: item["std"])
            out[f"nte_{prefix}_repeat2_share"] = stats.map(lambda item: item["repeat2_share"])
            out[f"nte_{prefix}_repeat5_share"] = stats.map(lambda item: item["repeat5_share"])

        org_supplier_key = entities.organizer.fillna("?").astype(str) + "||" + entities.supplier.fillna("?").astype(str)
        out["nte_org_supplier_count_all"] = org_supplier_key.map(org_supplier_counts_all).fillna(0).astype(float)
        out["nte_org_supplier_to_org_count"] = out["nte_org_supplier_count_all"] / entities.organizer.map(organizer_counts_all).replace(0, np.nan).astype(float)
        out["nte_supplier_to_org_count_ratio"] = entities.supplier.map(supplier_counts_all).astype(float) / entities.organizer.map(organizer_counts_all).replace(0, np.nan).astype(float)
        out["nte_winner_to_org_count_ratio"] = entities.winner.map(winner_counts_all).astype(float) / entities.organizer.map(organizer_counts_all).replace(0, np.nan).astype(float)
        return out

    return _frame(train_entities, train_group_signature), _frame(test_entities, test_group_signature)


def build_combo_frequency_features(
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    train_entities: Any,
    test_entities: Any,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_aug = train_raw.copy()
    test_aug = test_raw.copy()
    for frame, entities in ((train_aug, train_entities), (test_aug, test_entities)):
        frame["__supplier_norm"] = entities.supplier
        frame["__winner_norm"] = entities.winner
        frame["__organizer_norm"] = entities.organizer

    specs = {
        "nte_combo_region_method_count": ["Регион", "Способ отбора"],
        "nte_combo_region_trade_count": ["Регион", "Тип торгов"],
        "nte_combo_etp_method_count": ["ЭТП", "Способ отбора"],
        "nte_combo_stage_method_count": ["Этап отбора", "Способ отбора"],
        "nte_combo_org_method_count": ["__organizer_norm", "Способ отбора"],
        "nte_combo_org_region_count": ["__organizer_norm", "Регион"],
        "nte_combo_supplier_region_count": ["__supplier_norm", "Регион"],
        "nte_combo_winner_region_count": ["__winner_norm", "Регион"],
        "nte_combo_org_winner_count": ["__organizer_norm", "__winner_norm"],
    }
    train_out = pd.DataFrame(index=train_raw.index)
    test_out = pd.DataFrame(index=test_raw.index)
    for feature, columns in specs.items():
        counts = _combo_counts([train_aug, test_aug], columns)
        train_values = _combo_key(train_aug, columns).map(counts).fillna(0).astype(float)
        test_values = _combo_key(test_aug, columns).map(counts).fillna(0).astype(float)
        train_out[feature] = train_values
        test_out[feature] = test_values
        train_out[f"{feature}_log1p"] = np.log1p(train_values)
        test_out[f"{feature}_log1p"] = np.log1p(test_values)
    return train_out, test_out


def build_strong_no_te_bundle(ns: dict[str, Any], train_raw: pd.DataFrame, test_raw: pd.DataFrame) -> dict[str, Any]:
    bundle = ns["build_base_matrices"](train_raw, test_raw)
    base_extended_no_te = [
        column for column in bundle["extended_feature_columns"]
        if not column.startswith("te_")
    ]
    train_entities = bundle["train_entities"]
    test_entities = bundle["test_entities"]
    _, train_parsed = ns["extract_entities"](bundle["train_raw"])
    _, test_parsed = ns["extract_entities"](bundle["test_raw"])

    train_bid = build_bid_features(bundle["train_raw"], train_parsed, train_entities)
    test_bid = build_bid_features(bundle["test_raw"], test_parsed, test_entities)
    train_group, test_group = build_group_features(train_entities, test_entities)
    train_combo, test_combo = build_combo_frequency_features(
        bundle["train_raw"],
        bundle["test_raw"],
        train_entities,
        test_entities,
    )

    extra_train = pd.concat([train_bid, train_group, train_combo], axis=1).add_prefix("strong_")
    extra_test = pd.concat([test_bid, test_group, test_combo], axis=1).add_prefix("strong_")
    bundle["train_static"] = pd.concat([bundle["train_static"], extra_train], axis=1)
    bundle["test_static"] = pd.concat([bundle["test_static"], extra_test], axis=1)
    bundle["strong_no_te_columns"] = [column for column in bundle["train_static"].columns if column.startswith("strong_")]
    bundle["strong_no_te_feature_columns"] = [
        column for column in bundle["train_static"].columns
        if not column.startswith("te_")
    ]
    bundle["base_extended_no_te_feature_columns"] = base_extended_no_te
    bundle["extended_feature_columns"] = list(bundle["train_static"].columns) + ns["TE_FEATURE_COLUMNS"]
    bundle["feature_families"]["strong_no_te"] = bundle["strong_no_te_columns"]
    return bundle


def _without_target_encoding(columns: list[str]) -> list[str]:
    return [column for column in columns if not column.startswith("te_")]


def _write_submission_candidates(
    ns: dict[str, Any],
    output_dir: Path,
    probabilities: np.ndarray,
    threshold: float,
    top_k_values: list[int],
) -> None:
    candidate_dir = output_dir / "submission_candidates"
    candidate_dir.mkdir(parents=True, exist_ok=True)
    threshold_prediction = (probabilities >= threshold).astype(int)
    pd.DataFrame({"id": np.arange(len(probabilities)), ns["TARGET_COL"]: threshold_prediction}).to_csv(
        candidate_dir / "submission_no_te_oof_threshold.csv",
        index=False,
        encoding="utf-8-sig",
    )
    order = np.argsort(-probabilities, kind="mergesort")
    for top_k in top_k_values:
        prediction = np.zeros(len(probabilities), dtype=int)
        prediction[order[: min(top_k, len(order))]] = 1
        pd.DataFrame({"id": np.arange(len(probabilities)), ns["TARGET_COL"]: prediction}).to_csv(
            candidate_dir / f"submission_no_te_top_{top_k}.csv",
            index=False,
            encoding="utf-8-sig",
        )


def run() -> None:
    root = Path.cwd()
    ns = load_notebook_namespace(root / "final_notebook.ipynb")
    output_dir = root / "outputs" / "strong_no_te"
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    smoke = os.getenv("STRONG_NO_TE_SMOKE", "0") == "1"
    full = os.getenv("STRONG_NO_TE_FULL", "0") == "1"
    train_raw, test_raw = ns["load_raw_data"](root)
    bundle = build_strong_no_te_bundle(ns, train_raw, test_raw)
    y = bundle["y"]

    base_params = ns["BASELINE_LGBM_PARAMS"].copy()
    if smoke:
        base_params.update(
            {
                "n_estimators": 40,
                "learning_rate": 0.08,
                "num_leaves": 15,
                "max_depth": 5,
                "min_child_samples": 10,
                "scale_pos_weight": 4.0,
            }
        )
    tuned_params = base_params.copy()
    tuned_params.update(
        {
            "n_estimators": 1500 if not smoke else 60,
            "learning_rate": 0.026,
            "num_leaves": 96,
            "max_depth": 8,
            "min_child_samples": 45,
            "subsample": 0.90,
            "colsample_bytree": 0.88,
            "reg_alpha": 0.003,
            "reg_lambda": 0.75,
            "min_split_gain": 0.08,
            "scale_pos_weight": 18.0,
        }
    )

    folds = 2 if smoke else 5
    bags = 1 if not full or smoke else 2
    noise_remove = 0 if smoke else 800
    config_base = ns["ExperimentConfig"](
        name="strong_no_te_base",
        params=base_params,
        folds=folds,
        bags=bags,
        noise_remove=noise_remove,
        bag_weight_step=1.0 if bags == 1 else 0.10,
        early_stopping_rounds=0 if smoke else 75,
    )

    legacy_no_te = _without_target_encoding(bundle["legacy_feature_columns"])
    extended_no_te = bundle["base_extended_no_te_feature_columns"]
    strong_no_te = bundle["strong_no_te_feature_columns"]
    structure_heavy = [
        column for column in strong_no_te
        if column.startswith("strong_")
        or column.startswith("cat_")
        or column.startswith("date_")
        or column.startswith("cold_")
        or column.startswith("group_")
        or column.startswith("coal_")
        or "bid_" in column
        or "participant" in column
        or "cobid" in column
        or "pair_" in column
    ]

    planned = [
        ("legacy_no_te_noise_800", legacy_no_te, base_params),
        ("extended_no_te_noise_800", extended_no_te, base_params),
        ("strong_no_te_all_noise_800", strong_no_te, base_params),
        ("strong_no_te_structure_heavy_noise_800", structure_heavy, base_params),
        ("strong_no_te_tuned_noise_800", strong_no_te, tuned_params),
    ]
    if smoke:
        planned = planned[:2] + planned[2:3]

    rows: list[dict[str, Any]] = []
    candidates: dict[str, Any] = {}
    for name, columns, params in planned:
        print(f"Running {name}: {len(columns)} features", flush=True)
        config = replace(
            config_base,
            name=name,
            params=params,
        )
        result = ns["run_cv_experiment"](bundle, config, feature_columns=columns)
        candidates[name] = result
        rows.append(
            {
                "candidate": name,
                "feature_count": len(columns),
                "no_target_encoding": not any(column.startswith("te_") for column in columns),
                **{
                    key: result.metrics.get(key)
                    for key in ["f1", "precision", "recall", "roc_auc", "pr_auc", "threshold", "positive_rate", "best_iteration"]
                },
                "elapsed_sec": result.elapsed_sec,
            }
        )
        pd.DataFrame(rows).sort_values("f1", ascending=False).to_csv(
            output_dir / "results_partial.csv",
            index=False,
            encoding="utf-8-sig",
        )

    strongest = candidates["strong_no_te_all_noise_800"]
    ranked_features = strongest.feature_importance["feature"].tolist()
    top_sizes = [size for size in (220, 180, 140, 100) if size < len(ranked_features)]
    if smoke:
        top_sizes = [min(20, len(ranked_features))]
    for size in top_sizes:
        columns = [column for column in ranked_features[:size] if not column.startswith("te_")]
        name = f"strong_no_te_top_{size}_noise_800"
        print(f"Running {name}: {len(columns)} features", flush=True)
        result = ns["run_cv_experiment"](
            bundle,
            replace(config_base, name=name),
            feature_columns=columns,
        )
        candidates[name] = result
        rows.append(
            {
                "candidate": name,
                "feature_count": len(columns),
                "no_target_encoding": True,
                **{
                    key: result.metrics.get(key)
                    for key in ["f1", "precision", "recall", "roc_auc", "pr_auc", "threshold", "positive_rate", "best_iteration"]
                },
                "elapsed_sec": result.elapsed_sec,
            }
        )
        pd.DataFrame(rows).sort_values("f1", ascending=False).to_csv(
            output_dir / "results_partial.csv",
            index=False,
            encoding="utf-8-sig",
        )

    top_names = (
        pd.DataFrame(rows)
        .sort_values("f1", ascending=False)
        ["candidate"]
        .head(4 if not smoke else 2)
        .tolist()
    )
    if len(top_names) >= 2:
        blend = ns["create_blend_result"](
            "strong_no_te_blend",
            {name: candidates[name] for name in top_names},
            y,
            step=1.0 if smoke else 0.05,
        )
        candidates["strong_no_te_blend"] = blend
        rows.append(
            {
                "candidate": "strong_no_te_blend",
                "feature_count": np.nan,
                "no_target_encoding": True,
                "components": json.dumps(top_names, ensure_ascii=False),
                **{
                    key: blend.metrics.get(key)
                    for key in ["f1", "precision", "recall", "roc_auc", "pr_auc", "threshold", "positive_rate", "best_iteration"]
                },
                "elapsed_sec": blend.elapsed_sec,
            }
        )

    results = pd.DataFrame(rows).sort_values("f1", ascending=False).reset_index(drop=True)
    results.to_csv(output_dir / "results.csv", index=False, encoding="utf-8-sig")

    best_name = str(results.iloc[0]["candidate"])
    best = candidates[best_name]
    pd.DataFrame(
        {
            "row_id": np.arange(len(y)),
            ns["TARGET_COL"]: y,
            "p_no_te": best.oof_probabilities,
            "pred_no_te": (best.oof_probabilities >= best.metrics["threshold"]).astype(int),
        }
    ).to_csv(output_dir / "oof_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(
        {
            "row_id": np.arange(len(best.test_probabilities)),
            "p_no_te": best.test_probabilities,
        }
    ).to_csv(output_dir / "submission_probabilities.csv", index=False, encoding="utf-8-sig")
    prediction = (best.test_probabilities >= best.metrics["threshold"]).astype(int)
    submission_path = output_dir / "submission_no_te.csv"
    pd.DataFrame({"id": np.arange(len(prediction)), ns["TARGET_COL"]: prediction}).to_csv(
        submission_path,
        index=False,
        encoding="utf-8-sig",
    )
    best.feature_importance.to_csv(output_dir / "feature_importance.csv", index=False, encoding="utf-8-sig")
    best.fold_metrics.to_csv(output_dir / "fold_metrics.csv", index=False, encoding="utf-8-sig")
    best.threshold_table.to_csv(output_dir / "threshold_metrics.csv", index=False, encoding="utf-8-sig")
    _write_submission_candidates(
        ns,
        output_dir,
        best.test_probabilities,
        float(best.metrics["threshold"]),
        top_k_values=[480, 500, 506, 520, 540],
    )

    validation = ns["validate_submission"](submission_path, expected_rows=len(test_raw))
    summary = {
        "architecture_version": "strong_no_te_v1",
        "best_candidate": best_name,
        "best_metrics": best.metrics,
        "best_submission": validation,
        "top_blend_components": top_names,
        "strong_feature_count": len(bundle["strong_no_te_columns"]),
        "total_no_te_feature_count": len(strong_no_te),
        "candidate_results": results.to_dict(orient="records"),
        "elapsed_sec": time.perf_counter() - started,
        "smoke": smoke,
        "full": full,
        "output_dir": str(output_dir),
    }
    ns["write_json"](summary, output_dir / "summary.json")
    print(results.to_string(index=False), flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str), flush=True)


if __name__ == "__main__":
    run()
