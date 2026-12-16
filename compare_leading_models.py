"""Paired, race-cluster bootstrap comparison of the leading feature sets.

Compares trainer+context, trainer+driver+context, and all features on identical
out-of-time test races. Bootstrap resamples whole races (not individual starts)
to estimate uncertainty in metric differences.
Run: python compare_leading_models.py
Research only; no betting/profitability claims.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path("data/combined_historical_features.csv")
MODEL_DIR = Path("models")
FOLDS = [
    ("2026-06-01", "2026-08-01"),
    ("2026-08-01", "2026-10-01"),
    ("2026-10-01", "2026-12-15"),
]
PREFIXES = {
    "horse": ("prior_",),
    "driver": ("driver_prior_", "track_prior_", "method_prior_", "pair_prior_"),
    "trainer": ("trainer_prior_", "trainer_track_prior_", "horse_pair_prior_", "driver_pair_prior_"),
}
CONTEXT = ["post_position", "distance", "start_method", "track"]
EXCLUDED = {"", "okänd", "struken"}
BOOTSTRAPS = 2000
SEED = 20261216


def load_data():
    df = pd.read_csv(DATA_PATH, dtype={"race_id": "string", "start_number": "string"})
    df["race_date"] = pd.to_datetime(df["race_date"], errors="coerce")
    df["current_result_status"] = df["current_result_status"].fillna("").astype(str).str.lower().str.strip()
    df["current_finish_position"] = pd.to_numeric(df["current_finish_position"], errors="coerce")
    known = ~df["current_result_status"].isin(EXCLUDED)
    no_place = (df["current_result_status"] == "placerad") & df["current_finish_position"].isna()
    df = df[known & ~no_place & df["race_date"].notna()].copy()
    df["target_top3"] = (
        df["current_finish_position"].between(1, 3)
        & (df["current_result_status"] == "placerad")
    ).astype(int)

    groups = {}
    for group, prefixes in PREFIXES.items():
        cols = []
        for col in df.columns:
            if col.startswith(prefixes):
                values = pd.to_numeric(df[col], errors="coerce")
                if values.notna().any():
                    df[col] = values
                    cols.append(col)
        groups[group] = cols
    context = [c for c in CONTEXT if c in df.columns]
    return df, groups, context


def make_model(numeric, categorical):
    prep = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]), numeric),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ])
    return Pipeline([
        ("preprocess", prep),
        ("classifier", LogisticRegression(max_iter=1500, solver="lbfgs")),
    ])


def make_predictions(df, groups, context):
    variants = {
        "trainer_context": groups["trainer"],
        "trainer_driver_context": groups["trainer"] + groups["driver"],
        "full_context": groups["trainer"] + groups["driver"] + groups["horse"],
    }
    frames = []
    for fold_start, fold_end in FOLDS:
        a, b = pd.Timestamp(fold_start), pd.Timestamp(fold_end)
        train = df[df.race_date < a]
        test = df[(df.race_date >= a) & (df.race_date < b)].copy()
        if train.empty or test.empty or train.target_top3.nunique() < 2:
            continue
        for variant, numeric in variants.items():
            features = numeric + context
            model = make_model(numeric, context)
            model.fit(train[features], train.target_top3)
            test[f"p_{variant}"] = model.predict_proba(test[features])[:, 1]
        test["fold_start"] = fold_start
        frames.append(test[[
            "race_date", "race_id", "start_number", "target_top3",
            "current_finish_position", "fold_start",
            "p_trainer_context", "p_trainer_driver_context", "p_full_context",
        ]])
    if not frames:
        raise SystemExit("Kunde inte skapa testprognoser.")
    return pd.concat(frames, ignore_index=True)


def race_metrics(frame, variant):
    pcol = f"p_{variant}"
    race_rows = []
    for race_id, group in frame.groupby("race_id", sort=False):
        g = group.copy()
        g["rank"] = g[pcol].rank(method="first", ascending=False)
        selected = g[g["rank"] <= 3]
        winners = g[g.current_finish_position == 1]
        race_rows.append({
            "race_id": str(race_id),
            "hits": int(selected.target_top3.sum()),
            "selected": int(len(selected)),
            "actual_top3": int(g.target_top3.sum()),
            "winner_top1": int((winners["rank"] == 1).any()),
            "winner_top3": int((winners["rank"] <= 3).any()),
            "brier_sum": float(((g.target_top3 - g[pcol]) ** 2).sum()),
            "logloss_sum": float((-(
                g.target_top3 * np.log(np.clip(g[pcol], 1e-15, 1 - 1e-15))
                + (1 - g.target_top3) * np.log(np.clip(1 - g[pcol], 1e-15, 1 - 1e-15))
            )).sum()),
            "runners": int(len(g)),
        })
    return pd.DataFrame(race_rows).set_index("race_id")


def metric_values(races):
    return {
        "top3_precision": races.hits.sum() / races.selected.sum(),
        "winner_in_top3": races.winner_top3.mean(),
        "winner_top1": races.winner_top1.mean(),
        "brier": races.brier_sum.sum() / races.runners.sum(),
        "log_loss": races.logloss_sum.sum() / races.runners.sum(),
    }


def bootstrap_difference(a, b, metric, rng):
    # Positive difference is favorable for precision/winner rates;
    # reverse sign for losses so positive always favors model A.
    lower_is_better = metric in ("brier", "log_loss")
    diffs = []
    n = len(a)
    for _ in range(BOOTSTRAPS):
        idx = rng.integers(0, n, size=n)
        ra, rb = a.iloc[idx], b.iloc[idx]
        va, vb = metric_values(ra)[metric], metric_values(rb)[metric]
        diffs.append((vb - va) if lower_is_better else (va - vb))
    point_a, point_b = metric_values(a)[metric], metric_values(b)[metric]
    point = (point_b - point_a) if lower_is_better else (point_a - point_b)
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return point, float(lo), float(hi)


def main():
    if not DATA_PATH.exists():
        raise SystemExit(f"Saknar {DATA_PATH}. Kör först merge_historical_features.py")
    df, groups, context = load_data()
    predictions = make_predictions(df, groups, context)
    variants = ["trainer_context", "trainer_driver_context", "full_context"]
    metrics_by_variant = {v: race_metrics(predictions, v) for v in variants}
    common = set.intersection(*(set(x.index) for x in metrics_by_variant.values()))
    if not common:
        raise SystemExit("Modellerna saknar gemensamma testlopp.")
    common = sorted(common)
    metrics_by_variant = {v: metrics_by_variant[v].loc[common] for v in variants}

    summary = []
    for variant in variants:
        vals = metric_values(metrics_by_variant[variant])
        summary.append({"variant": variant, "test_races": len(common), **vals})
    comparisons = []
    rng = np.random.default_rng(SEED)
    for baseline, candidate in [
        ("trainer_context", "trainer_driver_context"),
        ("trainer_context", "full_context"),
        ("trainer_driver_context", "full_context"),
    ]:
        for metric in ("top3_precision", "winner_in_top3", "winner_top1", "brier", "log_loss"):
            point, low, high = bootstrap_difference(
                metrics_by_variant[baseline], metrics_by_variant[candidate], metric, rng
            )
            comparisons.append({
                "baseline": baseline, "candidate": candidate, "metric": metric,
                "difference_favoring_candidate": point,
                "ci95_low": low, "ci95_high": high,
                "interval_excludes_zero": bool(low > 0 or high < 0),
            })

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(MODEL_DIR / "leading_model_predictions.csv", index=False)
    pd.DataFrame(summary).to_csv(MODEL_DIR / "leading_model_summary.csv", index=False)
    pd.DataFrame(comparisons).to_csv(MODEL_DIR / "leading_model_bootstrap.csv", index=False)
    (MODEL_DIR / "leading_model_comparison.json").write_text(
        json.dumps({"summary": summary, "paired_bootstrap": comparisons},
                   ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("=== TRAV-AI: PARAD MODELLJÄMFÖRELSE ===")
    print(f"Gemensamma testlopp: {len(common)}")
    print(pd.DataFrame(summary).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== PARAD BOOTSTRAP, 95 % INTERVALL ===")
    print(pd.DataFrame(comparisons).to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print("\nPositiv skillnad betyder att kandidatmodellen är bättre.")
    print("Sparat: models/leading_model_predictions.csv")
    print("Sparat: models/leading_model_summary.csv")
    print("Sparat: models/leading_model_bootstrap.csv")
    print("Obs: bootstrap mäter osäkerhet över lopp, inte lönsamhet eller datakällornas publiceringstid.")


if __name__ == "__main__":
    main()
