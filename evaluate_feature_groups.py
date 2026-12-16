"""Feature-group ablation across the same expanding-window test folds.

Compares the full model with context-only and models excluding one historical
source family at a time. This identifies whether each family adds predictive
signal beyond the others. Research only.
Run: python evaluate_feature_groups.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path("data/combined_historical_features.csv")
MODEL_DIR = Path("models")
FOLDS = [
    ("2026-06-01", "2026-08-01"),
    ("2026-08-01", "2026-10-01"),
    ("2026-10-01", "2026-12-15"),
]
GROUPS = {
    "horse": ("prior_",),
    "driver": ("driver_prior_", "track_prior_", "method_prior_", "pair_prior_"),
    "trainer": ("trainer_prior_", "trainer_track_prior_", "horse_pair_prior_", "driver_pair_prior_"),
}
CONTEXT = ("post_position", "distance", "start_method", "track")
EXCLUDED = {"", "okänd", "struken"}


def load_data():
    df = pd.read_csv(DATA_PATH, dtype={"race_id": "string", "start_number": "string"})
    df["race_date"] = pd.to_datetime(df["race_date"], errors="coerce")
    df["current_result_status"] = df["current_result_status"].fillna("").astype(str).str.lower().str.strip()
    df["current_finish_position"] = pd.to_numeric(df["current_finish_position"], errors="coerce")
    known = ~df["current_result_status"].isin(EXCLUDED)
    no_place = ((df["current_result_status"] == "placerad")
                & df["current_finish_position"].isna())
    df = df[known & ~no_place & df["race_date"].notna()].copy()
    df["target_top3"] = (
        df["current_finish_position"].between(1, 3)
        & (df["current_result_status"] == "placerad")
    ).astype(int)

    numeric = []
    for col in df.columns:
        if col.startswith(tuple(p for prefixes in GROUPS.values() for p in prefixes)):
            values = pd.to_numeric(df[col], errors="coerce")
            if values.notna().any():
                df[col] = values
                numeric.append(col)
    context = [c for c in CONTEXT if c in df.columns]
    return df, numeric, context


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


def evaluate(df, numeric_all, context, numeric, start, end, variant):
    a, b = pd.Timestamp(start), pd.Timestamp(end)
    train = df[df.race_date < a]
    test = df[(df.race_date >= a) & (df.race_date < b)]
    if not len(numeric) and not context:
        return None
    if train.empty or test.empty or train.target_top3.nunique() < 2 or test.target_top3.nunique() < 2:
        return None
    model = make_model(numeric, context)
    cols = numeric + context
    model.fit(train[cols], train.target_top3)
    p = model.predict_proba(test[cols])[:, 1]
    y = test.target_top3.to_numpy()
    naive = np.full(len(test), train.target_top3.mean())

    rank = test[["race_id", "target_top3", "current_finish_position"]].copy()
    rank["p"] = p
    rank["rank"] = rank.groupby("race_id").p.rank(method="first", ascending=False)
    hits = selected = 0
    winner_ranks = []
    for _, g in rank.groupby("race_id"):
        chosen = g.nsmallest(min(3, len(g)), "rank")
        hits += int(chosen.target_top3.sum())
        selected += len(chosen)
        winners = g[g.current_finish_position == 1]
        if len(winners):
            winner_ranks.append(float(winners["rank"].min()))

    return {
        "variant": variant, "fold_start": start, "fold_end_exclusive": end,
        "train_rows": len(train), "test_rows": len(test),
        "test_races": int(test.race_id.nunique()), "features": len(cols),
        "roc_auc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "naive_brier": float(brier_score_loss(y, naive)),
        "log_loss": float(log_loss(y, p)),
        "naive_log_loss": float(log_loss(y, naive)),
        "top3_precision_per_race": hits / selected if selected else None,
        "winner_in_top3": float(np.mean(np.array(winner_ranks) <= 3)) if winner_ranks else None,
    }


def main():
    if not DATA_PATH.exists():
        raise SystemExit(f"Saknar {DATA_PATH}. Kör först merge_historical_features.py")
    df, numeric_all, context = load_data()
    variants = {"full": list(numeric_all)}
    for group, prefixes in GROUPS.items():
        variants[f"without_{group}"] = [
            c for c in numeric_all if not c.startswith(prefixes)
        ]
    variants["context_only"] = []
    for group, prefixes in GROUPS.items():
        variants[f"{group}_only"] = [c for c in numeric_all if c.startswith(prefixes)]

    results = []
    for variant, numeric in variants.items():
        for start, end in FOLDS:
            result = evaluate(df, numeric_all, context, numeric, start, end, variant)
            if result:
                results.append(result)

    if not results:
        raise SystemExit("Inga ablationstester kunde köras.")
    out = pd.DataFrame(results)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(MODEL_DIR / "feature_group_ablation.csv", index=False)
    (MODEL_DIR / "feature_group_ablation.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    summary = out.groupby("variant").agg(
        folds=("fold_start", "count"),
        mean_roc_auc=("roc_auc", "mean"),
        mean_average_precision=("average_precision", "mean"),
        mean_brier=("brier", "mean"),
        mean_naive_brier=("naive_brier", "mean"),
        mean_log_loss=("log_loss", "mean"),
        mean_naive_log_loss=("naive_log_loss", "mean"),
        mean_top3_precision=("top3_precision_per_race", "mean"),
        mean_winner_in_top3=("winner_in_top3", "mean"),
    ).reset_index()
    summary.to_csv(MODEL_DIR / "feature_group_ablation_summary.csv", index=False)

    print("=== TRAV-AI: FEATURE ABLATION ===")
    print("Genomsnitt över tre tidsfönster; högre ROC-AUC/AP/top-3 är bättre, lägre Brier/log loss är bättre.")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nSparat: models/feature_group_ablation.csv")
    print("Sparat: models/feature_group_ablation_summary.csv")
    print("Sparat: models/feature_group_ablation.json")
    print("Obs: historisk modellanalys, inte en spelrekommendation.")


if __name__ == "__main__":
    main()
