"""Expanding-window rolling evaluation of the top-3 baseline.

Research only. Each fold trains only on races before its test window and
evaluates on the following calendar window. Preprocessing is refit per fold.
Run: python evaluate_rolling_model.py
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
# Three non-overlapping two-month-ish test windows. The final window runs
# through the latest date in the frozen dataset.
FOLDS = [
    ("2026-06-01", "2026-08-01"),
    ("2026-08-01", "2026-10-01"),
    ("2026-10-01", "2026-12-15"),
]
HISTORY_PREFIXES = (
    "prior_", "driver_prior_", "track_prior_", "method_prior_", "pair_prior_",
    "trainer_prior_", "trainer_track_prior_", "horse_pair_prior_",
    "driver_pair_prior_",
)
RACE_CONTEXT = ("post_position", "distance", "start_method", "track")
EXCLUDED_LABELS = {"", "okänd", "struken"}


def prepare_data():
    if not DATA_PATH.exists():
        raise SystemExit(f"Saknar {DATA_PATH}. Kör först bygg- och merge-skripten.")
    df = pd.read_csv(DATA_PATH, dtype={"race_id": "string", "start_number": "string"})
    required = {"race_date", "race_id", "start_number", "current_finish_position",
                "current_result_status"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"Saknade obligatoriska kolumner: {sorted(missing)}")
    df["race_date"] = pd.to_datetime(df["race_date"], errors="coerce")
    df["current_result_status"] = (
        df["current_result_status"].fillna("").astype(str).str.lower().str.strip()
    )
    df["current_finish_position"] = pd.to_numeric(
        df["current_finish_position"], errors="coerce"
    )
    known = ~df["current_result_status"].isin(EXCLUDED_LABELS)
    no_place = ((df["current_result_status"] == "placerad")
                & df["current_finish_position"].isna())
    eligible = df[known & ~no_place & df["race_date"].notna()].copy()
    eligible["target_top3"] = (
        eligible["current_finish_position"].between(1, 3)
        & (eligible["current_result_status"] == "placerad")
    ).astype(int)

    numeric_features = []
    for col in eligible.columns:
        if col.startswith(HISTORY_PREFIXES):
            converted = pd.to_numeric(eligible[col], errors="coerce")
            if converted.notna().any():
                eligible[col] = converted
                numeric_features.append(col)
    categorical_features = [c for c in RACE_CONTEXT if c in eligible.columns]
    features = numeric_features + categorical_features
    forbidden = {
        "current_finish_position", "current_result_status", "target_top3",
        "race_id", "start_number", "horse_id", "driver_id", "trainer_id",
        "horse_name", "driver_name", "trainer_name", "odds", "finalOdds",
    }
    bad = forbidden.intersection(features)
    if bad:
        raise SystemExit(f"Läckagespärr: otillåtna kolumner i X: {sorted(bad)}")
    if not numeric_features or not features:
        raise SystemExit("Hittade inga tillåtna modellfeatures.")
    return eligible, features, numeric_features, categorical_features


def make_model(numeric_features, categorical_features):
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocess = ColumnTransformer([
        ("numeric", numeric_pipe, numeric_features),
        ("categorical", categorical_pipe, categorical_features),
    ])
    return Pipeline([
        ("preprocess", preprocess),
        ("classifier", LogisticRegression(max_iter=1500, solver="lbfgs")),
    ])


def evaluate_fold(df, features, numeric_features, categorical_features, start, end):
    start_date, end_date = pd.Timestamp(start), pd.Timestamp(end)
    train = df[df["race_date"] < start_date].copy()
    test = df[(df["race_date"] >= start_date) & (df["race_date"] < end_date)].copy()
    if train.empty or test.empty or train["target_top3"].nunique() < 2 or test["target_top3"].nunique() < 2:
        return {"fold_start": start, "fold_end_exclusive": end,
                "status": "SKIPPED", "train_rows": len(train), "test_rows": len(test),
                "reason": "Otillräckliga rader eller endast en målklass."}, None

    model = make_model(numeric_features, categorical_features)
    model.fit(train[features], train["target_top3"])
    probabilities = model.predict_proba(test[features])[:, 1]
    y = test["target_top3"].to_numpy()
    base_rate = float(train["target_top3"].mean())
    naive = np.full(len(test), base_rate)

    ranked = test[["race_date", "race_id", "start_number", "horse_name",
                   "target_top3", "current_finish_position"]].copy()
    ranked["predicted_probability"] = probabilities
    ranked["fold_start"] = start
    ranked["predicted_rank"] = ranked.groupby("race_id")["predicted_probability"].rank(
        method="first", ascending=False
    )
    race_results = []
    for race_id, group in ranked.groupby("race_id"):
        selected = group.nsmallest(min(3, len(group)), "predicted_rank")
        winners = group[group["current_finish_position"] == 1]
        race_results.append({
            "race_id": str(race_id),
            "top3_hits": int(selected["target_top3"].sum()),
            "actual_top3": int(group["target_top3"].sum()),
            "winner_rank": float(winners["predicted_rank"].min()) if not winners.empty else np.nan,
        })
    races = pd.DataFrame(race_results)
    selected_count = sum(min(3, n) for n in ranked.groupby("race_id").size())
    hits = int(races["top3_hits"].sum())
    actual = int(races["actual_top3"].sum())
    winner_rows = races["winner_rank"].dropna()

    metrics = {
        "fold_start": start, "fold_end_exclusive": end, "status": "OK",
        "train_start": train["race_date"].min().date().isoformat(),
        "train_end": train["race_date"].max().date().isoformat(),
        "test_start": test["race_date"].min().date().isoformat(),
        "test_end": test["race_date"].max().date().isoformat(),
        "train_rows": int(len(train)), "test_rows": int(len(test)),
        "train_races": int(train["race_id"].nunique()),
        "test_races": int(test["race_id"].nunique()),
        "train_top3_rate": base_rate, "test_top3_rate": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "average_precision": float(average_precision_score(y, probabilities)),
        "brier_score": float(brier_score_loss(y, probabilities)),
        "naive_brier": float(brier_score_loss(y, naive)),
        "brier_improvement": float(brier_score_loss(y, naive) - brier_score_loss(y, probabilities)),
        "log_loss": float(log_loss(y, probabilities)),
        "naive_log_loss": float(log_loss(y, naive)),
        "log_loss_improvement": float(log_loss(y, naive) - log_loss(y, probabilities)),
        "race_top3_precision": float(hits / selected_count) if selected_count else None,
        "race_top3_recall": float(hits / actual) if actual else None,
        "winner_top1_rate": float((winner_rows == 1).mean()) if len(winner_rows) else None,
        "winner_in_top3_rate": float((winner_rows <= 3).mean()) if len(winner_rows) else None,
        "feature_count": len(features),
    }
    return metrics, ranked


def main():
    df, features, numeric, categorical = prepare_data()
    results, prediction_frames = [], []
    for start, end in FOLDS:
        metrics, predictions = evaluate_fold(df, features, numeric, categorical, start, end)
        results.append(metrics)
        if predictions is not None:
            prediction_frames.append(predictions)
        print(f"\n--- Testfönster {start} till {end} (exklusive) ---")
        if metrics["status"] != "OK":
            print(f"HOPPAS ÖVER: {metrics['reason']}")
            continue
        print(f"Träningsrader: {metrics['train_rows']} | Testrader: {metrics['test_rows']}")
        print(f"ROC-AUC: {metrics['roc_auc']:.4f} | AP: {metrics['average_precision']:.4f}")
        print(f"Brier: {metrics['brier_score']:.4f} (naiv {metrics['naive_brier']:.4f})")
        print(f"Log loss: {metrics['log_loss']:.4f} (naiv {metrics['naive_log_loss']:.4f})")
        print(f"Precision topp-3/lopp: {metrics['race_top3_precision']:.4f}")
        print(f"Recall topp-3/lopp: {metrics['race_top3_recall']:.4f}")
        print(f"Vinnare etta: {metrics['winner_top1_rate']:.4f} | vinnare topp-3: {metrics['winner_in_top3_rate']:.4f}")

    successful = [x for x in results if x["status"] == "OK"]
    if not successful:
        raise SystemExit("Inga testfönster kunde utvärderas.")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    (MODEL_DIR / "rolling_evaluation.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pd.DataFrame(results).to_csv(MODEL_DIR / "rolling_evaluation.csv", index=False)
    if prediction_frames:
        pd.concat(prediction_frames, ignore_index=True).to_csv(
            MODEL_DIR / "rolling_test_predictions.csv", index=False
        )
    print("\n=== SAMMANFATTNING ===")
    print(f"Godkända testfönster: {len(successful)} av {len(FOLDS)}")
    for key in ("roc_auc", "average_precision", "brier_score", "naive_brier",
                "log_loss", "naive_log_loss", "race_top3_precision",
                "race_top3_recall", "winner_top1_rate", "winner_in_top3_rate"):
        values = [x[key] for x in successful if x.get(key) is not None]
        if values:
            print(f"Genomsnitt {key}: {np.mean(values):.4f}")
    print(f"Features: {len(features)} ({len(numeric)} numeriska, {len(categorical)} kategoriska)")
    print("Sparat: models/rolling_evaluation.csv")
    print("Sparat: models/rolling_evaluation.json")
    print("Sparat: models/rolling_test_predictions.csv")
    print("Obs: detta är historisk utvärdering, inte en spelrekommendation.")


if __name__ == "__main__":
    main()
