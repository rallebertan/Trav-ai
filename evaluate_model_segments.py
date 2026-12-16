"""Evaluate the main trainer+driver+context model on standard trotting races.

Excludes special-format/invalid-distance races, groups distances into broad bands,
and compares segment metrics with random-selection and training-prevalence baselines.
This is a diagnostic evaluation only; it does not change the production model.
Run: python evaluate_model_segments.py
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
    "driver": ("driver_prior_", "track_prior_", "method_prior_", "pair_prior_"),
    "trainer": ("trainer_prior_", "trainer_track_prior_", "horse_pair_prior_", "driver_pair_prior_"),
}
CONTEXT = ["post_position", "distance", "start_method", "track"]
EXCLUDED_STATUS = {"", "okänd", "struken"}
MIN_RACES = 30
MIN_DISTANCE = 1500
MAX_DISTANCE = 3500
SPECIAL_TRACK_TERMS = ("riders league", "horse show", "göteborg trav")


def load_data():
    df = pd.read_csv(DATA_PATH, dtype={"race_id": "string", "start_number": "string"})
    df["race_date"] = pd.to_datetime(df["race_date"], errors="coerce")
    df["current_result_status"] = (
        df["current_result_status"].fillna("").astype(str).str.lower().str.strip()
    )
    df["current_finish_position"] = pd.to_numeric(
        df["current_finish_position"], errors="coerce"
    )
    df["distance"] = pd.to_numeric(df["distance"], errors="coerce")
    df["track"] = df["track"].fillna("Okänt").astype(str).str.strip()
    df["start_method"] = (
        df["start_method"].fillna("Okänt").astype(str).str.strip().str.lower()
    )

    known = ~df["current_result_status"].isin(EXCLUDED_STATUS)
    no_place = (
        (df["current_result_status"] == "placerad")
        & df["current_finish_position"].isna()
    )
    df = df[known & ~no_place & df["race_date"].notna()].copy()
    df["target_top3"] = (
        df["current_finish_position"].between(1, 3)
        & (df["current_result_status"] == "placerad")
    ).astype(int)

    # Keep ordinary harness races only. Short 135/150 m records and special
    # event formats must not make segment metrics look artificially perfect.
    track_lower = df["track"].str.lower()
    ordinary_track = ~track_lower.apply(
        lambda value: any(term in value for term in SPECIAL_TRACK_TERMS)
    )
    valid_distance = df["distance"].between(MIN_DISTANCE, MAX_DISTANCE)
    valid_method = df["start_method"].isin({"auto", "volte"})
    before_filter = len(df)
    df = df[ordinary_track & valid_distance & valid_method].copy()
    dropped = before_filter - len(df)

    groups = {}
    for group, prefixes in PREFIXES.items():
        cols = []
        for col in df.columns:
            if col.startswith(prefixes):
                converted = pd.to_numeric(df[col], errors="coerce")
                if converted.notna().any():
                    df[col] = converted
                    cols.append(col)
        groups[group] = cols

    for col in ("track", "start_method"):
        df[col] = df[col].fillna("Okänt").astype(str).str.strip()

    df["distance_band"] = pd.cut(
        df["distance"],
        bins=[1499, 1799, 2299, 3500],
        labels=["Sprint 1500–1799 m", "Medel 1800–2299 m", "Lång 2300–3500 m"],
        include_lowest=True,
    ).astype("string")
    return df, groups, dropped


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


def race_metrics(frame):
    rows = []
    for race_id, group in frame.groupby("race_id", sort=False):
        g = group.copy()
        g["rank"] = g["prediction"].rank(method="first", ascending=False)
        selected = g[g["rank"] <= 3]
        winners = g[g["current_finish_position"] == 1]
        n = len(g)
        actual_top3 = int(g["target_top3"].sum())
        rows.append({
            "race_id": str(race_id),
            "hits": int(selected["target_top3"].sum()),
            "selected": int(len(selected)),
            "winner_in_top3": int((winners["rank"] <= 3).any()),
            "winner_top1": int((winners["rank"] == 1).any()),
            "brier_sum": float(((g["target_top3"] - g["prediction"]) ** 2).sum()),
            "random_top3_hits": 3 * actual_top3 / n if n else 0.0,
            "random_winner_in_top3": min(3 / n, 1.0) if n else 0.0,
            "runners": n,
        })
    return pd.DataFrame(rows)


def summarize(frame, dimension, category, fold, train_prevalence):
    races = race_metrics(frame)
    if races.empty:
        return None
    n_races = len(races)
    runners = int(races.runners.sum())
    selected = int(races.selected.sum())
    precision = races.hits.sum() / selected if selected else None
    random_precision = races.random_top3_hits.sum() / selected if selected else None
    brier = races.brier_sum.sum() / runners
    naive_brier = float(np.mean([
        ((g["target_top3"] - train_prevalence) ** 2).sum()
        for _, g in frame.groupby("race_id", sort=False)
    ]) / (runners / n_races)) if n_races else None
    return {
        "dimension": dimension,
        "category": str(category),
        "fold": fold,
        "races": n_races,
        "runners": runners,
        "top3_precision": precision,
        "random_top3_precision": random_precision,
        "precision_lift": precision - random_precision if precision is not None else None,
        "winner_in_top3": races.winner_in_top3.mean(),
        "random_winner_in_top3": races.random_winner_in_top3.mean(),
        "winner_top1": races.winner_top1.mean(),
        "brier": brier,
        "naive_brier": naive_brier,
        "small_sample": n_races < MIN_RACES,
    }


def main():
    if not DATA_PATH.exists():
        raise SystemExit(f"Saknar {DATA_PATH}. Kör först merge_historical_features.py")

    df, groups, dropped = load_data()
    numeric = groups["trainer"] + groups["driver"]
    categorical = ["post_position", "distance", "start_method", "track"]
    categorical = [c for c in categorical if c in df.columns]
    predictions = []
    fold_train_rates = []

    for fold_start, fold_end in FOLDS:
        a, b = pd.Timestamp(fold_start), pd.Timestamp(fold_end)
        train = df[df.race_date < a]
        test = df[(df.race_date >= a) & (df.race_date < b)].copy()
        if train.empty or test.empty or train.target_top3.nunique() < 2:
            continue
        model = make_model(numeric, categorical)
        model.fit(train[numeric + categorical], train.target_top3)
        test["prediction"] = model.predict_proba(test[numeric + categorical])[:, 1]
        test["fold"] = f"{fold_start}–{fold_end}"
        test["train_prevalence"] = float(train.target_top3.mean())
        predictions.append(test[[
            "race_date", "race_id", "target_top3", "current_finish_position",
            "track", "distance_band", "start_method", "prediction", "fold",
            "train_prevalence",
        ]])

    if not predictions:
        raise SystemExit("Inga testprognoser kunde skapas.")

    pred = pd.concat(predictions, ignore_index=True)
    results = []
    dimensions = {
        "bana": "track",
        "distansgrupp": "distance_band",
        "startmetod": "start_method",
    }
    for fold, fold_frame in [("ALLA FÖNSTER", pred)] + list(pred.groupby("fold", sort=True)):
        for dimension, column in dimensions.items():
            for category, group_frame in fold_frame.groupby(column, dropna=False, sort=True):
                prevalence = float(group_frame["train_prevalence"].mean())
                row = summarize(group_frame, dimension, category, fold, prevalence)
                if row:
                    results.append(row)

    detail = pd.DataFrame(results)
    overall = detail[detail["fold"] == "ALLA FÖNSTER"].copy()
    overall = overall.sort_values(["dimension", "races"], ascending=[True, False])
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    pred.to_csv(MODEL_DIR / "segment_predictions.csv", index=False)
    detail.to_csv(MODEL_DIR / "segment_evaluation.csv", index=False)
    (MODEL_DIR / "segment_evaluation.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("=== TRAV-AI: RENAD SEGMENTANALYS ===")
    print(f"Standardlopp efter filter: {pred.race_id.nunique()} testlopp")
    print(f"Teststarter: {len(pred)} | Bortfiltrerade rader före tidsdelning: {dropped}")
    print(f"Filter: distans {MIN_DISTANCE}–{MAX_DISTANCE} m, auto/volte, specialformat bort")
    print(f"Minsta gruppstorlek för stabil tolkning: {MIN_RACES} lopp")
    print("\n=== TOTALT PER BANA / DISTANSGRUPP / STARTMETOD ===")
    print(overall.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== UPPDELAT PER TIDSFÖNSTER ===")
    per_fold = detail[detail["fold"] != "ALLA FÖNSTER"]
    print(per_fold.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nSparat: models/segment_predictions.csv")
    print("Sparat: models/segment_evaluation.csv")
    print("Sparat: models/segment_evaluation.json")
    print("Tolkning: precision_lift jämför modellens topp-3 med slumpmässigt urval.")
    print("Naive_brier jämför prognoserna med träningsperiodens genomsnittliga topp-3-andel.")
    print("Historisk analys; visar inte lönsamhet eller publiceringstid för källdata.")


if __name__ == "__main__":
    main()
