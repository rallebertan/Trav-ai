"""Evaluate the chosen trainer+driver+context model by track, distance and start method.

Uses the same expanding time windows and target definition as the leading-model
comparison. Reports subgroup metrics per fold and overall. Small groups are
flagged; this is descriptive analysis, not a model change or betting advice.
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
EXCLUDED = {"", "okänd", "struken"}
MIN_RACES = 30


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
                converted = pd.to_numeric(df[col], errors="coerce")
                if converted.notna().any():
                    df[col] = converted
                    cols.append(col)
        groups[group] = cols

    context = [c for c in CONTEXT if c in df.columns]
    for col in ("track", "start_method"):
        if col in df.columns:
            df[col] = df[col].fillna("Okänt").astype(str).str.strip().replace("", "Okänt")
    if "distance" in df.columns:
        df["distance"] = pd.to_numeric(df["distance"], errors="coerce")
        df["distance_group"] = df["distance"].map(
            lambda x: f"{int(x)} m" if pd.notna(x) else "Okänd distans"
        )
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


def per_race_metrics(frame):
    rows = []
    for race_id, g in frame.groupby("race_id", sort=False):
        g = g.copy()
        g["rank"] = g["prediction"].rank(method="first", ascending=False)
        selected = g[g["rank"] <= 3]
        winners = g[g["current_finish_position"] == 1]
        rows.append({
            "race_id": str(race_id),
            "hits": int(selected["target_top3"].sum()),
            "selected": int(len(selected)),
            "winner_in_top3": int((winners["rank"] <= 3).any()),
            "winner_top1": int((winners["rank"] == 1).any()),
            "brier_sum": float(((g["target_top3"] - g["prediction"]) ** 2).sum()),
            "runners": int(len(g)),
        })
    return pd.DataFrame(rows)


def summarize(frame, dimension, category, fold):
    races = per_race_metrics(frame)
    if races.empty:
        return None
    n_races = len(races)
    return {
        "dimension": dimension,
        "category": str(category),
        "fold": fold,
        "races": n_races,
        "runners": int(races.runners.sum()),
        "top3_precision": races.hits.sum() / races.selected.sum() if races.selected.sum() else None,
        "winner_in_top3": races.winner_in_top3.mean(),
        "winner_top1": races.winner_top1.mean(),
        "brier": races.brier_sum.sum() / races.runners.sum(),
        "small_sample": n_races < MIN_RACES,
    }


def main():
    if not DATA_PATH.exists():
        raise SystemExit(f"Saknar {DATA_PATH}. Kör först merge_historical_features.py")

    df, groups, context = load_data()
    numeric = groups["trainer"] + groups["driver"]
    model = None
    predictions = []

    for fold_start, fold_end in FOLDS:
        a, b = pd.Timestamp(fold_start), pd.Timestamp(fold_end)
        train = df[df.race_date < a]
        test = df[(df.race_date >= a) & (df.race_date < b)].copy()
        if train.empty or test.empty or train.target_top3.nunique() < 2:
            continue
        model = make_model(numeric, context)
        model.fit(train[numeric + context], train.target_top3)
        test["prediction"] = model.predict_proba(test[numeric + context])[:, 1]
        test["fold"] = f"{fold_start}–{fold_end}"
        predictions.append(test[[
            "race_date", "race_id", "target_top3", "current_finish_position",
            "track", "distance_group", "start_method", "prediction", "fold",
        ]])

    if not predictions:
        raise SystemExit("Inga testprognoser kunde skapas.")

    pred = pd.concat(predictions, ignore_index=True)
    results = []
    dimensions = {
        "bana": "track",
        "distans": "distance_group",
        "startmetod": "start_method",
    }
    for fold, fold_frame in [("ALLA FÖNSTER", pred)] + list(pred.groupby("fold", sort=True)):
        for dimension, column in dimensions.items():
            for category, group_frame in fold_frame.groupby(column, dropna=False, sort=True):
                row = summarize(group_frame, dimension, category, fold)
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

    print("=== TRAV-AI: SEGMENTANALYS ===")
    print(f"Gemensamma testlopp: {pred.race_id.nunique()}")
    print(f"Teststarter: {len(pred)} | Minsta gruppstorlek för stabil tolkning: {MIN_RACES} lopp")
    print("\n=== TOTALT PER BANA / DISTANS / STARTMETOD ===")
    print(overall.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== UPPDELAT PER TIDSFÖNSTER ===")
    print(detail[detail["fold"] != "ALLA FÖNSTER"].to_string(
        index=False, float_format=lambda x: f"{x:.4f}"
    ))
    print("\nSparat: models/segment_predictions.csv")
    print("Sparat: models/segment_evaluation.csv")
    print("Sparat: models/segment_evaluation.json")
    print("Obs: grupper med färre än 30 lopp är markerade small_sample=True.")
    print("Historisk analys; visar inte lönsamhet eller publiceringstid för källdata.")


if __name__ == "__main__":
    main()
