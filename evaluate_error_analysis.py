"""Diagnose where the main Trav-AI model succeeds and fails.

Uses the same standard-race filter, main trainer+driver+context features and
expanding time windows as evaluate_model_segments.py. Produces race-level,
runner-level, confidence and coefficient diagnostics. Historical analysis only.
Run: python evaluate_error_analysis.py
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
EXCLUDED_STATUS = {"", "okänd", "struken"}
MIN_DISTANCE, MAX_DISTANCE = 1500, 3500
SPECIAL_TRACK_TERMS = ("riders league", "horse show", "göteborg trav")


def load_data():
    df = pd.read_csv(DATA_PATH, dtype={"race_id": "string", "start_number": "string"})
    df["race_date"] = pd.to_datetime(df["race_date"], errors="coerce")
    df["current_result_status"] = df["current_result_status"].fillna("").astype(str).str.lower().str.strip()
    df["current_finish_position"] = pd.to_numeric(df["current_finish_position"], errors="coerce")
    df["distance"] = pd.to_numeric(df["distance"], errors="coerce")
    df["track"] = df["track"].fillna("Okänt").astype(str).str.strip()
    df["start_method"] = df["start_method"].fillna("Okänt").astype(str).str.strip().str.lower()

    valid = ~df["current_result_status"].isin(EXCLUDED_STATUS)
    valid &= ~((df["current_result_status"] == "placerad") & df["current_finish_position"].isna())
    valid &= df["race_date"].notna()
    df = df[valid].copy()
    df["target_top3"] = (
        df["current_result_status"].eq("placerad")
        & df["current_finish_position"].between(1, 3)
    ).astype(int)

    ordinary_track = ~df["track"].str.lower().apply(
        lambda value: any(term in value for term in SPECIAL_TRACK_TERMS)
    )
    df = df[
        ordinary_track
        & df["distance"].between(MIN_DISTANCE, MAX_DISTANCE)
        & df["start_method"].isin({"auto", "volte"})
    ].copy()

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
    return df, groups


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


def build_race_rows(pred):
    rows = []
    for race_id, g0 in pred.groupby("race_id", sort=False):
        g = g0.sort_values(["prediction", "start_number"], ascending=[False, True]).copy()
        g["model_rank"] = np.arange(1, len(g) + 1)
        chosen = g[g.model_rank <= 3]
        winners = g[g.current_finish_position.eq(1)]
        actual_top3 = g[g.target_top3.eq(1)]
        top1 = g.iloc[0]
        top2_probability = float(g.iloc[1].prediction) if len(g) > 1 else np.nan
        gap = float(top1.prediction - top2_probability) if len(g) > 1 else np.nan
        hits = int(chosen.target_top3.sum())
        winner_rank = int(winners.model_rank.min()) if not winners.empty else np.nan
        if hits == 3:
            outcome = "3_av_3_rätt"
        elif hits == 2:
            outcome = "2_av_3_rätt"
        elif hits == 1:
            outcome = "1_av_3_rätt"
        else:
            outcome = "0_av_3_rätt"
        if top1.target_top3:
            top1_result = "förstaval_topp3"
        else:
            top1_result = "förstaval_missade_topp3"
        if pd.notna(winner_rank) and winner_rank == 1:
            winner_group = "vinnaren_rankad_1"
        elif pd.notna(winner_rank) and winner_rank <= 3:
            winner_group = "vinnaren_rankad_2_3"
        elif pd.notna(winner_rank):
            winner_group = "vinnaren_utanför_topp3"
        else:
            winner_group = "ingen_identifierad_vinnare"
        rows.append({
            "race_id": str(race_id),
            "race_date": g.race_date.iloc[0].date().isoformat(),
            "fold": g.fold.iloc[0],
            "track": g.track.iloc[0],
            "distance": float(g.distance.iloc[0]),
            "start_method": g.start_method.iloc[0],
            "field_size": len(g),
            "model_top1_name": str(top1.horse_name),
            "model_top1_driver": str(top1.driver_name) if "driver_name" in g.columns else "",
            "model_top1_probability": float(top1.prediction),
            "model_top2_probability": top2_probability,
            "top1_top2_gap": gap,
            "top3_hits": hits,
            "top3_outcome": outcome,
            "top1_outcome": top1_result,
            "winner_model_rank": winner_rank,
            "winner_group": winner_group,
            "winner_in_top3": int(pd.notna(winner_rank) and winner_rank <= 3),
            "winner_top1": int(pd.notna(winner_rank) and winner_rank == 1),
            "actual_top3_count": len(actual_top3),
            "train_prevalence": float(g.train_prevalence.iloc[0]),
        })
    return pd.DataFrame(rows)


def main():
    if not DATA_PATH.exists():
        raise SystemExit(f"Saknar {DATA_PATH}. Kör först merge_historical_features.py")
    df, groups = load_data()
    numeric = groups["trainer"] + groups["driver"]
    categorical = ["post_position", "distance", "start_method", "track"]
    categorical = [c for c in categorical if c in df.columns]
    if not numeric:
        raise SystemExit("Hittade inga numeriska historikfeatures.")

    prediction_frames, coefficient_rows = [], []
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
        prediction_frames.append(test)

        names = model.named_steps["preprocess"].get_feature_names_out()
        coefs = model.named_steps["classifier"].coef_[0]
        for name, coef in zip(names, coefs):
            coefficient_rows.append({
                "fold": f"{fold_start}–{fold_end}",
                "feature": str(name),
                "coefficient": float(coef),
                "abs_coefficient": abs(float(coef)),
            })

    if not prediction_frames:
        raise SystemExit("Inga testprognoser kunde skapas.")
    pred = pd.concat(prediction_frames, ignore_index=True)
    race = build_race_rows(pred)

    # Confidence bands are based on the model's first-ranked probability.
    race["top1_probability_band"] = pd.cut(
        race.model_top1_probability,
        bins=[-0.001, 0.10, 0.20, 0.30, 0.40, 0.50, 1.001],
        labels=["<=10%", "10–20%", "20–30%", "30–40%", "40–50%", ">50%"],
    ).astype(str)
    race["gap_band"] = pd.cut(
        race.top1_top2_gap,
        bins=[-0.001, 0.01, 0.03, 0.05, 0.10, 1.001],
        labels=["<=1 pp", "1–3 pp", "3–5 pp", "5–10 pp", ">10 pp"],
    ).astype(str)

    confidence = race.groupby("top1_probability_band", observed=True).agg(
        races=("race_id", "count"),
        top1_probability=("model_top1_probability", "mean"),
        top1_top3_rate=("top1_outcome", lambda s: (s == "förstaval_topp3").mean()),
        winner_top1_rate=("winner_top1", "mean"),
        winner_in_top3_rate=("winner_in_top3", "mean"),
        mean_top3_hits=("top3_hits", "mean"),
    ).reset_index()
    gaps = race.groupby("gap_band", observed=True).agg(
        races=("race_id", "count"),
        mean_gap=("top1_top2_gap", "mean"),
        top1_top3_rate=("top1_outcome", lambda s: (s == "förstaval_topp3").mean()),
        winner_top1_rate=("winner_top1", "mean"),
        winner_in_top3_rate=("winner_in_top3", "mean"),
        mean_top3_hits=("top3_hits", "mean"),
    ).reset_index()

    error_summary = race.groupby(["top3_outcome", "winner_group"], dropna=False).size().reset_index(name="races")
    by_track = race.groupby("track").agg(
        races=("race_id", "count"),
        top3_precision=("top3_hits", lambda s: s.sum() / (3 * len(s))),
        winner_in_top3=("winner_in_top3", "mean"),
        winner_top1=("winner_top1", "mean"),
        top1_miss_rate=("top1_outcome", lambda s: (s == "förstaval_missade_topp3").mean()),
        mean_gap=("top1_top2_gap", "mean"),
    ).reset_index().sort_values(["races", "top3_precision"], ascending=[False, False])

    coefficients = pd.DataFrame(coefficient_rows)
    coef_summary = coefficients.groupby("feature").agg(
        folds=("fold", "nunique"),
        mean_coefficient=("coefficient", "mean"),
        mean_abs_coefficient=("abs_coefficient", "mean"),
        sign_consistency=("coefficient", lambda s: max((s > 0).mean(), (s < 0).mean())),
    ).reset_index().sort_values("mean_abs_coefficient", ascending=False)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    pred.to_csv(MODEL_DIR / "error_runner_predictions.csv", index=False)
    race.to_csv(MODEL_DIR / "error_race_diagnostics.csv", index=False)
    coefficients.to_csv(MODEL_DIR / "error_coefficients_by_fold.csv", index=False)
    coef_summary.to_csv(MODEL_DIR / "error_feature_coefficients.csv", index=False)
    confidence.to_csv(MODEL_DIR / "error_confidence_bands.csv", index=False)
    gaps.to_csv(MODEL_DIR / "error_top1_gap_bands.csv", index=False)
    error_summary.to_csv(MODEL_DIR / "error_outcome_patterns.csv", index=False)
    by_track.to_csv(MODEL_DIR / "error_track_summary.csv", index=False)

    total = {
        "races": int(len(race)),
        "runners": int(len(pred)),
        "top3_precision": float(race.top3_hits.sum() / (3 * len(race))),
        "winner_in_top3": float(race.winner_in_top3.mean()),
        "winner_top1": float(race.winner_top1.mean()),
        "top1_miss_rate": float((race.top1_outcome == "förstaval_missade_topp3").mean()),
        "mean_top1_top2_gap": float(race.top1_top2_gap.mean()),
    }
    (MODEL_DIR / "error_analysis_summary.json").write_text(
        json.dumps(total, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("=== TRAV-AI: FEL- OCH OSÄKERHETSANALYS ===")
    print(f"Testlopp: {total['races']} | Teststarter: {total['runners']}")
    print(f"Precision topp 3: {total['top3_precision']:.4f}")
    print(f"Vinnaren i modellens topp 3: {total['winner_in_top3']:.4f}")
    print(f"Vinnaren rankad etta: {total['winner_top1']:.4f}")
    print(f"Förstavalet utanför faktisk topp 3: {total['top1_miss_rate']:.4f}")
    print(f"Genomsnittlig sannolikhetsmarginal 1:a–2:a: {total['mean_top1_top2_gap']:.4f}")
    print("\n=== UTFALLSMÖNSTER ===")
    print(error_summary.to_string(index=False))
    print("\n=== FÖRSTAVAL OCH VINNARE PER SANNOLIKHETSBAND ===")
    print(confidence.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== FÖRSTAVAL OCH VINNARE PER MARGINAL TILL TVÅAN ===")
    print(gaps.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== BANOR: STÖRSTA UNDERLAG ===")
    print(by_track.head(20).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== FEATURES MED STÖRST GENOMSNITTLIG ABSOLUT KOEFFICIENT ===")
    print(coef_summary.head(25).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nSparat i models/: error_runner_predictions.csv, error_race_diagnostics.csv,")
    print("error_coefficients_by_fold.csv, error_feature_coefficients.csv,")
    print("error_confidence_bands.csv, error_top1_gap_bands.csv,")
    print("error_outcome_patterns.csv, error_track_summary.csv, error_analysis_summary.json")
    print("Obs: koefficienternas storlek är inte en kausal förklaring eller fristående feature-ranking.")
    print("Historisk analys; bevisar inte framtida träffsäkerhet, lönsamhet eller publiceringstid.")


if __name__ == "__main__":
    main()
