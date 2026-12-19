"""Build temporally out-of-fold calibrated win and top-3 probability models.

Uses the same leak-safe historical feature population and model variants as
lock_live_predictions.py. Calibration is learned only from earlier out-of-fold
predictions when evaluating a later fold. The final calibrators are intended
for future frozen predictions; this script does not place bets.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluate_error_analysis import PREFIXES, make_model, EXCLUDED_STATUS, SPECIAL_TRACK_TERMS
from evaluate_opponent_quality import add_opponent_features

DATA_PATH = Path("data/combined_historical_features.csv")
MODEL_DIR = Path("models")
FOLDS = [
    ("2026-06-01", "2026-08-01"),
    ("2026-08-01", "2026-10-01"),
    ("2026-10-01", "2026-12-15"),
]
CONTEXT = ["post_position", "distance", "start_method", "track"]
RELATIVE_SOURCE = {
    "driver": ["driver_prior_starts", "driver_prior_win_rate", "driver_prior_top3_rate",
               "driver_prior_90d_win_rate", "driver_prior_365d_win_rate"],
    "trainer": ["trainer_prior_starts", "trainer_prior_win_rate", "trainer_prior_top3_rate",
                "trainer_prior_90d_win_rate", "trainer_prior_365d_win_rate"],
}
FIELD = ["current_field_strength", "current_field_best_opponent", "current_field_opponent_count"]
VARIANTS = {
    "trainer_driver_context_plus_10_relative_ranks": [],
    "opponent_full_prospective": [
        "opponent_strength_last3", "opponent_strength_last5", "opponent_strength_trend",
        "opponent_strength_best_last5", "opponent_history_races",
        "current_field_strength", "current_field_best_opponent", "current_field_opponent_count",
    ],
    "opponent_last3_5_trend_prospective": [
        "opponent_strength_last3", "opponent_strength_last5",
        "opponent_strength_trend", "opponent_history_races",
    ],
    "current_field_strength_prospective": FIELD,
}


def load_frame():
    print("[1/4] Läser historiska features...", flush=True)
    if not DATA_PATH.exists():
        raise SystemExit(f"Saknar {DATA_PATH}. Kör först merge_historical_features.py")
    df = pd.read_csv(DATA_PATH, dtype={"race_id": "string", "start_number": "string"})
    print(f"      Inlästa rader: {len(df):,}", flush=True)
    df["race_date"] = pd.to_datetime(df["race_date"], errors="coerce")
    df["current_result_status"] = df["current_result_status"].fillna("").astype(str).str.lower().str.strip()
    df["current_finish_position"] = pd.to_numeric(df["current_finish_position"], errors="coerce")
    df["distance"] = pd.to_numeric(df["distance"], errors="coerce")
    df["track"] = df["track"].fillna("Okänt").astype(str).str.strip()
    df["start_method"] = df["start_method"].fillna("Okänt").astype(str).str.strip().str.lower()
    valid = ~df["current_result_status"].isin(EXCLUDED_STATUS)
    valid &= ~(df["current_result_status"].eq("placerad") & df["current_finish_position"].isna())
    valid &= df["race_date"].notna()
    df = df[valid].copy()
    df["target_top3"] = (
        df["current_result_status"].eq("placerad")
        & df["current_finish_position"].between(1, 3)
    ).astype(int)
    df["target_win"] = (
        df["current_result_status"].eq("placerad")
        & df["current_finish_position"].eq(1)
    ).astype(int)
    ordinary = ~df["track"].str.lower().apply(
        lambda value: any(term in value for term in SPECIAL_TRACK_TERMS)
    )
    df = df[
        ordinary & df["distance"].between(1500, 3500)
        & df["start_method"].isin({"auto", "volte"})
    ].copy()
    df = add_opponent_features(df)
    numeric = []
    for prefixes in PREFIXES.values():
        for col in df.columns:
            if col.startswith(prefixes) and col not in numeric:
                values = pd.to_numeric(df[col], errors="coerce")
                if values.notna().any():
                    df[col] = values
                    numeric.append(col)
    rank_features = []
    for cols in RELATIVE_SOURCE.values():
        for col in cols:
            if col not in df:
                raise SystemExit(f"Saknar rankningsfeature {col}")
            feature = f"rel_rank__{col}"
            df[feature] = pd.to_numeric(df[col], errors="coerce").groupby(df["race_id"]).rank(
                method="average", pct=True
            )
            rank_features.append(feature)
    for col in FIELD:
        if col not in df:
            raise SystemExit(f"Saknar fältstyrkefeature {col}")
        df[col] = pd.to_numeric(df[col], errors="coerce")
    categorical = [c for c in CONTEXT if c in df.columns]
    base = numeric + rank_features
    return df, base, categorical


def safe_logit(values):
    p = np.clip(np.asarray(values, dtype=float), 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_calibrator(scores, labels):
    if len(scores) < 100 or len(np.unique(labels)) < 2:
        return None
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(safe_logit(scores), labels)
    return model


def calibrated(model, scores):
    if model is None:
        return np.clip(np.asarray(scores, dtype=float), 1e-5, 1 - 1e-5)
    return model.predict_proba(safe_logit(scores))[:, 1]


def metrics(y, p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return {
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "mean_prediction": float(np.mean(p)),
        "observed_rate": float(np.mean(y)),
    }


def main():
    df, base, categorical = load_frame()
    if not base:
        raise SystemExit("Hittade inga numeriska historikfeatures.")
    all_oof = []
    evaluation = []
    total_jobs = len(VARIANTS) * 2 * len(FOLDS)\n    job = 0\n    print(f"[4/4] Startar modellträning: {total_jobs} träningspass...", flush=True)\n    for variant, extra in VARIANTS.items():\n        features = base + [c for c in extra if c not in base]\n        for target in ["target_win", "target_top3"]:
            variant_oof = []
            for fold_start, fold_end in FOLDS:\n                job += 1\n                print(f"      Pass {job}/{total_jobs}: {variant} | {target} | {fold_start}", flush=True)\n                start, end = pd.Timestamp(fold_start), pd.Timestamp(fold_end)
                train = df[df.race_date < start]
                test = df[(df.race_date >= start) & (df.race_date < end)].copy()
                if train.empty or test.empty or train[target].nunique() < 2:
                    continue
                model = make_model(features, categorical)
                model.fit(train[features + categorical], train[target])
                test["raw_probability"] = model.predict_proba(test[features + categorical])[:, 1]
                test["model_version"] = variant
                test["target_name"] = target
                test["fold_start"] = fold_start
                test["fold_end"] = fold_end
                variant_oof.append(test[[
                    "race_id", "race_date", "start_number", "target_win", "target_top3",
                    "raw_probability", "model_version", "target_name", "fold_start", "fold_end"
                ]])
            if not variant_oof:
                continue
            oof = pd.concat(variant_oof, ignore_index=True).sort_values(["race_date", "race_id"])
            all_oof.append(oof)
            prior = pd.DataFrame()
            for fold_start, fold_end in FOLDS:
                test_fold = oof[oof.fold_start.eq(fold_start)].copy()
                if test_fold.empty:
                    continue
                label_col = target
                calibrator = fit_calibrator(prior.raw_probability, prior[label_col]) if not prior.empty else None
                test_fold["calibrated_probability"] = calibrated(calibrator, test_fold.raw_probability)
                if calibrator is not None:
                    evaluation.append({
                        "model_version": variant, "target": target,
                        "test_start": fold_start, "test_end": fold_end,
                        "n": int(len(test_fold)), "calibration_training_n": int(len(prior)),
                        "raw": metrics(test_fold[label_col], test_fold.raw_probability),
                        "calibrated": metrics(test_fold[label_col], test_fold.calibrated_probability),
                    })
                prior = pd.concat([prior, test_fold], ignore_index=True)

    if not all_oof:
        raise SystemExit("Kunde inte skapa temporala out-of-fold-prognoser.")
    oof_all = pd.concat(all_oof, ignore_index=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    oof_all.to_csv(MODEL_DIR / "calibration_oof_predictions.csv", index=False, encoding="utf-8-sig")

    calibrators = {}
    for (variant, target), group in oof_all.groupby(["model_version", "target_name"]):
        cal = fit_calibrator(group.raw_probability, group[target])
        if cal is None:
            continue
        scaler = cal.named_steps["standardscaler"]
        lr = cal.named_steps["logisticregression"]
        calibrators[f"{variant}::{target}"] = {
            "method": "platt_scaling_on_logit",
            "n_oof": int(len(group)),
            "positive_rate": float(group[target].mean()),
            "scaler_mean": float(scaler.mean_[0]),
            "scaler_scale": float(scaler.scale_[0]),
            "intercept": float(lr.intercept_[0]),
            "coefficient": float(lr.coef_[0][0]),
            "training_start": group.race_date.min().date().isoformat(),
            "training_end": group.race_date.max().date().isoformat(),
        }
    report = {
        "created_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "method": "Expanding-window out-of-fold base predictions; Platt calibration fitted only to prior OOF observations for fold evaluation. Final calibrators fitted to all OOF folds.",
        "folds": FOLDS,
        "variants": list(VARIANTS),
        "oof_rows": int(len(oof_all)),
        "calibrators": calibrators,
        "temporal_evaluation": evaluation,
        "warning": "Calibration is not proof of future accuracy. First fold has no prior calibration set and is excluded from calibrated fold metrics. Win probabilities are per-runner binary estimates; normalize within a race before presenting as a mutually exclusive race distribution.",
    }
    (MODEL_DIR / "probability_calibrators.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("=== TRAV-AI | TEMPORAL SANNOLIKHETSKALIBRERING ===")
    print(f"OOF-rader: {len(oof_all):,}")
    print(f"Kalibratorer: {len(calibrators)}")
    for item in evaluation:
        raw, cal = item["raw"], item["calibrated"]
        print(
            f"{item['model_version']} | {item['target']} | {item['test_start']}–{item['test_end']} "
            f"| n={item['n']:,} | Brier {raw['brier']:.4f}->{cal['brier']:.4f} "
            f"| logloss {raw['log_loss']:.4f}->{cal['log_loss']:.4f}"
        )
    print("Sparat: models/calibration_oof_predictions.csv")
    print("Sparat: models/probability_calibrators.json")
    print("OBS: Resultaten är historisk kalibrering, inte garanti för framtida träffsäkerhet eller lönsamhet.")


if __name__ == "__main__":
    main()
