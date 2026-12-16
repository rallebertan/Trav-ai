"""Train and evaluate a first chronological top-3 baseline model.

Research only. Uses historical feature columns and current race context.
Excludes scratched/unknown labels; DQ/gallop/unplaced are non-top-3 outcomes.
Train: dates before 2026-10-03. Test: 2026-10-03 onward.
Does not read or modify the SQLite database.
Run: python train_baseline_model.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path("data/combined_historical_features.csv")
MODEL_DIR = Path("models")
SPLIT_DATE = pd.Timestamp("2026-10-03")

# Explicit allowlist by feature family. Targets, IDs, names, final odds and
# other current-result fields can never enter the model through this selector.
HISTORY_PREFIXES = (
    "prior_", "driver_prior_", "track_prior_", "method_prior_", "pair_prior_",
    "trainer_prior_", "trainer_track_prior_", "horse_pair_prior_",
    "driver_pair_prior_",
)
RACE_CONTEXT = ("post_position", "distance", "start_method", "track")
EXCLUDED_LABELS = {"", "okänd", "struken"}


def main():
    if not DATA_PATH.exists():
        raise SystemExit(f"Saknar {DATA_PATH}. Kör först python merge_historical_features.py")

    df = pd.read_csv(DATA_PATH, dtype={"race_id": "string", "start_number": "string"})
    required = {"race_date", "race_id", "start_number", "current_finish_position",
                "current_result_status"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"Saknade obligatoriska kolumner: {sorted(missing)}")

    df["race_date"] = pd.to_datetime(df["race_date"], errors="coerce")
    df["current_result_status"] = df["current_result_status"].fillna("").astype(str).str.lower().str.strip()
    df["current_finish_position"] = pd.to_numeric(df["current_finish_position"], errors="coerce")

    # A known race outcome is required. A positive official placing must have
    # a numeric place; DQ/gallop/unplaced can validly be negative without one.
    known = ~df["current_result_status"].isin(EXCLUDED_LABELS)
    placed_without_position = (df["current_result_status"] == "placerad") & df["current_finish_position"].isna()
    eligible = df[known & ~placed_without_position & df["race_date"].notna()].copy()
    eligible["target_top3"] = (
        eligible["current_finish_position"].between(1, 3)
        & (eligible["current_result_status"] == "placerad")
    ).astype(int)

    numeric_candidates = [
        c for c in eligible.columns
        if c.startswith(HISTORY_PREFIXES)
    ]
    numeric_features = []
    for col in numeric_candidates:
        converted = pd.to_numeric(eligible[col], errors="coerce")
        if converted.notna().any():
            eligible[col] = converted
            numeric_features.append(col)

    categorical_features = [c for c in RACE_CONTEXT if c in eligible.columns]
    feature_columns = numeric_features + categorical_features
    if not numeric_features:
        raise SystemExit("Hittade inga numeriska historikfeatures. Kontrollera CSV-kolumnerna.")
    if not feature_columns:
        raise SystemExit("Inga tillåtna modellfeatures hittades.")

    # Hard leakage guard: labels and identifiers are not allowed in X.
    forbidden = {"current_finish_position", "current_result_status", "target_top3",
                 "race_id", "start_number", "horse_id", "driver_id", "trainer_id",
                 "horse_name", "driver_name", "trainer_name", "odds", "finalOdds"}
    bad = forbidden.intersection(feature_columns)
    if bad:
        raise SystemExit(f"Läckagespärr: otillåtna kolumner i X: {sorted(bad)}")

    train = eligible[eligible["race_date"] < SPLIT_DATE].copy()
    test = eligible[eligible["race_date"] >= SPLIT_DATE].copy()
    if train.empty or test.empty:
        raise SystemExit(
            f"Tidsdelningen gav tom train/test. Train={len(train)}, test={len(test)}. "
            f"Kontrollera datumintervallet och SPLIT_DATE={SPLIT_DATE.date()}."
        )
    if train["target_top3"].nunique() < 2 or test["target_top3"].nunique() < 2:
        raise SystemExit("Train eller test innehåller bara en målklass; kan inte utvärdera.")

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
    model = Pipeline([
        ("preprocess", preprocess),
        ("classifier", LogisticRegression(max_iter=1500, solver="lbfgs")),
    ])

    model.fit(train[feature_columns], train["target_top3"])
    probabilities = model.predict_proba(test[feature_columns])[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    y_test = test["target_top3"].to_numpy()
    prevalence = float(y_test.mean())
    # Compare against a model that gives every runner the training-set base rate.
    naive_probability = float(train["target_top3"].mean())
    naive_brier = float(brier_score_loss(y_test, np.full(len(y_test), naive_probability)))
    naive_log_loss = float(log_loss(y_test, np.full(len(y_test), naive_probability)))

    # Reliability table: do predicted probabilities match observed frequencies?
    calibration = pd.DataFrame({
        "predicted_probability": probabilities,
        "actual_top3": y_test,
    })
    calibration["probability_bin"] = pd.cut(
        calibration["predicted_probability"],
        bins=np.linspace(0, 1, 11), include_lowest=True,
    )
    calibration_table = calibration.groupby("probability_bin", observed=False).agg(
        runners=("actual_top3", "size"),
        mean_predicted=("predicted_probability", "mean"),
        actual_top3_rate=("actual_top3", "mean"),
    ).reset_index()
    calibration_table["probability_bin"] = calibration_table["probability_bin"].astype(str)

    # Rank runners within each race and select the three highest scores.
    ranked = test[["race_id", "start_number", "horse_name", "target_top3"]].copy()
    ranked["predicted_probability"] = probabilities
    ranked["actual_place"] = test["current_finish_position"].to_numpy()
    ranked["predicted_rank"] = ranked.groupby("race_id")["predicted_probability"].rank(method="first", ascending=False)
    race_rows = []
    for race_id, group in ranked.groupby("race_id"):
        selected = group.nsmallest(min(3, len(group)), "predicted_rank")
        winner_rows = group[group["actual_place"] == 1]
        race_rows.append({
            "race_id": str(race_id),
            "starters_evaluated": int(len(group)),
            "top3_hits": int(selected["target_top3"].sum()),
            "actual_top3": int(group["target_top3"].sum()),
            "winner_rank": float(winner_rows["predicted_rank"].min()) if not winner_rows.empty else np.nan,
        })
    race_eval = pd.DataFrame(race_rows)
    total_selected = sum(min(3, n) for n in ranked.groupby("race_id").size())
    total_hits = int(race_eval["top3_hits"].sum())
    total_actual_top3 = int(race_eval["actual_top3"].sum())
    races_with_winner = int(race_eval["winner_rank"].notna().sum())
    winner_top1 = float((race_eval["winner_rank"] == 1).sum() / races_with_winner) if races_with_winner else None
    winner_top3 = float((race_eval["winner_rank"] <= 3).sum() / races_with_winner) if races_with_winner else None

    metrics = {
        "model": "LogisticRegression baseline",
        "target": "top3",
        "split_date": SPLIT_DATE.date().isoformat(),
        "train_start": train["race_date"].min().date().isoformat(),
        "train_end": train["race_date"].max().date().isoformat(),
        "test_start": test["race_date"].min().date().isoformat(),
        "test_end": test["race_date"].max().date().isoformat(),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_top3_rate": float(train["target_top3"].mean()),
        "test_top3_rate": prevalence,
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "average_precision": float(average_precision_score(y_test, probabilities)),
        "brier_score": float(brier_score_loss(y_test, probabilities)),
        "log_loss": float(log_loss(y_test, probabilities)),
        "naive_train_prevalence_probability": naive_probability,
        "naive_brier_score": naive_brier,
        "naive_log_loss": naive_log_loss,
        "brier_improvement_vs_naive": float(naive_brier - brier_score_loss(y_test, probabilities)),
        "log_loss_improvement_vs_naive": float(naive_log_loss - log_loss(y_test, probabilities)),
        "accuracy_at_0_5": float((predictions == y_test).mean()),
        "test_races": int(len(race_eval)),
        "race_top3_precision": float(total_hits / total_selected) if total_selected else None,
        "race_top3_recall": float(total_hits / total_actual_top3) if total_actual_top3 else None,
        "random_top3_precision_reference": prevalence,
        "winner_top1_rate": winner_top1,
        "winner_in_predicted_top3_rate": winner_top3,
        "feature_count": len(feature_columns),
        "numeric_feature_count": len(numeric_features),
        "categorical_feature_count": len(categorical_features),
        "excluded_unknown_or_scratched": int(len(df) - len(eligible)),
        "excluded_placed_without_position": int(placed_without_position.sum()),
        "note": "Historical research baseline only; not a betting recommendation.",
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    (MODEL_DIR / "baseline_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    ranked.to_csv(MODEL_DIR / "baseline_test_predictions.csv", index=False)
    race_eval.to_csv(MODEL_DIR / "baseline_race_evaluation.csv", index=False)
    calibration_table.to_csv(MODEL_DIR / "baseline_calibration.csv", index=False)
    print("=== TRAV-AI: FÖRSTA TOPP-3 BASELINE ===")
    print("Modell: logistisk regression")
    print(f"Träningsperiod: {metrics['train_start']} till {metrics['train_end']}")
    print(f"Testperiod:     {metrics['test_start']} till {metrics['test_end']}")
    print(f"Träningsrader: {len(train)} | Testrader: {len(test)}")
    print(f"Features: {len(feature_columns)} ({len(numeric_features)} numeriska, "
          f"{len(categorical_features)} kategoriska)")
    print(f"Topp-3-andel i test: {prevalence:.3f}")
    print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
    print(f"Average precision: {metrics['average_precision']:.4f}")
    print(f"Brier score: {metrics['brier_score']:.4f}")
    print(f"Log loss: {metrics['log_loss']:.4f}")
    print(f"Naiv Brier (träningsandel): {naive_brier:.4f}")
    print(f"Naiv log loss (träningsandel): {naive_log_loss:.4f}")
    print(f"Brier-förbättring mot naiv: {metrics['brier_improvement_vs_naive']:.4f}")
    print(f"Log-loss-förbättring mot naiv: {metrics['log_loss_improvement_vs_naive']:.4f}")
    print(f"Accuracy vid 0,5: {metrics['accuracy_at_0_5']:.4f}")
    print(f"Testlopp: {metrics['test_races']}")
    print(f"Precision topp-3 per lopp: {metrics['race_top3_precision']:.4f}")
    print(f"Recall topp-3 per lopp: {metrics['race_top3_recall']:.4f}")
    print(f"Slumpreferens topp-3: {metrics['random_top3_precision_reference']:.4f}")
    if winner_top1 is not None:
        print(f"Vinnaren rankad etta: {winner_top1:.4f}")
        print(f"Vinnaren bland modellens tre: {winner_top3:.4f}")
    print(f"Testprognoser sparade: {MODEL_DIR / 'baseline_test_predictions.csv'}")
    print(f"Lopputvärdering sparad: {MODEL_DIR / 'baseline_race_evaluation.csv'}")
    print(f"Kalibrering sparad: {MODEL_DIR / 'baseline_calibration.csv'}")
    print(f"Mätvärden sparade: {MODEL_DIR / 'baseline_metrics.json'}")
    print("\nViktigt: detta är en första referensmodell, inte en färdig spelmodell.")
    print("Odds används inte. Målfält och ID-fält är spärrade från modellindata.")
    print("Kontroll av när varje källfält faktiskt blev tillgängligt återstår.")


if __name__ == "__main__":
    main()
