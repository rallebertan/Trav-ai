"""Leakage-safe horse-form feature ablation for Trav-AI.

Tests distinct, genuinely smaller horse-form groups against the frozen
trainer+driver+context baseline. No live model or locked prediction is changed.
Run after rebuilding/merging historical features:
  python evaluate_horse_form_variants.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from evaluate_error_analysis import (
    DATA_PATH, MODEL_DIR, FOLDS, PREFIXES, load_data, make_model
)

BASE_CONTEXT = ["post_position", "distance", "start_method", "track"]
FORM_COLUMNS = [
    "last3_avg_finish", "last5_avg_finish", "last3_top3_rate",
    "last5_top3_rate", "recent_form_trend", "days_since_last_start",
]
GALLOP_COLUMNS = [
    "last5_gallops", "last10_gallops", "last5_gallop_rate",
    "last10_gallop_rate",
]
BOOTSTRAPS = 2000
SEED = 20261217


def bootstrap_delta(base: pd.DataFrame, candidate: pd.DataFrame, metric: str):
    merged = base[["race_key", metric]].merge(
        candidate[["race_key", metric]], on="race_key", suffixes=("_base", "_candidate")
    )
    delta = (
        merged[f"{metric}_candidate"] - merged[f"{metric}_base"]
    ).to_numpy(dtype=float)
    rng = np.random.default_rng(SEED)
    samples = np.empty(BOOTSTRAPS)
    for i in range(BOOTSTRAPS):
        samples[i] = rng.choice(delta, size=len(delta), replace=True).mean()
    return {
        "mean_delta": float(delta.mean()),
        "ci_2_5": float(np.quantile(samples, 0.025)),
        "ci_97_5": float(np.quantile(samples, 0.975)),
    }


def race_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, race in frame.groupby("race_key", sort=False):
        ranked = race.sort_values(
            ["prediction", "start_number"], ascending=[False, True]
        )
        top3 = ranked.head(min(3, len(ranked)))
        winners = ranked[ranked.current_finish_position.eq(1)]
        if winners.empty:
            continue
        winner_rank = int(np.flatnonzero(
            ranked.index.to_numpy() == winners.index[0]
        )[0]) + 1
        rows.append({
            "race_key": key,
            "top3_precision": float(top3.target_top3.sum() / len(top3)),
            "winner_in_top3": float(winner_rank <= 3),
            "winner_top1": float(winner_rank == 1),
            "winner_rank": winner_rank,
        })
    return pd.DataFrame(rows)


def main():
    df, groups = load_data()
    base_numeric = groups["trainer"] + groups["driver"]
    context = [c for c in BASE_CONTEXT if c in df.columns]
    wanted = list(dict.fromkeys(FORM_COLUMNS + GALLOP_COLUMNS))
    missing = [c for c in wanted if c not in df.columns]
    if missing:
        raise SystemExit(
            "Saknar hästfeatures: " + ", ".join(missing)
            + ". Kör build_historical_features.py och merge_historical_features.py först."
        )
    for col in wanted:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # A deliberately small recency-weighted score: lower placing is better.
    # Missing values remain missing and are handled by the model imputer.
    df["weighted_recent_finish"] = (
        0.65 * df["last3_avg_finish"] + 0.35 * df["last5_avg_finish"]
    )
    df["weighted_recent_top3_rate"] = (
        0.65 * df["last3_top3_rate"] + 0.35 * df["last5_top3_rate"]
    )

    variants = {
        "baseline": [],
        "weighted_recent_form": [
            "weighted_recent_finish", "weighted_recent_top3_rate",
            "recent_form_trend", "days_since_last_start",
        ],
        "gallop_risk": GALLOP_COLUMNS,
        "form_plus_gallop": [
            "weighted_recent_finish", "weighted_recent_top3_rate",
            "recent_form_trend", "days_since_last_start", *GALLOP_COLUMNS,
        ],
        "raw_recent_form": FORM_COLUMNS,
    }

    predictions = {name: [] for name in variants}
    fold_rows = []
    for start, end in FOLDS:
        a, b = pd.Timestamp(start), pd.Timestamp(end)
        train = df[df.race_date < a].copy()
        test = df[(df.race_date >= a) & (df.race_date < b)].copy()
        if train.empty or test.empty or train.target_top3.nunique() < 2:
            continue
        race_id = (
            test["race_date"].dt.strftime("%Y-%m-%d").fillna("")
            + "|" + test["track"].astype(str)
            + "|" + test["race_id"].astype(str)
        )
        test["race_key"] = race_id
        for name, horse_cols in variants.items():
            numeric = base_numeric + horse_cols
            model = make_model(numeric, context)
            model.fit(train[numeric + context], train.target_top3)
            scored = test.copy()
            scored["prediction"] = model.predict_proba(
                scored[numeric + context]
            )[:, 1]
            predictions[name].append(scored)
            rm = race_metrics(scored)
            fold_rows.append({
                "variant": name, "fold": f"{start}–{end}",
                "test_rows": len(scored), "test_races": len(rm),
                "roc_auc": roc_auc_score(scored.target_top3, scored.prediction),
                "average_precision": average_precision_score(scored.target_top3, scored.prediction),
                "brier": brier_score_loss(scored.target_top3, scored.prediction),
                "log_loss": log_loss(scored.target_top3, scored.prediction),
                "top3_precision": rm.top3_precision.mean(),
                "winner_in_top3": rm.winner_in_top3.mean(),
                "winner_top1": rm.winner_top1.mean(),
                "feature_count": len(numeric) + len(context),
            })

    if any(not predictions[name] for name in variants):
        raise SystemExit("Minst en variant saknar testprognoser.")
    all_preds = {name: pd.concat(parts, ignore_index=True)
                 for name, parts in predictions.items()}
    race_results = {name: race_metrics(frame).set_index("race_key")
                    for name, frame in all_preds.items()}
    summary = []
    for name, frame in all_preds.items():
        rm = race_results[name]
        summary.append({
            "variant": name,
            "test_rows": len(frame),
            "test_races": len(rm),
            "roc_auc": roc_auc_score(frame.target_top3, frame.prediction),
            "average_precision": average_precision_score(frame.target_top3, frame.prediction),
            "brier": brier_score_loss(frame.target_top3, frame.prediction),
            "log_loss": log_loss(frame.target_top3, frame.prediction),
            "top3_precision": rm.top3_precision.mean(),
            "winner_in_top3": rm.winner_in_top3.mean(),
            "winner_top1": rm.winner_top1.mean(),
        })
    summary_df = pd.DataFrame(summary)
    base = race_results["baseline"].reset_index()
    deltas = []
    for name in variants:
        if name == "baseline":
            continue
        candidate = race_results[name].reset_index()
        for metric in ("top3_precision", "winner_in_top3", "winner_top1"):
            deltas.append({
                "variant": name, "metric": metric,
                **bootstrap_delta(base, candidate, metric),
            })

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(MODEL_DIR / "horse_form_variants_summary.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(MODEL_DIR / "horse_form_variants_folds.csv", index=False)
    pd.DataFrame(deltas).to_csv(MODEL_DIR / "horse_form_variants_bootstrap.csv", index=False)
    print("=== TRAV-AI: SEPARATA TESTER AV HÄSTFORM ===")
    print(f"Teststarter: {len(all_preds['baseline'])} | lopp: {len(base)}")
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== PER TIDSPERIOD ===")
    print(pd.DataFrame(fold_rows).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== PARAD BOOTSTRAP MOT BASELINE (95 % KI) ===")
    print(pd.DataFrame(deltas).to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print("\nFiler sparade i models/horse_form_variants_*.csv")
    print("Positiv skillnad är bättre. KI som innehåller noll innebär osäker effekt.")
    print("Historiskt test – inte bevis på framtida träffsäkerhet eller lönsamhet.")
    print("Huvudmodell och låsta förhandsprognoser har inte ändrats.")


if __name__ == "__main__":
    main()
