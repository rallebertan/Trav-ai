"""Paired horse-history experiment for Trav-AI.

Compares the frozen main model (trainer + driver + context) with:
1) all available strictly-prior horse-history features;
2) a compact recent/form subset.

All variants use identical eligible rows, chronological folds and race-level
bootstrap comparisons. Horse history is never read from current outcomes.
Run: python evaluate_horse_history_experiment.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from evaluate_error_analysis import (
    DATA_PATH, MODEL_DIR, FOLDS, load_data, make_model
)

CONTEXT_CANDIDATES = ("post_position", "distance", "start_method", "track")
FORM_CANDIDATES = (
    "prior_starts", "prior_wins", "prior_top3", "prior_win_rate",
    "prior_top3_rate", "days_since_last_start",
    "last5_prior_wins", "last10_prior_wins", "last10_prior_top3",
    "prior_90d_starts", "prior_90d_wins", "prior_90d_top3",
    "prior_90d_win_rate", "prior_90d_top3_rate",
    "prior_365d_starts", "prior_365d_wins", "prior_365d_top3",
    "prior_365d_win_rate", "prior_365d_top3_rate",
    "last3_avg_finish", "last5_avg_finish", "last3_top3_rate",
    "last5_top3_rate", "recent_form_trend", "last5_gallops",
    "last10_gallops", "last5_gallop_rate", "last10_gallop_rate",
)
BOOTSTRAPS = 2000
SEED = 20261216


def race_key(frame: pd.DataFrame) -> pd.Series:
    # Race IDs may be reused by the source; date + track prevent accidental merging.
    return (
        frame["race_date"].dt.strftime("%Y-%m-%d").fillna("")
        + "|" + frame["track"].astype(str)
        + "|" + frame["race_id"].astype(str)
    )


def add_rank_metrics(frame: pd.DataFrame) -> dict:
    race_stats = []
    for _, race in frame.groupby("race_key", sort=False):
        ordered = race.sort_values(
            ["prediction", "start_number"], ascending=[False, True]
        )
        selected = ordered.head(min(3, len(ordered)))
        winners = ordered[ordered.current_finish_position.eq(1)]
        if winners.empty:
            continue
        winner_index = winners.index[0]
        winner_rank = int(np.flatnonzero(ordered.index.to_numpy() == winner_index)[0]) + 1
        race_stats.append({
            "race_key": race.race_key.iloc[0],
            "top3_hits": int(selected.target_top3.sum()),
            "selected": len(selected),
            "winner_in_top3": int(winner_rank <= 3),
            "winner_top1": int(winner_rank == 1),
            "winner_rank": winner_rank,
        })
    races = pd.DataFrame(race_stats)
    if races.empty:
        return {"race_stats": races}
    return {
        "race_stats": races,
        "test_races": int(len(races)),
        "top3_precision": float(races.top3_hits.sum() / races.selected.sum()),
        "winner_in_top3": float(races.winner_in_top3.mean()),
        "winner_top1": float(races.winner_top1.mean()),
        "median_winner_rank": float(races.winner_rank.median()),
    }


def bootstrap_difference(base: pd.DataFrame, candidate: pd.DataFrame, metric: str,
                         rng: np.random.Generator) -> dict:
    merged = base.merge(candidate, on="race_key", suffixes=("_base", "_candidate"))
    if len(merged) < 2:
        return {"metric": metric, "races": len(merged), "difference": np.nan,
                "ci95_low": np.nan, "ci95_high": np.nan}
    x = merged[f"{metric}_base"].to_numpy(dtype=float)
    y = merged[f"{metric}_candidate"].to_numpy(dtype=float)
    diff = y - x
    samples = np.empty(BOOTSTRAPS)
    n = len(merged)
    for i in range(BOOTSTRAPS):
        idx = rng.integers(0, n, n)
        samples[i] = np.mean(diff[idx])
    return {
        "metric": metric, "races": n, "difference": float(np.mean(diff)),
        "ci95_low": float(np.quantile(samples, 0.025)),
        "ci95_high": float(np.quantile(samples, 0.975)),
        "interval_excludes_zero": bool(
            np.quantile(samples, 0.025) > 0 or np.quantile(samples, 0.975) < 0
        ),
    }


def main():
    if not DATA_PATH.exists():
        raise SystemExit(f"Saknar {DATA_PATH}. Kör först merge_historical_features.py")

    df, groups = load_data()
    context = [c for c in CONTEXT_CANDIDATES if c in df.columns]
    base_features = groups["trainer"] + groups["driver"]
    horse_features = []
    for col in df.columns:
        if col.startswith("prior_"):
            values = pd.to_numeric(df[col], errors="coerce")
            if values.notna().any():
                df[col] = values
                horse_features.append(col)
    form_features = [c for c in FORM_CANDIDATES if c in horse_features]

    if not base_features or not context or not horse_features:
        raise SystemExit(
            f"Features saknas: bas={len(base_features)}, context={len(context)}, "
            f"häst={len(horse_features)}"
        )

    df["race_key"] = race_key(df)
    df["start_number"] = df["start_number"].fillna("").astype(str)
    df = df.sort_values(["race_date", "race_key", "start_number"]).copy()

    # Check duplicate race/runner keys before modelling. Exact duplicate records
    # are removed; conflicting records stop the experiment rather than bias it.
    key_cols = ["race_key", "start_number"]
    dup = df[df.duplicated(key_cols, keep=False)]
    exact_duplicates = 0
    if not dup.empty:
        conflicting = []
        for _, group in dup.groupby(key_cols, dropna=False):
            if len(group.drop(columns=["race_key"]).drop_duplicates()) > 1:
                conflicting.append(group[key_cols].iloc[0].tolist())
        if conflicting:
            raise SystemExit(
                "STOPP: motstridiga dubbletter för lopp/startnummer. "
                f"Exempel: {conflicting[:10]}"
            )
        exact_duplicates = len(dup) - dup[key_cols].drop_duplicates().shape[0]
        df = df.drop_duplicates(key_cols, keep="first").copy()

    variants = {
        "main_trainer_driver_context": base_features,
        "main_plus_all_horse_history": base_features + horse_features,
        "main_plus_horse_form": base_features + form_features,
    }
    categorical = context
    prediction_frames = {name: [] for name in variants}
    fold_rows = []

    for fold_start, fold_end in FOLDS:
        a, b = pd.Timestamp(fold_start), pd.Timestamp(fold_end)
        train = df[df.race_date < a].copy()
        test = df[(df.race_date >= a) & (df.race_date < b)].copy()
        if train.empty or test.empty or train.target_top3.nunique() < 2:
            print(f"HOPPAS ÖVER {fold_start}: otillräckliga träningsdata")
            continue

        # All three models see exactly the same rows and race identities.
        for variant, numeric in variants.items():
            features = numeric + categorical
            model = make_model(numeric, categorical)
            model.fit(train[features], train.target_top3)
            scored = test.copy()
            scored["prediction"] = model.predict_proba(scored[features])[:, 1]
            scored["variant"] = variant
            scored["fold"] = f"{fold_start}–{fold_end}"
            prediction_frames[variant].append(scored)
            metrics = add_rank_metrics(scored)
            rs = metrics.pop("race_stats")
            fold_rows.append({
                "variant": variant, "fold": f"{fold_start}–{fold_end}",
                "train_rows": len(train), "test_rows": len(test),
                "test_races": metrics.get("test_races", 0),
                "roc_auc": float(roc_auc_score(test.target_top3, scored.prediction)),
                "average_precision": float(average_precision_score(test.target_top3, scored.prediction)),
                "brier": float(brier_score_loss(test.target_top3, scored.prediction)),
                "log_loss": float(log_loss(test.target_top3, scored.prediction)),
                "top3_precision": metrics.get("top3_precision", np.nan),
                "winner_in_top3": metrics.get("winner_in_top3", np.nan),
                "winner_top1": metrics.get("winner_top1", np.nan),
                "median_winner_rank": metrics.get("median_winner_rank", np.nan),
                "feature_count": len(features),
            })

    if any(not prediction_frames[name] for name in variants):
        raise SystemExit("Minst en modellvariant saknar testprognoser.")

    combined = {
        name: pd.concat(frames, ignore_index=True)
        for name, frames in prediction_frames.items()
    }
    # Race-level metrics for paired comparisons; same winner/top3 labels per race.
    race_metrics = {}
    runner_exports = []
    for name, frame in combined.items():
        stats = add_rank_metrics(frame)["race_stats"]
        race_metrics[name] = stats.set_index("race_key")
        export = frame[[
            "race_key", "race_date", "race_id", "track", "start_number",
            "horse_name", "prediction", "target_top3", "current_finish_position",
            "fold"
        ]].copy()
        export["variant"] = name
        runner_exports.append(export)

    summary_rows = []
    for name, frame in combined.items():
        y = frame.target_top3
        stats = add_rank_metrics(frame)
        stats.pop("race_stats")
        summary_rows.append({
            "variant": name,
            "test_rows": len(frame),
            "test_races": stats["test_races"],
            "roc_auc": float(roc_auc_score(y, frame.prediction)),
            "average_precision": float(average_precision_score(y, frame.prediction)),
            "brier": float(brier_score_loss(y, frame.prediction)),
            "log_loss": float(log_loss(y, frame.prediction)),
            **{k: v for k, v in stats.items() if k != "test_races"},
            "feature_count": len(variants[name]) + len(categorical),
        })
    summary = pd.DataFrame(summary_rows)

    base_name = "main_trainer_driver_context"
    rng = np.random.default_rng(SEED)
    comparison_rows = []
    for candidate in ("main_plus_all_horse_history", "main_plus_horse_form"):
        for metric in ("top3_hits", "winner_in_top3", "winner_top1"):
            comparison_rows.append({
                "candidate": candidate,
                **bootstrap_difference(
                    race_metrics[base_name].reset_index(),
                    race_metrics[candidate].reset_index(),
                    metric, rng
                )
            })
    comparison = pd.DataFrame(comparison_rows)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(MODEL_DIR / "horse_history_experiment_summary.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(MODEL_DIR / "horse_history_experiment_folds.csv", index=False)
    comparison.to_csv(MODEL_DIR / "horse_history_paired_bootstrap.csv", index=False)
    pd.concat(runner_exports, ignore_index=True).to_csv(
        MODEL_DIR / "horse_history_experiment_predictions.csv", index=False
    )
    (MODEL_DIR / "horse_history_experiment_summary.json").write_text(
        json.dumps(summary_rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("=== TRAV-AI: PARAD TEST AV HÄSTHISTORIK ===")
    print(f"Rader efter filter: {len(df)} | loppnycklar: {df.race_key.nunique()}")
    print(f"Exakta dubblettrader borttagna: {exact_duplicates}")
    print(f"Basfeatures: {len(base_features)} | hästhistorik: {len(horse_features)} "
          f"| kompakt formgrupp: {len(form_features)} | context: {len(context)}")
    print("\n=== RESULTAT, SAMMA TESTLOPP ===")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== RESULTAT PER TIDSPERIOD ===")
    print(pd.DataFrame(fold_rows).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== PARAD BOOTSTRAP MOT HUVUDMODELLEN (95 % KI) ===")
    print(comparison.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print("\nSparat i models/: horse_history_experiment_summary.csv,")
    print("horse_history_experiment_folds.csv, horse_history_paired_bootstrap.csv,")
    print("horse_history_experiment_predictions.csv, horse_history_experiment_summary.json")
    print("Tolkning: positiv skillnad gynnar kandidaten för samtliga tre rankningsmått.")
    print("Historisk jämförelse; bevisar inte framtida träffsäkerhet eller lönsamhet.")
    print("Historikens datumgräns har tidigare granskats, men exakt källpubliceringstid är inte verifierad.")


if __name__ == "__main__":
    main()
