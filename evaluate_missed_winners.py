"""Analyze missed winners and track stability for the fixed Trav-AI main model.

Reuses the trainer+driver+context model and expanding windows from
evaluate_error_analysis.py. Horse-history columns are used only to describe
missed winners, not as model inputs. No database changes and no model selection.
Run: python evaluate_missed_winners.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_error_analysis import (
    DATA_PATH, MODEL_DIR, FOLDS, PREFIXES, load_data, make_model
)

HORSE_PREFIXES = ("prior_",)
MIN_TRACK_RACES = 30


def safe_mean(frame: pd.DataFrame, column: str):
    values = pd.to_numeric(frame[column], errors="coerce")
    return float(values.mean()) if values.notna().any() else np.nan


def main():
    if not DATA_PATH.exists():
        raise SystemExit(f"Saknar {DATA_PATH}. Kör först merge_historical_features.py")

    df, groups = load_data()
    trainer_driver_features = groups["trainer"] + groups["driver"]
    horse_features = [
        c for c in df.columns
        if c.startswith(HORSE_PREFIXES)
        and pd.to_numeric(df[c], errors="coerce").notna().any()
    ]
    categorical = [
        c for c in ("post_position", "distance", "start_method", "track")
        if c in df.columns
    ]

    predictions = []
    for fold_start, fold_end in FOLDS:
        a, b = pd.Timestamp(fold_start), pd.Timestamp(fold_end)
        train = df[df.race_date < a]
        test = df[(df.race_date >= a) & (df.race_date < b)].copy()
        if train.empty or test.empty or train.target_top3.nunique() < 2:
            continue
        model = make_model(trainer_driver_features, categorical)
        model.fit(train[trainer_driver_features + categorical], train.target_top3)
        test["prediction"] = model.predict_proba(
            test[trainer_driver_features + categorical]
        )[:, 1]
        test["fold"] = f"{fold_start}–{fold_end}"
        predictions.append(test)

    if not predictions:
        raise SystemExit("Inga testprognoser kunde skapas.")

    pred = pd.concat(predictions, ignore_index=True)
    race_rows = []
    for race_id, group in pred.groupby("race_id", sort=False):
        g = group.sort_values(["prediction", "start_number"], ascending=[False, True]).copy()
        g["model_rank"] = np.arange(1, len(g) + 1)
        winners = g[g.current_finish_position.eq(1)]
        if winners.empty:
            continue
        winner = winners.iloc[0].copy()
        winner["winner_model_rank"] = int(winners.model_rank.min())
        winner["winner_missed_top3"] = int(winner["winner_model_rank"] > 3)
        winner["winner_rank_group"] = (
            "missad_vinnare_rank_4_plus" if winner["winner_missed_top3"]
            else "vinnare_rank_1_3"
        )
        race_rows.append(winner)

    winners = pd.DataFrame(race_rows)
    if winners.empty:
        raise SystemExit("Hittade inga lopp med identifierad vinnare.")

    # Descriptive comparisons: the horse-history columns were not used by the model.
    candidate_horse_cols = [
        "prior_starts", "prior_wins", "prior_top3", "prior_win_rate",
        "prior_top3_rate", "days_since_last_start", "last5_prior_wins",
        "last10_prior_wins", "last10_prior_top3", "prior_90d_starts",
        "prior_90d_wins", "prior_90d_top3", "prior_90d_win_rate",
        "prior_90d_top3_rate", "prior_365d_starts", "prior_365d_wins",
        "prior_365d_top3", "prior_365d_win_rate", "prior_365d_top3_rate",
    ]
    horse_cols = [c for c in candidate_horse_cols if c in winners.columns]
    for col in horse_cols:
        winners[col] = pd.to_numeric(winners[col], errors="coerce")

    group_rows = []
    for group_name, frame in winners.groupby("winner_rank_group"):
        row = {
            "winner_group": group_name,
            "races": len(frame),
            "mean_model_probability": safe_mean(frame, "prediction"),
            "median_model_rank": safe_mean(frame, "winner_model_rank"),
        }
        for col in horse_cols:
            row[f"mean_{col}"] = safe_mean(frame, col)
        group_rows.append(row)
    horse_comparison = pd.DataFrame(group_rows)

    # Among all winners, isolate cases with weak horse record but strong people history.
    if {"prior_starts", "prior_win_rate"}.issubset(winners.columns):
        weak_horse = (
            winners["prior_starts"].fillna(0).lt(3)
            | winners["prior_win_rate"].fillna(0).lt(0.08)
        )
    else:
        weak_horse = pd.Series(False, index=winners.index)

    trainer_cols = [
        c for c in winners.columns
        if c.startswith(("trainer_prior_", "track_prior_", "horse_pair_prior_", "driver_pair_prior_"))
        and c.endswith(("_starts", "_wins", "_top3_rate", "_win_rate"))
    ]
    driver_cols = [
        c for c in winners.columns
        if c.startswith(("driver_prior_", "track_prior_", "method_prior_", "pair_prior_"))
        and c.endswith(("_starts", "_wins", "_top3_rate", "_win_rate"))
    ]
    # Use robust within-sample percentile ranks rather than arbitrary raw cutoffs.
    people_cols = list(dict.fromkeys(trainer_cols + driver_cols))
    people_strength = pd.Series(0.0, index=winners.index)
    people_count = 0
    for col in people_cols:
        values = pd.to_numeric(winners[col], errors="coerce")
        if values.notna().sum() >= 30:
            percentile = values.rank(pct=True)
            people_strength = people_strength.add(percentile.fillna(0), fill_value=0)
            people_count += 1
    if people_count:
        people_strength = people_strength / people_count
    winners["people_history_percentile_score"] = people_strength
    strong_people = winners["people_history_percentile_score"] >= winners[
        "people_history_percentile_score"
    ].quantile(0.75)
    winners["weak_horse_strong_people"] = (weak_horse & strong_people).astype(int)

    missed = winners[winners.winner_missed_top3.eq(1)].copy()
    missed = missed.sort_values(["prediction", "winner_model_rank"], ascending=[False, True])
    cols_to_show = [
        "race_date", "track", "distance", "start_method", "horse_name",
        "driver_name", "trainer_name", "winner_model_rank", "prediction",
        "prior_starts", "prior_wins", "prior_win_rate", "prior_top3_rate",
        "prior_90d_starts", "prior_90d_win_rate", "prior_365d_starts",
        "prior_365d_win_rate", "trainer_prior_starts", "trainer_prior_win_rate",
        "driver_prior_starts", "driver_prior_win_rate", "weak_horse_strong_people",
    ]
    cols_to_show = [c for c in cols_to_show if c in missed.columns]
    missed = missed[cols_to_show]

    # Track stability: same fixed model, each existing test fold reported separately.
    track_rows = []
    for (fold, track), frame in pred.groupby(["fold", "track"]):
        race_stats = []
        for race_id, race in frame.groupby("race_id"):
            ordered = race.sort_values(["prediction", "start_number"], ascending=[False, True])
            winner = ordered[ordered.current_finish_position.eq(1)]
            if winner.empty:
                continue
            race_stats.append({
                "winner_in_top3": int((winner.index.isin(ordered.head(3).index)).any()),
                "winner_top1": int((winner.index.isin(ordered.head(1).index)).any()),
                "top3_hits": int(ordered.head(3).target_top3.sum()),
            })
        if not race_stats:
            continue
        stats = pd.DataFrame(race_stats)
        track_rows.append({
            "fold": fold, "track": track, "races": len(stats),
            "winner_in_top3": stats.winner_in_top3.mean(),
            "winner_top1": stats.winner_top1.mean(),
            "top3_precision": stats.top3_hits.sum() / (3 * len(stats)),
            "small_sample": len(stats) < MIN_TRACK_RACES,
        })
    track_stability = pd.DataFrame(track_rows)
    if not track_stability.empty:
        track_stability = track_stability.sort_values(["track", "fold"])

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    winners.to_csv(MODEL_DIR / "missed_winner_all_winners.csv", index=False)
    missed.to_csv(MODEL_DIR / "missed_winner_cases.csv", index=False)
    horse_comparison.to_csv(MODEL_DIR / "missed_winner_horse_comparison.csv", index=False)
    track_stability.to_csv(MODEL_DIR / "track_stability_by_fold.csv", index=False)

    print("=== TRAV-AI: ANALYS AV MISSADE VINNARE ===")
    print(f"Identifierade vinnare: {len(winners)}")
    print(f"Vinnare rank 1–3: {(winners.winner_missed_top3 == 0).sum()}")
    print(f"Missade vinnare rank 4+: {(winners.winner_missed_top3 == 1).sum()}")
    print(f"Missade vinnare med svag hästhistorik + stark kusk/tränarhistorik: "
          f"{int(winners.weak_horse_strong_people.sum())}")
    print("\n=== HÄSTHISTORIK: VINNARE RANK 1–3 JÄMFÖRT MED MISSADE VINNARE ===")
    print(horse_comparison.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== MISSADE VINNARE: HÖGST MODELLSANNOLIKHET ===")
    print(missed.head(30).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== BANSTABILITET PER TESTFÖNSTER ===")
    print(track_stability.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nSparat i models/: missed_winner_all_winners.csv, missed_winner_cases.csv,")
    print("missed_winner_horse_comparison.csv, track_stability_by_fold.csv")
    print("Obs: detta är en efterhandsdiagnos. Hästhistorik används endast för beskrivning,")
    print("inte för modellens prognoser. Små ban-/periodgrupper ska inte övertolkas.")
    

if __name__ == "__main__":
    main()
