"""Paired interaction-feature experiment for Trav-AI.

Frozen baseline: trainer + driver + context.
Candidates test driver performance at current track/method, trainer-driver
combination history, and recent-vs-long-term form changes. A combined candidate
is also included. All use identical rows and chronological folds.
Run: python evaluate_interaction_features.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from evaluate_error_analysis import DATA_PATH, MODEL_DIR, FOLDS, load_data, make_model

CONTEXT = ("post_position", "distance", "start_method", "track")
BOOTSTRAPS = 2000
SEED = 20261216


def numeric_features(df, prefixes):
    cols = []
    for col in df.columns:
        if col.startswith(prefixes):
            values = pd.to_numeric(df[col], errors="coerce")
            if values.notna().any():
                df[col] = values
                cols.append(col)
    return cols


def make_race_metrics(frame):
    rows = []
    for race_key, race in frame.groupby("race_key", sort=False):
        ordered = race.sort_values(["prediction", "start_number"], ascending=[False, True])
        selected = ordered.head(min(3, len(ordered)))
        winners = ordered[ordered.current_finish_position.eq(1)]
        if winners.empty:
            continue
        winner_idx = winners.index[0]
        rank = int(np.flatnonzero(ordered.index.to_numpy() == winner_idx)[0]) + 1
        rows.append({
            "race_key": race_key,
            "top3_hits": int(selected.target_top3.sum()),
            "selected": len(selected),
            "winner_in_top3": int(rank <= 3),
            "winner_top1": int(rank == 1),
        })
    return pd.DataFrame(rows)


def paired_bootstrap(base, candidate, metric, rng):
    merged = base.merge(candidate, on="race_key", suffixes=("_base", "_candidate"))
    if len(merged) < 2:
        return {"races": len(merged), "difference": np.nan,
                "ci95_low": np.nan, "ci95_high": np.nan, "interval_excludes_zero": False}
    diff = (merged[f"{metric}_candidate"] - merged[f"{metric}_base"]).to_numpy(float)
    samples = np.empty(BOOTSTRAPS)
    for i in range(BOOTSTRAPS):
        idx = rng.integers(0, len(diff), len(diff))
        samples[i] = diff[idx].mean()
    low, high = np.quantile(samples, [0.025, 0.975])
    return {
        "races": len(diff), "difference": float(diff.mean()),
        "ci95_low": float(low), "ci95_high": float(high),
        "interval_excludes_zero": bool(low > 0 or high < 0),
    }


def main():
    if not DATA_PATH.exists():
        raise SystemExit(f"Saknar {DATA_PATH}. Kör först merge_historical_features.py")
    df, groups = load_data()
    context = [c for c in CONTEXT if c in df.columns]
    base = list(dict.fromkeys(groups["trainer"] + groups["driver"]))

    # Context-specific driver history, kept distinct from trainer-track history.
    driver_track = numeric_features(df, ("track_prior_",))
    driver_method = numeric_features(df, ("method_prior_",))
    trainer_driver_pair = numeric_features(df, ("driver_pair_prior_",))

    # Compare recent 90-day rates with the longer 365-day baseline. Require
    # minimum exposure in both windows; otherwise leave the delta missing.
    delta_sources = [
        ("driver_prior_90d_win_rate", "driver_prior_365d_win_rate", "driver_win_rate_delta_90v365",
         "driver_prior_90d_starts", "driver_prior_365d_starts"),
        ("driver_prior_90d_top3_rate", "driver_prior_365d_top3_rate", "driver_top3_rate_delta_90v365",
         "driver_prior_90d_starts", "driver_prior_365d_starts"),
        ("trainer_prior_90d_win_rate", "trainer_prior_365d_win_rate", "trainer_win_rate_delta_90v365",
         "trainer_prior_90d_starts", "trainer_prior_365d_starts"),
        ("trainer_prior_90d_top3_rate", "trainer_prior_365d_top3_rate", "trainer_top3_rate_delta_90v365",
         "trainer_prior_90d_starts", "trainer_prior_365d_starts"),
    ]
    delta_cols = []
    for recent, longterm, output, recent_n, longterm_n in delta_sources:
        required = (recent, longterm, recent_n, longterm_n)
        if all(c in df.columns for c in required):
            values = pd.to_numeric(df[recent], errors="coerce") - pd.to_numeric(df[longterm], errors="coerce")
            enough = (
                pd.to_numeric(df[recent_n], errors="coerce").ge(3)
                & pd.to_numeric(df[longterm_n], errors="coerce").ge(5)
            )
            df[output] = values.where(enough)
            delta_cols.append(output)

    if not base or not context:
        raise SystemExit(f"Basfeatures saknas: base={len(base)}, context={len(context)}")
    variants = {
        "main_baseline": [],
        "driver_track_method": driver_track + driver_method,
        "trainer_driver_pair": trainer_driver_pair,
        "recent_vs_longterm_form": delta_cols,
        "all_interactions_combined": driver_track + driver_method + trainer_driver_pair + delta_cols,
    }
    variants = {k: list(dict.fromkeys(v)) for k, v in variants.items()}
    for name in ("driver_track_method", "trainer_driver_pair", "recent_vs_longterm_form",
                 "all_interactions_combined"):
        if not variants[name]:
            print(f"VARNING: {name} saknar tillgängliga extrafeatures.")

    # Use date + track + race_id as a robust race identity.
    df["race_key"] = (
        df["race_date"].dt.strftime("%Y-%m-%d").fillna("")
        + "|" + df["track"].astype(str) + "|" + df["race_id"].astype(str)
    )
    df["start_number"] = df["start_number"].fillna("").astype(str)
    dup = df[df.duplicated(["race_key", "start_number"], keep=False)]
    if not dup.empty:
        conflicts = []
        for key, group in dup.groupby(["race_key", "start_number"], dropna=False):
            if len(group.drop(columns=["race_key"]).drop_duplicates()) > 1:
                conflicts.append(key)
        if conflicts:
            raise SystemExit(f"STOPP: motstridiga dubbletter: {conflicts[:10]}")
        df = df.drop_duplicates(["race_key", "start_number"], keep="first").copy()

    prediction_frames = {name: [] for name in variants}
    fold_rows = []
    categorical = context
    for fold_start, fold_end in FOLDS:
        a, b = pd.Timestamp(fold_start), pd.Timestamp(fold_end)
        train = df[df.race_date < a]
        test = df[(df.race_date >= a) & (df.race_date < b)].copy()
        if train.empty or test.empty or train.target_top3.nunique() < 2:
            continue
        for name, additions in variants.items():
            features = list(dict.fromkeys(base + additions))
            model = make_model(features, categorical)
            model.fit(train[features + categorical], train.target_top3)
            scored = test.copy()
            scored["prediction"] = model.predict_proba(scored[features + categorical])[:, 1]
            scored["fold"] = f"{fold_start}–{fold_end}"
            prediction_frames[name].append(scored)
            race_metrics = make_race_metrics(scored)
            fold_rows.append({
                "variant": name, "fold": f"{fold_start}–{fold_end}",
                "train_rows": len(train), "test_rows": len(test),
                "test_races": len(race_metrics),
                "roc_auc": roc_auc_score(test.target_top3, scored.prediction),
                "average_precision": average_precision_score(test.target_top3, scored.prediction),
                "brier": brier_score_loss(test.target_top3, scored.prediction),
                "log_loss": log_loss(test.target_top3, scored.prediction),
                "top3_precision": race_metrics.top3_hits.sum() / race_metrics.selected.sum(),
                "winner_in_top3": race_metrics.winner_in_top3.mean(),
                "winner_top1": race_metrics.winner_top1.mean(),
                "extra_features": len(additions),
            })

    if any(not values for values in prediction_frames.values()):
        raise SystemExit("Minst en variant saknar testprognoser.")
    summaries, race_tables = [], {}
    for name, frames in prediction_frames.items():
        scored = pd.concat(frames, ignore_index=True)
        races = make_race_metrics(scored)
        race_tables[name] = races
        summaries.append({
            "variant": name, "test_rows": len(scored), "test_races": len(races),
            "roc_auc": roc_auc_score(scored.target_top3, scored.prediction),
            "average_precision": average_precision_score(scored.target_top3, scored.prediction),
            "brier": brier_score_loss(scored.target_top3, scored.prediction),
            "log_loss": log_loss(scored.target_top3, scored.prediction),
            "top3_precision": races.top3_hits.sum() / races.selected.sum(),
            "winner_in_top3": races.winner_in_top3.mean(),
            "winner_top1": races.winner_top1.mean(),
            "extra_features": len(variants[name]),
        })
    summary = pd.DataFrame(summaries)
    folds = pd.DataFrame(fold_rows)

    rng = np.random.default_rng(SEED)
    comparisons = []
    base_races = race_tables["main_baseline"]
    for name in list(variants)[1:]:
        for metric in ("top3_hits", "winner_in_top3", "winner_top1"):
            comparisons.append({
                "candidate": name, "metric": metric,
                **paired_bootstrap(base_races, race_tables[name], metric, rng),
            })
    comparison = pd.DataFrame(comparisons)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(MODEL_DIR / "interaction_feature_summary.csv", index=False)
    folds.to_csv(MODEL_DIR / "interaction_feature_folds.csv", index=False)
    comparison.to_csv(MODEL_DIR / "interaction_feature_bootstrap.csv", index=False)
    (MODEL_DIR / "interaction_feature_summary.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("=== TRAV-AI: TEST AV SAMSPELSFEATURES ===")
    print(f"Testdata: {len(df)} starter | {df.race_key.nunique()} loppnycklar")
    print(f"Basfeatures: {len(base)} | context: {len(context)}")
    print(f"Kusk bana: {len(driver_track)} | kusk startmetod: {len(driver_method)}")
    print(f"Tränare+kusk-par: {len(trainer_driver_pair)} | formdifferenser: {len(delta_cols)}")
    print("\n=== RESULTAT, SAMMA TESTPERIODER ===")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== RESULTAT PER TIDSPERIOD ===")
    print(folds.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== PARAD BOOTSTRAP MOT HUVUDMODELLEN (95 % KI) ===")
    print(comparison.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print("\nSparat i models/: interaction_feature_summary.csv,")
    print("interaction_feature_folds.csv, interaction_feature_bootstrap.csv,")
    print("interaction_feature_summary.json")
    print("Positiv skillnad gynnar kandidaten. Detta är historisk utvärdering,")
    print("inte bevis för framtida träffsäkerhet, lönsamhet eller källpubliceringstid.")


if __name__ == "__main__":
    main()
