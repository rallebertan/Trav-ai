"""Race-relative feature experiment for Trav-AI.

Compares the frozen trainer+driver+context baseline with a model that also
receives within-race relative versions of selected trainer/driver history.
All transformations are computed separately inside each race, without labels.
The same chronological folds and race-level paired bootstrap are used.
Research only; no betting actions.
Run: python evaluate_race_relative.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from evaluate_error_analysis import DATA_PATH, MODEL_DIR, FOLDS, load_data, make_model

BOOTSTRAPS = 2000
SEED = 20261216
CONTEXT = ["post_position", "distance", "start_method", "track"]
EXCLUDED_PREFIXES = ("current_", "target_", "race_", "horse_", "driver_name", "trainer_name")


def race_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, race in frame.groupby("race_key", sort=False):
        ordered = race.sort_values(["prediction", "start_number"], ascending=[False, True])
        winners = ordered[ordered.current_finish_position.eq(1)]
        if winners.empty:
            continue
        winner_rank = int(np.flatnonzero(ordered.index.to_numpy() == winners.index[0])[0]) + 1
        chosen = ordered.head(min(3, len(ordered)))
        rows.append({
            "race_key": key,
            "top3_hits": int(chosen.target_top3.sum()),
            "winner_in_top3": int(winner_rank <= 3),
            "winner_top1": int(winner_rank == 1),
            "winner_rank": winner_rank,
            "field_size": len(ordered),
            "top1_probability": float(ordered.prediction.iloc[0]),
            "top2_probability": float(ordered.prediction.iloc[1]) if len(ordered) > 1 else np.nan,
        })
    return pd.DataFrame(rows)


def paired_bootstrap(base: pd.DataFrame, candidate: pd.DataFrame, metric: str, rng):
    joined = base.merge(candidate, on="race_key", suffixes=("_base", "_candidate"))
    diff = (joined[f"{metric}_candidate"] - joined[f"{metric}_base"]).to_numpy(float)
    if len(diff) == 0:
        return {"races": 0, "difference": np.nan, "ci95_low": np.nan,
                "ci95_high": np.nan, "interval_excludes_zero": False}
    draws = np.empty(BOOTSTRAPS)
    for i in range(BOOTSTRAPS):
        draws[i] = diff[rng.integers(0, len(diff), len(diff))].mean()
    low, high = np.quantile(draws, [0.025, 0.975])
    return {"races": len(diff), "difference": float(diff.mean()),
            "ci95_low": float(low), "ci95_high": float(high),
            "interval_excludes_zero": bool(low > 0 or high < 0)}


def main():
    if not DATA_PATH.exists():
        raise SystemExit(f"Saknar {DATA_PATH}. Kör först merge_historical_features.py")
    df, groups = load_data()
    base_features = list(dict.fromkeys(groups["trainer"] + groups["driver"]))
    categorical = [c for c in CONTEXT if c in df.columns]
    if not base_features or not categorical:
        raise SystemExit("Huvudmodellens features saknas.")

    df["race_key"] = (
        df["race_date"].dt.strftime("%Y-%m-%d").fillna("")
        + "|" + df["track"].astype(str) + "|" + df["race_id"].astype(str)
    )
    df["start_number"] = df["start_number"].fillna("").astype(str)
    dup = df[df.duplicated(["race_key", "start_number"], keep=False)]
    if not dup.empty:
        for _, g in dup.groupby(["race_key", "start_number"], dropna=False):
            if len(g.drop(columns=["race_key"]).drop_duplicates()) > 1:
                raise SystemExit("STOPP: motstridiga dubbletter av startnummer inom lopp.")
        df = df.drop_duplicates(["race_key", "start_number"], keep="first").copy()

    # Pick a small, interpretable set of overall trainer/driver history rates.
    # No current-race outcome, odds, or future information is used.
    preferred = [
        "driver_prior_starts", "driver_prior_win_rate", "driver_prior_top3_rate",
        "driver_prior_90d_win_rate", "driver_prior_365d_win_rate",
        "trainer_prior_starts", "trainer_prior_win_rate", "trainer_prior_top3_rate",
        "trainer_prior_90d_win_rate", "trainer_prior_365d_win_rate",
    ]
    relative_sources = [c for c in preferred if c in base_features]
    if not relative_sources:
        # Fallback: first numeric overall trainer/driver features, excluding IDs.
        relative_sources = [
            c for c in base_features
            if (c.startswith("driver_prior_") or c.startswith("trainer_prior_"))
            and any(token in c for token in ("starts", "win_rate", "top3_rate"))
            and not any(token in c for token in ("_90d_", "_365d_"))
        ][:10]
    if not relative_sources:
        raise SystemExit("Hittade inga lämpliga historikfält för lopp-relativa features.")

    # Relative values are computed using only the starters in the same race.
    # Centering and percentile rank help distinguish a strong entrant from
    # the actual field, not just from the population average.
    relative_cols = []
    grouped = df.groupby("race_key", sort=False)
    for col in relative_sources:
        numeric = pd.to_numeric(df[col], errors="coerce")
        mean = numeric.groupby(df["race_key"]).transform("mean")
        rank = numeric.groupby(df["race_key"]).rank(method="average", pct=True)
        centered_name = f"race_rel_center__{col}"
        rank_name = f"race_rel_rank__{col}"
        df[centered_name] = numeric - mean
        df[rank_name] = rank
        relative_cols.extend([centered_name, rank_name])

    variants = {
        "main_baseline": base_features,
        "main_plus_race_relative": base_features + relative_cols,
    }
    predictions = {name: [] for name in variants}
    fold_rows = []

    for fold_start, fold_end in FOLDS:
        a, b = pd.Timestamp(fold_start), pd.Timestamp(fold_end)
        train = df[df.race_date < a]
        test = df[(df.race_date >= a) & (df.race_date < b)].copy()
        if train.empty or test.empty or train.target_top3.nunique() < 2:
            continue
        for name, features in variants.items():
            model = make_model(features, categorical)
            model.fit(train[features + categorical], train.target_top3)
            scored = test.copy()
            scored["prediction"] = model.predict_proba(scored[features + categorical])[:, 1]
            scored["fold"] = f"{fold_start}–{fold_end}"
            predictions[name].append(scored)
            races = race_metrics(scored)
            fold_rows.append({
                "variant": name, "fold": f"{fold_start}–{fold_end}",
                "train_rows": len(train), "test_rows": len(test),
                "test_races": len(races),
                "roc_auc": roc_auc_score(test.target_top3, scored.prediction),
                "average_precision": average_precision_score(test.target_top3, scored.prediction),
                "brier": brier_score_loss(test.target_top3, scored.prediction),
                "log_loss": log_loss(test.target_top3, scored.prediction),
                "top3_precision": races.top3_hits.sum() / (3 * len(races)),
                "winner_in_top3": races.winner_in_top3.mean(),
                "winner_top1": races.winner_top1.mean(),
                "features": len(features) + len(categorical),
            })

    if any(not v for v in predictions.values()):
        raise SystemExit("Saknar testprognoser för minst en variant.")

    summaries, race_tables = [], {}
    for name, frames in predictions.items():
        scored = pd.concat(frames, ignore_index=True)
        races = race_metrics(scored)
        race_tables[name] = races
        summaries.append({
            "variant": name, "test_rows": len(scored), "test_races": len(races),
            "roc_auc": roc_auc_score(scored.target_top3, scored.prediction),
            "average_precision": average_precision_score(scored.target_top3, scored.prediction),
            "brier": brier_score_loss(scored.target_top3, scored.prediction),
            "log_loss": log_loss(scored.target_top3, scored.prediction),
            "top3_precision": races.top3_hits.sum() / (3 * len(races)),
            "winner_in_top3": races.winner_in_top3.mean(),
            "winner_top1": races.winner_top1.mean(),
            "features": len(variants[name]) + len(categorical),
        })

    rng = np.random.default_rng(SEED)
    comparisons = []
    base_races = race_tables["main_baseline"]
    candidate_races = race_tables["main_plus_race_relative"]
    for metric in ("top3_hits", "winner_in_top3", "winner_top1"):
        comparisons.append({"candidate": "main_plus_race_relative", "metric": metric,
                            **paired_bootstrap(base_races, candidate_races, metric, rng)})

    # Within-race normalization (p_i / sum(p)) cannot change the ordering,
    # because every runner in a race is divided by the same positive number.
    base_scored = pd.concat(predictions["main_baseline"], ignore_index=True)
    base_scored["race_probability_sum"] = base_scored.groupby("race_key").prediction.transform("sum")
    base_scored["normalized_race_probability"] = (
        base_scored.prediction / base_scored.race_probability_sum.clip(lower=1e-12)
    )
    raw_rank = base_scored.groupby("race_key").prediction.rank(method="first", ascending=False)
    normalized_rank = base_scored.groupby("race_key").normalized_race_probability.rank(
        method="first", ascending=False
    )
    normalization_changed_rankings = int((raw_rank != normalized_rank).sum())

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summaries).to_csv(MODEL_DIR / "race_relative_summary.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(MODEL_DIR / "race_relative_folds.csv", index=False)
    pd.DataFrame(comparisons).to_csv(MODEL_DIR / "race_relative_bootstrap.csv", index=False)
    (MODEL_DIR / "race_relative_summary.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("=== TRAV-AI: LOPPSRELATIV RANKNING ===")
    print(f"Testdata: {len(df)} starter | {df.race_key.nunique()} lopp")
    print(f"Grundfeatures: {len(base_features)} | lopp-relativa källfält: {len(relative_sources)}")
    print(f"Nya lopp-relativa features: {len(relative_cols)}")
    print("Källfält: " + ", ".join(relative_sources))
    print("\n=== RESULTAT, SAMMA TESTLOPP ===")
    print(pd.DataFrame(summaries).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== RESULTAT PER TIDSPERIOD ===")
    print(pd.DataFrame(fold_rows).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== PARAD BOOTSTRAP (95 % KI) ===")
    print(pd.DataFrame(comparisons).to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print("\n=== KONTROLL AV NORMALISERING ===")
    print(f"Starter vars rangordning ändrades av p/summa(p): {normalization_changed_rankings}")
    print("Normalisering ändrar sannolikhetsskalan, inte ordningen inom loppet.")
    print("\nSparat: models/race_relative_summary.csv, race_relative_folds.csv,")
    print("race_relative_bootstrap.csv, race_relative_summary.json")
    print("Historisk utvärdering; ingen garanti för framtida resultat eller lönsamhet.")
    print("Källpubliceringstid för ATG-fälten är inte verifierad.")


if __name__ == "__main__":
    main()
