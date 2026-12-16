"""Focused combinations test for race-relative ranking features.

Tests whether centered driver/trainer history adds value beyond within-race
percentile ranks. Uses identical chronological folds and race-level paired
bootstrap. Research only; does not change the production/main model.
Run: python evaluate_race_relative_combinations.py
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from evaluate_error_analysis import DATA_PATH, MODEL_DIR, FOLDS, load_data, make_model

BOOTSTRAPS = 2000
SEED = 20261216
CONTEXT = ["post_position", "distance", "start_method", "track"]
SOURCES = {
    "driver": [
        "driver_prior_starts", "driver_prior_win_rate", "driver_prior_top3_rate",
        "driver_prior_90d_win_rate", "driver_prior_365d_win_rate",
    ],
    "trainer": [
        "trainer_prior_starts", "trainer_prior_win_rate", "trainer_prior_top3_rate",
        "trainer_prior_90d_win_rate", "trainer_prior_365d_win_rate",
    ],
}


def race_metrics(frame):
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
        })
    return pd.DataFrame(rows)


def paired_bootstrap(reference, candidate, metric, rng):
    joined = reference.merge(candidate, on="race_key", suffixes=("_reference", "_candidate"))
    differences = (
        joined[f"{metric}_candidate"] - joined[f"{metric}_reference"]
    ).to_numpy(float)
    draws = np.empty(BOOTSTRAPS)
    for i in range(BOOTSTRAPS):
        draws[i] = differences[rng.integers(0, len(differences), len(differences))].mean()
    low, high = np.quantile(draws, [0.025, 0.975])
    return {
        "races": len(differences),
        "difference": float(differences.mean()),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "interval_excludes_zero": bool(low > 0 or high < 0),
    }


def main():
    if not DATA_PATH.exists():
        raise SystemExit(f"Saknar {DATA_PATH}. Kör först merge_historical_features.py")
    df, groups = load_data()
    base = list(dict.fromkeys(groups["trainer"] + groups["driver"]))
    categorical = [c for c in CONTEXT if c in df.columns]
    if not base or not categorical:
        raise SystemExit("Huvudmodellens indata saknas.")

    df["race_key"] = (
        df["race_date"].dt.strftime("%Y-%m-%d").fillna("")
        + "|" + df["track"].astype(str) + "|" + df["race_id"].astype(str)
    )
    df["start_number"] = df["start_number"].fillna("").astype(str)
    dup = df[df.duplicated(["race_key", "start_number"], keep=False)]
    if not dup.empty:
        for _, group in dup.groupby(["race_key", "start_number"], dropna=False):
            if len(group.drop(columns=["race_key"]).drop_duplicates()) > 1:
                raise SystemExit("STOPP: motstridiga dubbletter inom lopp.")
        df = df.drop_duplicates(["race_key", "start_number"], keep="first").copy()

    sources = {
        group: [col for col in columns if col in base]
        for group, columns in SOURCES.items()
    }
    if any(not cols for cols in sources.values()):
        raise SystemExit(f"Saknar förväntade historikfält: {sources}")

    additions = {}
    for group, columns in sources.items():
        for col in columns:
            values = pd.to_numeric(df[col], errors="coerce")
            mean = values.groupby(df.race_key).transform("mean")
            additions[f"rel_center__{col}"] = values - mean
            additions[f"rel_rank__{col}"] = values.groupby(df.race_key).rank(
                method="average", pct=True
            )
    df = pd.concat([df, pd.DataFrame(additions, index=df.index)], axis=1)

    driver_center = [f"rel_center__{c}" for c in sources["driver"]]
    trainer_center = [f"rel_center__{c}" for c in sources["trainer"]]
    all_rank = [f"rel_rank__{c}" for cols in sources.values() for c in cols]
    all_center = driver_center + trainer_center

    variants = {
        "rank_only": all_rank,
        "rank_plus_driver_center": all_rank + driver_center,
        "rank_plus_trainer_center": all_rank + trainer_center,
        "rank_plus_all_center": all_rank + all_center,
    }
    predictions = {name: [] for name in variants}
    fold_rows = []

    for start, end in FOLDS:
        a, b = pd.Timestamp(start), pd.Timestamp(end)
        train = df[df.race_date < a]
        test = df[(df.race_date >= a) & (df.race_date < b)].copy()
        if train.empty or test.empty or train.target_top3.nunique() < 2:
            continue
        for name, relative_features in variants.items():
            features = base + relative_features
            model = make_model(features, categorical)
            model.fit(train[features + categorical], train.target_top3)
            scored = test.copy()
            scored["prediction"] = model.predict_proba(
                scored[features + categorical]
            )[:, 1]
            scored["fold"] = f"{start}–{end}"
            predictions[name].append(scored)
            races = race_metrics(scored)
            fold_rows.append({
                "variant": name,
                "fold": f"{start}–{end}",
                "train_rows": len(train),
                "test_rows": len(test),
                "test_races": len(races),
                "roc_auc": roc_auc_score(test.target_top3, scored.prediction),
                "average_precision": average_precision_score(test.target_top3, scored.prediction),
                "brier": brier_score_loss(test.target_top3, scored.prediction),
                "log_loss": log_loss(test.target_top3, scored.prediction),
                "top3_precision": races.top3_hits.sum() / (3 * len(races)),
                "winner_in_top3": races.winner_in_top3.mean(),
                "winner_top1": races.winner_top1.mean(),
                "feature_count": len(features) + len(categorical),
            })

    summaries, race_tables = [], {}
    for name, frames in predictions.items():
        if not frames:
            raise SystemExit(f"Inga testprognoser för {name}")
        scored = pd.concat(frames, ignore_index=True)
        races = race_metrics(scored)
        race_tables[name] = races
        summaries.append({
            "variant": name,
            "test_rows": len(scored),
            "test_races": len(races),
            "roc_auc": roc_auc_score(scored.target_top3, scored.prediction),
            "average_precision": average_precision_score(scored.target_top3, scored.prediction),
            "brier": brier_score_loss(scored.target_top3, scored.prediction),
            "log_loss": log_loss(scored.target_top3, scored.prediction),
            "top3_precision": races.top3_hits.sum() / (3 * len(races)),
            "winner_in_top3": races.winner_in_top3.mean(),
            "winner_top1": races.winner_top1.mean(),
            "feature_count": len(base) + len(variants[name]) + len(categorical),
        })

    rng = np.random.default_rng(SEED)
    comparisons = []
    reference = race_tables["rank_only"]
    for name in variants:
        if name == "rank_only":
            continue
        for metric in ("top3_hits", "winner_in_top3", "winner_top1"):
            comparisons.append({
                "variant": name,
                "metric": metric,
                **paired_bootstrap(reference, race_tables[name], metric, rng),
            })

    summary_df = pd.DataFrame(summaries)
    folds_df = pd.DataFrame(fold_rows)
    bootstrap_df = pd.DataFrame(comparisons)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(MODEL_DIR / "race_relative_combinations_summary.csv", index=False)
    folds_df.to_csv(MODEL_DIR / "race_relative_combinations_folds.csv", index=False)
    bootstrap_df.to_csv(MODEL_DIR / "race_relative_combinations_bootstrap.csv", index=False)
    (MODEL_DIR / "race_relative_combinations.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("=== TRAV-AI: RANGORDNING + RELATIVA TILLÄGG ===")
    print(f"Teststarter: {sum(len(x) for x in predictions['rank_only'])}")
    print(f"Grundfeatures: {len(base)} | rangfeatures: {len(all_rank)}")
    print("\n=== SAMMANFATTNING, SAMMA TESTLOPP ===")
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== RESULTAT PER TIDSPERIOD ===")
    print(folds_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== PARAD BOOTSTRAP MOT RANGORDNING ENSAM (95 % KI) ===")
    print(bootstrap_df.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print("\nSparat: models/race_relative_combinations_summary.csv,")
    print("race_relative_combinations_folds.csv, race_relative_combinations_bootstrap.csv")
    print("Historisk analys; ingen garanti för framtida resultat eller lönsamhet.")
    print("ATG-källdata publiceringstid är inte verifierad.")


if __name__ == "__main__":
    main()
