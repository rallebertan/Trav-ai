"""Ablation of race-relative trainer/driver features.

Compares the frozen baseline against driver-only, trainer-only, rank-only,
centered-only and combined race-relative feature groups on identical time folds.
Historical research only.
Run: python evaluate_race_relative_ablation.py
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


def bootstrap_diff(base, candidate, metric, rng):
    joined = base.merge(candidate, on="race_key", suffixes=("_base", "_candidate"))
    diffs = (joined[f"{metric}_candidate"] - joined[f"{metric}_base"]).to_numpy(float)
    draws = np.empty(BOOTSTRAPS)
    for i in range(BOOTSTRAPS):
        draws[i] = diffs[rng.integers(0, len(diffs), len(diffs))].mean()
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {
        "races": len(diffs), "difference": float(diffs.mean()),
        "ci95_low": float(lo), "ci95_high": float(hi),
        "interval_excludes_zero": bool(lo > 0 or hi < 0),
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
        for _, g in dup.groupby(["race_key", "start_number"], dropna=False):
            if len(g.drop(columns=["race_key"]).drop_duplicates()) > 1:
                raise SystemExit("STOPP: motstridiga dubbletter inom lopp.")
        df = df.drop_duplicates(["race_key", "start_number"], keep="first").copy()

    sources = {
        group: [c for c in cols if c in base]
        for group, cols in SOURCES.items()
    }
    sources = {k: v for k, v in sources.items() if v}
    if set(sources) != {"driver", "trainer"}:
        raise SystemExit(f"Saknar förväntade källfält: {sources}")

    # Construct relative features only from current field membership and
    # historical inputs. No current race result or future data is referenced.
    new_columns = {}
    for group, cols in sources.items():
        for col in cols:
            values = pd.to_numeric(df[col], errors="coerce")
            mean = values.groupby(df.race_key).transform("mean")
            new_columns[f"rel_center__{col}"] = values - mean
            new_columns[f"rel_rank__{col}"] = values.groupby(df.race_key).rank(
                method="average", pct=True
            )
    df = pd.concat([df, pd.DataFrame(new_columns, index=df.index)], axis=1)

    driver_cols = [c for c in df.columns if c.startswith("rel_") and c.endswith(tuple(
        f"__{source}" for source in sources["driver"]
    ))]
    trainer_cols = [c for c in df.columns if c.startswith("rel_") and c.endswith(tuple(
        f"__{source}" for source in sources["trainer"]
    ))]
    rank_cols = [c for c in new_columns if c.startswith("rel_rank__")]
    center_cols = [c for c in new_columns if c.startswith("rel_center__")]

    variants = {
        "main_baseline": [],
        "driver_relative_only": driver_cols,
        "trainer_relative_only": trainer_cols,
        "relative_rank_only": rank_cols,
        "relative_center_only": center_cols,
        "all_relative_combined": list(new_columns),
    }
    predictions = {name: [] for name in variants}
    fold_rows = []

    for start, end in FOLDS:
        a, b = pd.Timestamp(start), pd.Timestamp(end)
        train = df[df.race_date < a]
        test = df[(df.race_date >= a) & (df.race_date < b)].copy()
        if train.empty or test.empty or train.target_top3.nunique() < 2:
            continue
        for name, additions in variants.items():
            features = base + additions
            model = make_model(features, categorical)
            model.fit(train[features + categorical], train.target_top3)
            scored = test.copy()
            scored["prediction"] = model.predict_proba(scored[features + categorical])[:, 1]
            scored["fold"] = f"{start}–{end}"
            predictions[name].append(scored)
            races = race_metrics(scored)
            fold_rows.append({
                "variant": name, "fold": f"{start}–{end}",
                "train_rows": len(train), "test_rows": len(test),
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
            "variant": name, "test_rows": len(scored), "test_races": len(races),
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
    base_races = race_tables["main_baseline"]
    for name in variants:
        if name == "main_baseline":
            continue
        for metric in ("top3_hits", "winner_in_top3", "winner_top1"):
            comparisons.append({
                "variant": name, "metric": metric,
                **bootstrap_diff(base_races, race_tables[name], metric, rng),
            })

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    summary_df = pd.DataFrame(summaries)
    folds_df = pd.DataFrame(fold_rows)
    bootstrap_df = pd.DataFrame(comparisons)
    summary_df.to_csv(MODEL_DIR / "race_relative_ablation_summary.csv", index=False)
    folds_df.to_csv(MODEL_DIR / "race_relative_ablation_folds.csv", index=False)
    bootstrap_df.to_csv(MODEL_DIR / "race_relative_ablation_bootstrap.csv", index=False)
    (MODEL_DIR / "race_relative_ablation.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("=== TRAV-AI: ABLATION AV LOPPSRELATIVA FEATURES ===")
    print(f"Testdata: {sum(len(x) for x in predictions['main_baseline'])} starter")
    print(f"Grundfeatures: {len(base)} | kuskfält: {len(sources['driver'])} | tränarfält: {len(sources['trainer'])}")
    print("\n=== SAMMANFATTNING, SAMMA TESTLOPP ===")
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== RESULTAT PER TIDSPERIOD ===")
    print(folds_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== PARAD BOOTSTRAP MOT HUVUDMODELLEN (95 % KI) ===")
    print(bootstrap_df.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print("\nSparat: models/race_relative_ablation_summary.csv,")
    print("race_relative_ablation_folds.csv, race_relative_ablation_bootstrap.csv")
    print("Historisk utvärdering; ingen garanti för framtida resultat eller lönsamhet.")
    print("ATG-källdata publiceringstid är inte verifierad.")


if __name__ == "__main__":
    main()
