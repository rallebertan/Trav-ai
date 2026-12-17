"""Leakage-safe opponent-quality experiment for Trav-AI.

For each historical start, estimates the strength of the other horses in that
race using only each opponent's own pre-race record at that historical date.
For a current start, summarizes opponent strength from the horse's previous
races (strictly earlier calendar dates). No current/future results or odds are
used as features. Does not change the live model or locked predictions.

Run after rebuilding/merging historical features:
  python evaluate_opponent_quality.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, brier_score_loss, log_loss, roc_auc_score,
)

from evaluate_error_analysis import (
    DATA_PATH, MODEL_DIR, FOLDS, PREFIXES, load_data, make_model
)

CONTEXT = ["post_position", "distance", "start_method", "track"]
BOOTSTRAPS = 500
SEED = 20261217
OPPONENT_FEATURES = [
    "opponent_strength_last3",
    "opponent_strength_last5",
    "opponent_strength_trend",
    "opponent_strength_best_last5",
    "opponent_history_races",
]


def add_opponent_features(df: pd.DataFrame) -> pd.DataFrame:
    required = {
        "race_id", "start_number", "horse_id", "race_date",
        "prior_starts", "prior_top3",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise SystemExit("Saknar kolumner för motståndaranalys: " + ", ".join(missing))

    out = df.copy()
    for col in ("prior_starts", "prior_top3"):
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0)

    # Independently audit the source history boundary. build_historical_features.py
    # records the latest date used for each horse's historical aggregates.
    if "horse_max_history_date" not in out.columns:
        raise SystemExit("Läckagekontroll: saknar horse_max_history_date i källdatan.")
    out["race_date"] = pd.to_datetime(out["race_date"], errors="coerce")
    out["_max_history_date"] = pd.to_datetime(out["horse_max_history_date"], errors="coerce")
    has_history = out["_max_history_date"].notna()
    bad_dates = has_history & (
        out["race_date"].isna() | (out["_max_history_date"] >= out["race_date"])
    )
    if bad_dates.any():
        examples = out.loc[bad_dates, ["race_id", "horse_id", "race_date", "horse_max_history_date"]].head(5)
        raise SystemExit(
            "Läckagekontroll: historikdatum är samma dag/senare än loppdatum.\n"
            + examples.to_string(index=False)
        )
    invalid_counts = (
        (out["prior_starts"] < 0)
        | (out["prior_top3"] < 0)
        | (out["prior_top3"] > out["prior_starts"])
    )
    if invalid_counts.any():
        raise SystemExit(f"Läckagekontroll: {int(invalid_counts.sum())} rader har orimliga historikräkningar.")
    print(
        "Historikdatum-audit: "
        f"{int(has_history.sum()):,} rader med historik kontrollerade; "
        f"{int((~has_history).sum()):,} utan tidigare historik; "
        f"0 rader med historik från samma dag eller senare."
    )
    out = out.drop(columns=["_max_history_date"])

    # Empirical-Bayes style shrinkage toward a 30% top-three rate. This is
    # calculated from the opponent's record strictly before that past race.
    out["_pre_race_strength"] = (
        (out["prior_top3"] + 3.0) / (out["prior_starts"] + 10.0)
    )

    # For each starter, summarize the other starters' pre-race strength.
    race_rows = []
    for race_id, race in out.groupby("race_id", sort=False):
        vals = race["_pre_race_strength"].to_numpy(dtype=float)
        ids = race["horse_id"].fillna("").astype(str).to_numpy()
        for idx, (_, row) in enumerate(race.iterrows()):
            others = vals[ids != ids[idx]]
            if len(others) == 0:
                others = vals[np.arange(len(vals)) != idx]
            race_rows.append({
                "race_id": str(race_id),
                "start_number": str(row["start_number"]),
                "_opponent_strength": float(np.mean(others)) if len(others) else np.nan,
                "_opponent_best": float(np.max(others)) if len(others) else np.nan,
                # Current field quality: opponents' historical top-3 rates,
                # shrunk toward 30% before this race. No current-race result used.
                "current_field_strength": float(np.mean(others)) if len(others) else np.nan,
                "current_field_best_opponent": float(np.max(others)) if len(others) else np.nan,
                "current_field_opponent_count": int(len(others)),
            })
    race_strength = pd.DataFrame(race_rows)
    out["race_id"] = out["race_id"].astype(str)
    out["start_number"] = out["start_number"].astype(str)
    # Attach only per-start opponent values needed for historical trends.
    # Field-level values are merged exactly once below.
    out = out.merge(
        race_strength[["race_id", "start_number", "_opponent_strength", "_opponent_best"]],
        on=["race_id", "start_number"], how="left", validate="one_to_one"
    )

    # Aggregate only prior calendar dates for the same horse. Same-day starts
    # are excluded. Use searchsorted over sorted NumPy arrays instead of
    # rescanning every horse's complete history for every start (quadratic).
    out["horse_id"] = out["horse_id"].fillna("").astype(str)
    out["race_date"] = pd.to_datetime(out["race_date"], errors="coerce")
    out = out.sort_values(["horse_id", "race_date", "race_id"]).copy()
    feature_rows = []
    valid = out[out["horse_id"].ne("") & out["race_date"].notna()]
    for horse_id, group in valid.groupby("horse_id", sort=False):
        dates = group["race_date"].to_numpy(dtype="datetime64[ns]")
        strengths = group["_opponent_strength"].to_numpy(dtype=float)
        bests = group["_opponent_best"].to_numpy(dtype=float)
        race_ids = group["race_id"].astype(str).to_numpy()
        start_numbers = group["start_number"].astype(str).to_numpy()

        for idx, current_date in enumerate(dates):
            # left insertion point excludes every start on the current date.
            stop = int(np.searchsorted(dates, current_date, side="left"))
            prior_idx = np.flatnonzero(np.isfinite(strengths[:stop]))
            prior_idx = prior_idx[-6:]
            last3_idx = prior_idx[-3:]
            last5_idx = prior_idx[-5:]
            previous3_idx = prior_idx[-6:-3]
            last3_vals = strengths[last3_idx]
            last5_vals = strengths[last5_idx]
            previous_vals = strengths[previous3_idx]
            best_vals = bests[last5_idx]
            feature_rows.append({
                "race_id": race_ids[idx],
                "start_number": start_numbers[idx],
                "opponent_strength_last3": float(np.mean(last3_vals)) if len(last3_vals) else np.nan,
                "opponent_strength_last5": float(np.mean(last5_vals)) if len(last5_vals) else np.nan,
                "opponent_strength_trend": (
                    float(np.mean(previous_vals) - np.mean(last3_vals))
                    if len(previous_vals) and len(last3_vals) else np.nan
                ),
                "opponent_strength_best_last5": float(np.nanmax(best_vals)) if len(best_vals) and np.isfinite(best_vals).any() else np.nan,
                "opponent_history_races": int(np.isfinite(strengths[:stop]).sum()),
            })
    features = pd.DataFrame(feature_rows)
    out = out.drop(columns=["_pre_race_strength", "_opponent_strength", "_opponent_best"])
    out = out.merge(
        race_strength[[
            "race_id", "start_number", "current_field_strength",
            "current_field_best_opponent", "current_field_opponent_count",
        ]],
        on=["race_id", "start_number"], how="left", validate="one_to_one"
    )
    out = out.merge(
        features, on=["race_id", "start_number"], how="left", validate="one_to_one"
    )
    return out


def race_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, race in frame.groupby("race_key", sort=False):
        ranked = race.sort_values(["prediction", "start_number"], ascending=[False, True])
        winners = ranked[ranked.current_finish_position.eq(1)]
        if winners.empty:
            continue
        winner_rank = int(np.flatnonzero(
            ranked.index.to_numpy() == winners.index[0]
        )[0]) + 1
        top3 = ranked.head(min(3, len(ranked)))
        rows.append({
            "race_key": key,
            "top3_precision": float(top3.target_top3.sum() / len(top3)),
            "winner_in_top3": float(winner_rank <= 3),
            "winner_top1": float(winner_rank == 1),
        })
    return pd.DataFrame(rows)


def bootstrap_delta(base, candidate, metric):
    merged = base[["race_key", metric]].merge(
        candidate[["race_key", metric]], on="race_key", suffixes=("_base", "_candidate")
    )
    delta = (merged[f"{metric}_candidate"] - merged[f"{metric}_base"]).to_numpy(float)
    rng = np.random.default_rng(SEED)
    samples = np.empty(BOOTSTRAPS)
    for i in range(BOOTSTRAPS):
        samples[i] = rng.choice(delta, size=len(delta), replace=True).mean()
    return {
        "mean_delta": float(delta.mean()),
        "ci_2_5": float(np.quantile(samples, 0.025)),
        "ci_97_5": float(np.quantile(samples, 0.975)),
    }


def main():
    df, groups = load_data()
    # Re-read the merged source so that opponent features can be built from all
    # available starters, including races outside the standard model population.
    raw = pd.read_csv(DATA_PATH, dtype={"race_id": "string", "start_number": "string"})
    raw["race_date"] = pd.to_datetime(raw["race_date"], errors="coerce")
    raw = add_opponent_features(raw)
    field_feature_names = [
        "current_field_strength",
        "current_field_best_opponent",
        "current_field_opponent_count",
    ]
    extra_features = [c for c in field_feature_names if c in raw.columns]
    if set(extra_features) != set(field_feature_names):
        raise SystemExit(
            "Läckage-/featurekontroll misslyckades: saknar fältstyrkefaktorer "
            + ", ".join(sorted(set(field_feature_names) - set(extra_features)))
        )
    # Audit: the field-strength values must be present, finite and variable.
    # Their construction uses only each opponent's pre-race history.
    for col in field_feature_names:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
        finite = raw[col].replace([np.inf, -np.inf], np.nan).dropna()
        if finite.empty or finite.nunique() < 2:
            raise SystemExit(f"Läckage-/featurekontroll misslyckades: {col} saknar variation.")
    print("Fältstyrke-audit:")
    for col in field_feature_names:
        vals = raw[col].replace([np.inf, -np.inf], np.nan).dropna()
        print(f"  {col}: {len(vals):,} värden | {vals.nunique():,} unika | medel {vals.mean():.4f}")

    # The source loaded by load_data may already contain stale columns with
    # these names. Drop them before merging freshly recomputed values so
    # pandas cannot suffix them as _x/_y and silently exclude them below.
    df = df.drop(columns=[c for c in [*OPPONENT_FEATURES, *extra_features] if c in df.columns])
    df = df.merge(
        raw[["race_id", "start_number", *OPPONENT_FEATURES, *extra_features]],
        on=["race_id", "start_number"], how="left", validate="one_to_one"
    )
    for col in [*OPPONENT_FEATURES, *extra_features]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    missing_field = [c for c in field_feature_names if c not in df.columns or df[c].notna().sum() == 0]
    if missing_field:
        raise SystemExit("Fältstyrkefaktorer nådde inte träningsdata: " + ", ".join(missing_field))

    base_numeric = groups["trainer"] + groups["driver"]
    context = [c for c in CONTEXT if c in df.columns]
    # Shrink noisy driver/trainer percentages toward conservative population
    # priors. Small samples move more; large samples remain close to observed rates.
    shrink_features = []
    for entity in ("driver", "trainer"):
        starts_col = f"{entity}_prior_starts"
        for metric, prior in (("win_rate", 0.10), ("top3_rate", 0.30)):
            rate_col = f"{entity}_prior_{metric}"
            if starts_col in df.columns and rate_col in df.columns:
                starts = pd.to_numeric(df[starts_col], errors="coerce").fillna(0).clip(lower=0)
                rate = pd.to_numeric(df[rate_col], errors="coerce")
                feature = f"{entity}_shrunk_{metric}"
                df[feature] = ((rate.fillna(prior) * starts) + (prior * 30.0)) / (starts + 30.0)
                shrink_features.append(feature)

    field_features = [
        c for c in (
            "current_field_strength",
            "current_field_best_opponent",
            "current_field_opponent_count",
        ) if c in df.columns
    ]
    # Keep the first pass intentionally compact: compare the baseline with
    # the two new feature groups, their combination, and the existing full
    # opponent feature set. This cuts repeated model fits substantially.
    variants = {
        "baseline": [],
        "sample_size_shrunk": shrink_features,
        "current_field_strength": field_features,
        "sample_shrunk_plus_field": shrink_features + field_features,
        "opponent_full": OPPONENT_FEATURES,
    }
    predictions = {name: [] for name in variants}
    fold_rows = []

    for start, end in FOLDS:
        a, b = pd.Timestamp(start), pd.Timestamp(end)
        train = df[df.race_date < a].copy()
        test = df[(df.race_date >= a) & (df.race_date < b)].copy()
        if train.empty or test.empty or train.target_top3.nunique() < 2:
            continue
        test["race_key"] = (
            test["race_date"].dt.strftime("%Y-%m-%d").fillna("")
            + "|" + test["track"].astype(str)
            + "|" + test["race_id"].astype(str)
        )
        for name, opponent_cols in variants.items():
            numeric = base_numeric + opponent_cols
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
            "variant": name, "test_rows": len(frame), "test_races": len(rm),
            "roc_auc": roc_auc_score(frame.target_top3, frame.prediction),
            "average_precision": average_precision_score(frame.target_top3, frame.prediction),
            "brier": brier_score_loss(frame.target_top3, frame.prediction),
            "log_loss": log_loss(frame.target_top3, frame.prediction),
            "top3_precision": rm.top3_precision.mean(),
            "winner_in_top3": rm.winner_in_top3.mean(),
            "winner_top1": rm.winner_top1.mean(),
        })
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
    pd.DataFrame(summary).to_csv(MODEL_DIR / "opponent_quality_summary.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(MODEL_DIR / "opponent_quality_folds.csv", index=False)
    pd.DataFrame(deltas).to_csv(MODEL_DIR / "opponent_quality_bootstrap.csv", index=False)

    # Keep out-of-time, same-race predictions for direct model comparison and
    # transparent race-by-race diagnostics in the Streamlit dashboard.
    runner_parts = []
    race_parts = []
    for variant, frame in all_preds.items():
        scored = frame.copy()
        scored["model_variant"] = variant
        scored["model_rank"] = scored.groupby("race_key")["prediction"].rank(
            method="first", ascending=False
        ).astype(int)
        scored["is_winner"] = scored["current_finish_position"].eq(1)
        scored["is_actual_top3"] = scored["target_top3"].eq(1)
        scored["top3_pick"] = scored["model_rank"].le(3)
        runner_columns = [
            "race_key", "race_date", "track", "race_id", "model_variant",
            "distance", "start_method", "race_type", "horse_name", "start_number",
            "driver_name", "current_finish_position", "prediction", "model_rank",
            "is_winner", "is_actual_top3", "top3_pick",
        ]
        runner_parts.append(scored[[c for c in runner_columns if c in scored.columns]].copy())

        for race_key, race in scored.groupby("race_key", sort=False):
            winner_rows = race[race["is_winner"]]
            ranked = race.sort_values(["model_rank", "start_number"])
            top3 = ranked[ranked["top3_pick"]]
            race_parts.append({
                "race_key": race_key,
                "race_date": race["race_date"].iloc[0].date().isoformat(),
                "track": race["track"].iloc[0],
                "race_id": str(race["race_id"].iloc[0]),
                "model_variant": variant,
                "distance": race["distance"].iloc[0] if "distance" in race else np.nan,
                "start_method": race["start_method"].iloc[0] if "start_method" in race else "Okänd",
                "race_type": race["race_type"].iloc[0] if "race_type" in race else "Okänd",
                "field_size": int(len(race)),
                "top3_hits": int(top3["is_actual_top3"].sum()),
                "winner_model_rank": int(winner_rows["model_rank"].min()) if not winner_rows.empty else np.nan,
                "winner_in_top3": int(not winner_rows.empty and winner_rows["model_rank"].min() <= 3),
                "winner_top1": int(not winner_rows.empty and winner_rows["model_rank"].min() == 1),
            })
    pd.concat(runner_parts, ignore_index=True).to_csv(
        MODEL_DIR / "opponent_quality_runner_predictions.csv", index=False
    )
    pd.DataFrame(race_parts).to_csv(
        MODEL_DIR / "opponent_quality_race_comparison.csv", index=False
    )

    print("=== TRAV-AI: MOTSTÅNDSKVALITET ===")
    print(f"Teststarter: {len(all_preds['baseline'])} | lopp: {len(base)}")
    print(pd.DataFrame(summary).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== PER TIDSPERIOD ===")
    print(pd.DataFrame(fold_rows).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== PARAD BOOTSTRAP MOT BASELINE (95 % KI) ===")
    print(pd.DataFrame(deltas).to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print("\nSparat i models/opponent_quality_*.csv")
    print("Motståndarnas styrka mäts med deras historik före respektive historiskt lopp.")
    print("Samma dags starter och aktuella/framtida resultat används inte som features.")
    print("Ablation: varje featuregrupp testas separat och i kombination på samma tidsbaserade foldar.")
    print("Experimentet ändrar inte huvudmodellen eller låsta prognoser.")


if __name__ == "__main__":
    main()
