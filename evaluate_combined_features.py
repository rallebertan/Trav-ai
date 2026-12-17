"""Combined ablation: opponent quality + horse form + gallop risk.

Compares four variants on identical expanding time folds:
  baseline, opponent_full, horse_form_gallop, opponent_plus_form.
All horse and opponent features are built from information available strictly
before the current race date. No live model or locked prediction is changed.

Run after rebuilding/merging historical features:
  python evaluate_combined_features.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from evaluate_error_analysis import DATA_PATH, MODEL_DIR, FOLDS, load_data, make_model

CONTEXT = ["post_position", "distance", "start_method", "track"]
FORM_COLUMNS = [
    "last3_avg_finish", "last5_avg_finish", "last3_top3_rate",
    "last5_top3_rate", "recent_form_trend", "days_since_last_start",
]
GALLOP_COLUMNS = [
    "last5_gallops", "last10_gallops", "last5_gallop_rate",
    "last10_gallop_rate",
]
OPPONENT_COLUMNS = [
    "opponent_strength_last3", "opponent_strength_last5",
    "opponent_strength_trend", "opponent_strength_best_last5",
    "opponent_history_races",
]
BOOTSTRAPS = 2000
SEED = 20261217


def add_opponent_features(raw: pd.DataFrame) -> pd.DataFrame:
    required = {"race_id", "start_number", "horse_id", "race_date", "prior_starts", "prior_top3"}
    missing = sorted(required - set(raw.columns))
    if missing:
        raise SystemExit("Saknar kolumner för motståndaranalys: " + ", ".join(missing))

    out = raw.copy()
    out["race_id"] = out["race_id"].astype(str)
    out["start_number"] = out["start_number"].astype(str)
    out["horse_id"] = out["horse_id"].fillna("").astype(str)
    out["race_date"] = pd.to_datetime(out["race_date"], errors="coerce")
    for col in ("prior_starts", "prior_top3"):
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0)

    # Shrink small samples toward a 30% top-three rate.
    out["_pre_race_strength"] = (out["prior_top3"] + 3.0) / (out["prior_starts"] + 10.0)

    race_parts = []
    for race_id, race in out.groupby("race_id", sort=False):
        vals = race["_pre_race_strength"].to_numpy(dtype=float)
        ids = race["horse_id"].to_numpy()
        starts = race["start_number"].to_numpy()
        for idx in range(len(race)):
            others = vals[ids != ids[idx]] if ids[idx] else vals[np.arange(len(vals)) != idx]
            race_parts.append({
                "race_id": str(race_id),
                "start_number": str(starts[idx]),
                "_opponent_strength": float(np.mean(others)) if len(others) else np.nan,
                "_opponent_best": float(np.max(others)) if len(others) else np.nan,
            })
    race_strength = pd.DataFrame(race_parts)
    out = out.merge(
        race_strength, on=["race_id", "start_number"], how="left", validate="one_to_one"
    )

    feature_rows = []
    for horse_id, group in out[out.horse_id.ne("")].groupby("horse_id", sort=False):
        records = group.sort_values(["race_date", "race_id"]).to_dict("records")
        # A small per-horse loop: only prior calendar dates are eligible.
        history = []
        for current in records:
            current_date = current["race_date"]
            if pd.isna(current_date):
                continue
            eligible = [
                r for r in history
                if pd.notna(r["race_date"]) and r["race_date"] < current_date
                and pd.notna(r["_opponent_strength"])
            ]
            last3, last5 = eligible[-3:], eligible[-5:]
            previous3 = eligible[-6:-3]
            v3 = [r["_opponent_strength"] for r in last3]
            v5 = [r["_opponent_strength"] for r in last5]
            vp = [r["_opponent_strength"] for r in previous3]
            feature_rows.append({
                "race_id": current["race_id"],
                "start_number": current["start_number"],
                "opponent_strength_last3": float(np.mean(v3)) if v3 else np.nan,
                "opponent_strength_last5": float(np.mean(v5)) if v5 else np.nan,
                "opponent_strength_trend": float(np.mean(vp) - np.mean(v3)) if vp and v3 else np.nan,
                "opponent_strength_best_last5": float(np.max([r["_opponent_best"] for r in last5])) if last5 else np.nan,
                "opponent_history_races": len(eligible),
            })
            # Add this race to history only after its current features are set.
            # Later same-day races remain excluded by the strict date condition:
            # the history list is filtered by date below for each current row.
            history.append(current)

    features = pd.DataFrame(feature_rows)
    out = out.drop(columns=["_pre_race_strength", "_opponent_strength", "_opponent_best"])
    return out.merge(features, on=["race_id", "start_number"], how="left", validate="one_to_one")


def race_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, race in frame.groupby("race_key", sort=False):
        ranked = race.sort_values(["prediction", "start_number"], ascending=[False, True])
        winners = ranked[ranked.current_finish_position.eq(1)]
        if winners.empty:
            continue
        winner_rank = int(np.flatnonzero(ranked.index.to_numpy() == winners.index[0])[0]) + 1
        top3 = ranked.head(min(3, len(ranked)))
        rows.append({
            "race_key": key,
            "top3_precision": float(top3.target_top3.sum() / len(top3)),
            "winner_in_top3": float(winner_rank <= 3),
            "winner_top1": float(winner_rank == 1),
        })
    return pd.DataFrame(rows)


def bootstrap_delta(base: pd.DataFrame, candidate: pd.DataFrame, metric: str):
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
    raw = pd.read_csv(DATA_PATH, dtype={"race_id": "string", "start_number": "string"})
    raw["race_date"] = pd.to_datetime(raw["race_date"], errors="coerce")
    raw = add_opponent_features(raw)

    keys = ["race_id", "start_number"]
    df["race_id"] = df["race_id"].astype(str)
    df["start_number"] = df["start_number"].astype(str)
    df = df.merge(raw[keys + OPPONENT_COLUMNS], on=keys, how="left", validate="one_to_one")

    all_extra = FORM_COLUMNS + GALLOP_COLUMNS + OPPONENT_COLUMNS
    missing = [c for c in all_extra if c not in df.columns]
    if missing:
        raise SystemExit(
            "Saknar features: " + ", ".join(missing)
            + ". Kör build_historical_features.py och merge_historical_features.py."
        )
    for col in all_extra:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["weighted_recent_finish"] = 0.65 * df["last3_avg_finish"] + 0.35 * df["last5_avg_finish"]
    df["weighted_recent_top3_rate"] = 0.65 * df["last3_top3_rate"] + 0.35 * df["last5_top3_rate"]
    form_group = [
        "weighted_recent_finish", "weighted_recent_top3_rate",
        "recent_form_trend", "days_since_last_start", *GALLOP_COLUMNS,
    ]

    base_numeric = groups["trainer"] + groups["driver"]
    context = [c for c in CONTEXT if c in df.columns]
    variants = {
        "baseline": [],
        "opponent_full": OPPONENT_COLUMNS,
        "horse_form_gallop": form_group,
        "opponent_plus_form": OPPONENT_COLUMNS + form_group,
    }

    predictions, fold_rows = {name: [] for name in variants}, []
    for start, end in FOLDS:
        a, b = pd.Timestamp(start), pd.Timestamp(end)
        train = df[df.race_date < a].copy()
        test = df[(df.race_date >= a) & (df.race_date < b)].copy()
        if train.empty or test.empty or train.target_top3.nunique() < 2:
            continue
        test["race_key"] = (
            test["race_date"].dt.strftime("%Y-%m-%d").fillna("")
            + "|" + test["track"].astype(str) + "|" + test["race_id"].astype(str)
        )
        for name, extra in variants.items():
            numeric = base_numeric + extra
            model = make_model(numeric, context)
            model.fit(train[numeric + context], train.target_top3)
            scored = test.copy()
            scored["prediction"] = model.predict_proba(scored[numeric + context])[:, 1]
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
    all_preds = {name: pd.concat(parts, ignore_index=True) for name, parts in predictions.items()}
    race_results = {name: race_metrics(frame).set_index("race_key") for name, frame in all_preds.items()}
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
            deltas.append({"variant": name, "metric": metric, **bootstrap_delta(base, candidate, metric)})


    # Direct paired comparison: does horse form add value beyond opponent quality?
    opponent = race_results["opponent_full"].reset_index()
    combined = race_results["opponent_plus_form"].reset_index()
    pairwise = []
    for metric in ("top3_precision", "winner_in_top3", "winner_top1"):
        pairwise.append({
            "comparison": "opponent_plus_form_vs_opponent_full",
            "metric": metric,
            **bootstrap_delta(opponent, combined, metric),
        })

    # Descriptive subgroup analysis on the exact same races.
    characteristics = all_preds["baseline"].groupby("race_key", as_index=False).agg(
        distance=("distance", "first"),
        start_method=("start_method", "first"),
        field_size=("start_number", "count"),
    )
    characteristics["distance"] = pd.to_numeric(characteristics["distance"], errors="coerce")
    characteristics["field_size"] = pd.to_numeric(characteristics["field_size"], errors="coerce")
    characteristics["distance_group"] = pd.cut(
        characteristics["distance"],
        bins=[-np.inf, 1640, 2140, np.inf],
        labels=["kort (upp till 1640)", "medel (1641–2140)", "lång (över 2140)"],
    )
    characteristics["field_group"] = pd.cut(
        characteristics["field_size"],
        bins=[-np.inf, 7, 11, np.inf],
        labels=["litet (1–7)", "mellan (8–11)", "stort (12+)"],
    )

    subgroup_rows = []
    for dimension in ("distance_group", "start_method", "field_group"):
        for group_value, race_keys in characteristics.groupby(dimension, observed=True):
            keys = set(race_keys["race_key"])
            if len(keys) < 30:
                continue
            opp = opponent[opponent.race_key.isin(keys)].set_index("race_key")
            comb = combined[combined.race_key.isin(keys)].set_index("race_key")
            common = opp.index.intersection(comb.index)
            for metric in ("top3_precision", "winner_in_top3", "winner_top1"):
                delta = (comb.loc[common, metric] - opp.loc[common, metric]).mean()
                subgroup_rows.append({
                    "dimension": dimension,
                    "group": str(group_value),
                    "races": len(common),
                    "metric": metric,
                    "delta_combined_minus_opponent": float(delta),
                })

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary).to_csv(MODEL_DIR / "combined_features_summary.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(MODEL_DIR / "combined_features_folds.csv", index=False)
    pd.DataFrame(deltas).to_csv(MODEL_DIR / "combined_features_bootstrap.csv", index=False)
    print("=== TRAV-AI: KOMBINERAT TEST AV MOTSTÅND + HÄSTFORM ===")
    print(f"Teststarter: {len(all_preds['baseline'])} | lopp: {len(base)}")
    print(pd.DataFrame(summary).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== PER TIDSPERIOD ===")
    print(pd.DataFrame(fold_rows).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== PARAD BOOTSTRAP MOT BASELINE (95 % KI) ===")
    print(pd.DataFrame(deltas).to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print("\n=== DIREKT PARAD JÄMFÖRELSE: MOTSTÅND + FORM MOT ENBART MOTSTÅND ===")
    print(pd.DataFrame(pairwise).to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print("\n=== DELRESULTAT PER LOPPTYP (POSITIVT = KOMBINERAD MODELL BÄTTRE) ===")
    print(pd.DataFrame(subgroup_rows).to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    pd.DataFrame(pairwise).to_csv(MODEL_DIR / "combined_features_pairwise.csv", index=False)
    pd.DataFrame(subgroup_rows).to_csv(MODEL_DIR / "combined_features_subgroups.csv", index=False)
    print("\nSparat i models/combined_features_*.csv")
    print("Alla historiska features använder endast information före aktuellt tävlingsdatum.")
    print("Experimentet ändrar inte huvudmodellen eller låsta prognoser.")


if __name__ == "__main__":
    main()
