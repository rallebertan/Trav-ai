"""Compare race-level win distributions across the four TRAV-AI models.

Uses temporal OOF win predictions only. Keeps races with the same runner set
and exactly one labelled winner for every model. Does not alter live models.
Run: python -u compare_race_win_models.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

MODEL_DIR = Path("models")
OOF_PATH = MODEL_DIR / "calibration_oof_predictions.csv"
CAL_PATH = MODEL_DIR / "probability_calibrators.json"
MODELS = [
    "trainer_driver_context_plus_10_relative_ranks",
    "opponent_full_prospective",
    "opponent_last3_5_trend_prospective",
    "current_field_strength_prospective",
]
RANDOM = np.random.default_rng(20261219)


def apply_calibrator(p: np.ndarray, cfg: dict | None) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-5, 1 - 1e-5)
    if not cfg:
        return p
    z = (np.log(p / (1 - p)) - cfg["scaler_mean"]) / cfg["scaler_scale"]
    z = z * cfg["coefficient"] + cfg["intercept"]
    return 1 / (1 + np.exp(-np.clip(z, -35, 35)))


def score_distribution(y: np.ndarray, p: np.ndarray) -> dict:
    winner = int(np.flatnonzero(y == 1)[0])
    order = np.argsort(-p)
    return {
        "race_log_loss": float(-np.log(max(p[winner], 1e-12))),
        "race_brier": float(np.square(p - y).sum()),
        "winner_probability": float(p[winner]),
        "winner_rank": int(np.flatnonzero(order == winner)[0] + 1),
        "top1_probability": float(p[order[0]]),
        "top1_margin": float(p[order[0]] - p[order[1]]) if len(p) > 1 else 1.0,
        "top1_won": int(order[0] == winner),
        "winner_in_top3": int(np.flatnonzero(order == winner)[0] < 3),
        "runners": int(len(y)),
    }


def main():
    if not OOF_PATH.exists() or not CAL_PATH.exists():
        raise SystemExit("Saknar OOF-/kalibreringsfiler. Kör calibrate_probabilities.py först.")
    print("[1/5] Läser OOF-data...", flush=True)
    df = pd.read_csv(OOF_PATH, dtype={"race_id": "string", "start_number": "string"})
    required = {"race_id", "race_date", "start_number", "target_win",
                "raw_probability", "model_version", "target_name"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"Saknar kolumner: {sorted(missing)}")
    df = df[df.target_name.eq("target_win") & df.model_version.isin(MODELS)].copy()
    df["race_date"] = pd.to_datetime(df["race_date"], errors="coerce")
    df["raw_probability"] = pd.to_numeric(df.raw_probability, errors="coerce")
    df["target_win"] = pd.to_numeric(df.target_win, errors="coerce")
    df = df.dropna(subset=["race_id", "race_date", "start_number",
                           "raw_probability", "target_win"])
    df["race_key"] = df["race_date"].dt.strftime("%Y-%m-%d") + "::" + df["race_id"].astype(str)
    cfg = json.loads(CAL_PATH.read_text(encoding="utf-8")).get("calibrators", {})
    df["calibrated_probability"] = np.nan
    for model in MODELS:
        mask = df.model_version.eq(model)
        cal = cfg.get(f"{model}::target_win")
        df.loc[mask, "calibrated_probability"] = apply_calibrator(
            df.loc[mask, "raw_probability"].to_numpy(), cal
        )

    print("[2/5] Matchar exakt samma lopp och startfält mellan modellerna...", flush=True)
    race_rows = []
    skipped = 0
    for race_key, race in df.groupby("race_key", sort=False):
        sets = {
            model: set(race.loc[race.model_version.eq(model), "start_number"].astype(str))
            for model in MODELS
        }
        if any(not s for s in sets.values()) or len({tuple(sorted(s)) for s in sets.values()}) != 1:
            skipped += 1
            continue
        model_results = {}
        labels = None
        valid = True
        for model in MODELS:
            g = race[race.model_version.eq(model)].sort_values("start_number")
            y = g.target_win.to_numpy(dtype=int)
            if labels is None:
                labels = y
            elif not np.array_equal(labels, y):
                valid = False
                break
            if int(y.sum()) != 1:
                valid = False
                break
            model_results[model] = g
        if not valid:
            skipped += 1
            continue
        for model, g in model_results.items():
            y = g.target_win.to_numpy(dtype=int)
            for kind, col in [("raw", "raw_probability"),
                              ("calibrated", "calibrated_probability")]:
                p = np.clip(g[col].to_numpy(dtype=float), 1e-9, None)
                p = p / p.sum()
                race_rows.append({
                    "race_key": race_key, "race_date": g.race_date.iloc[0],
                    "race_id": str(g.race_id.iloc[0]), "model_version": model,
                    "probability_type": kind, **score_distribution(y, p),
                })
    results = pd.DataFrame(race_rows)
    if results.empty:
        raise SystemExit("Inga jämförbara lopp hittades.")
    print(f"      Jämförbara lopp: {results.race_key.nunique():,} | "
          f"uteslutna lopp: {skipped:,}", flush=True)

    print("[3/5] Räknar modellmått och spikdiagnostik...", flush=True)
    summary = results.groupby(["model_version", "probability_type"]).agg(
        races=("race_key", "nunique"),
        mean_runners=("runners", "mean"),
        mean_winner_probability=("winner_probability", "mean"),
        race_log_loss=("race_log_loss", "mean"),
        race_brier=("race_brier", "mean"),
        winner_rank_1_rate=("winner_rank", lambda s: float((s == 1).mean())),
        winner_in_top3_rate=("winner_in_top3", "mean"),
        mean_top1_probability=("top1_probability", "mean"),
        mean_top1_margin=("top1_margin", "mean"),
    ).reset_index()

    confidence = results[results.probability_type.eq("calibrated")].copy()
    confidence["top1_probability_band"] = pd.cut(
        confidence.top1_probability,
        bins=[0, .10, .15, .20, .25, .30, .40, .50, .60, 1.000001],
        labels=["0-10%", "10-15%", "15-20%", "20-25%", "25-30%",
                "30-40%", "40-50%", "50-60%", "60%+"],
        include_lowest=True,
    )
    confidence["margin_band"] = pd.cut(
        confidence.top1_margin,
        bins=[-1e-9, .02, .05, .10, .20, 1.000001],
        labels=["0-2 pp", "2-5 pp", "5-10 pp", "10-20 pp", "20+ pp"],
        include_lowest=True,
    )
    spike = confidence.groupby(
        ["model_version", "top1_probability_band"], observed=True
    ).agg(
        races=("race_key", "nunique"),
        mean_top1_probability=("top1_probability", "mean"),
        top1_win_rate=("top1_won", "mean"),
        winner_in_top3_rate=("winner_in_top3", "mean"),
    ).reset_index()
    margins = confidence.groupby(
        ["model_version", "margin_band"], observed=True
    ).agg(
        races=("race_key", "nunique"),
        mean_margin=("top1_margin", "mean"),
        top1_win_rate=("top1_won", "mean"),
        winner_in_top3_rate=("winner_in_top3", "mean"),
    ).reset_index()

    print("[4/5] Gör parvis jämförelse på samma lopp (bootstrap 1 000 gånger)...", flush=True)
    paired = []
    base = results[results.probability_type.eq("calibrated")]
    wide = base.pivot(index="race_key", columns="model_version", values="race_log_loss")
    for model in MODELS:
        if model == "opponent_full_prospective":
            continue
        delta = (wide[model] - wide["opponent_full_prospective"]).dropna().to_numpy()
        if len(delta):
            samples = RANDOM.choice(delta, size=(1000, len(delta)), replace=True).mean(axis=1)
            paired.append({
                "comparison": f"{model} minus opponent_full_prospective",
                "races": len(delta), "mean_logloss_delta": float(delta.mean()),
                "bootstrap_95_low": float(np.quantile(samples, .025)),
                "bootstrap_95_high": float(np.quantile(samples, .975)),
                "interpretation": "negativt gynnar första modellen; positivt gynnar motståndarmodellen",
            })
    paired_df = pd.DataFrame(paired)

    MODEL_DIR.mkdir(exist_ok=True)
    results.to_csv(MODEL_DIR / "race_win_model_comparison.csv", index=False)
    summary.to_csv(MODEL_DIR / "race_win_model_summary.csv", index=False)
    spike.to_csv(MODEL_DIR / "race_win_spik_bands.csv", index=False)
    margins.to_csv(MODEL_DIR / "race_win_margin_bands.csv", index=False)
    paired_df.to_csv(MODEL_DIR / "race_win_paired_comparison.csv", index=False)

    print("[5/5] KLART. Resultat sparade.", flush=True)
    print("\n=== LOPPNIVÅ – NORMALISERAD VINSTFÖRDELNING ===")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== SPIKDIAGNOSTIK – TOPP 1:S NORMALISERADE VINSTCHANS ===")
    print(spike.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== SPIKDIAGNOSTIK – MARGINAL TILL TVÅAN ===")
    print(margins.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== PARVIS JÄMFÖRELSE MOT MOTSTÅNDARMODELLEN ===")
    if not paired_df.empty:
        print(paired_df.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print("\nFiler:")
    for name in ["race_win_model_comparison.csv", "race_win_model_summary.csv",
                 "race_win_spik_bands.csv", "race_win_margin_bands.csv",
                 "race_win_paired_comparison.csv"]:
        print(f"  models/{name}")
    print("OBS: Historisk OOF-analys. Spikband är diagnostik, inte garanti eller spelråd.")


if __name__ == "__main__":
    main()
