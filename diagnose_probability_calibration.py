"""Diagnose calibration quality at runner and race level.

Reads models/calibration_oof_predictions.csv and
models/probability_calibrators.json. Does not modify live predictions or models.
Run: python diagnose_probability_calibration.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

MODEL_DIR = Path("models")
OOF_PATH = MODEL_DIR / "calibration_oof_predictions.csv"
CAL_PATH = MODEL_DIR / "probability_calibrators.json"
BIN_EDGES = np.linspace(0.0, 1.0, 11)


def apply_saved_calibrator(group: pd.DataFrame, config: dict) -> np.ndarray:
    p = np.clip(group["raw_probability"].to_numpy(dtype=float), 1e-5, 1 - 1e-5)
    z = (np.log(p / (1 - p)) - config["scaler_mean"]) / config["scaler_scale"]
    z = z * config["coefficient"] + config["intercept"]
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


def binary_metrics(y, p):
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return {
        "n": int(len(y)),
        "observed_rate": float(y.mean()),
        "mean_probability": float(p.mean()),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
    }


def reliability_rows(frame, probability_col, model, target):
    rows = []
    p = frame[probability_col].clip(0, 1)
    bins = pd.cut(p, BIN_EDGES, include_lowest=True, right=True)
    for interval, g in frame.groupby(bins, observed=True):
        rows.append({
            "model_version": model,
            "target": target,
            "probability_type": probability_col,
            "bin": str(interval),
            "n": int(len(g)),
            "mean_probability": float(g[probability_col].mean()),
            "observed_rate": float(g[target].mean()),
            "abs_gap": float(abs(g[probability_col].mean() - g[target].mean())),
        })
    return rows


def race_diagnostics(frame, model, target, probability_col):
    rows = []
    for race_id, g in frame.groupby("race_id", sort=False):
        actual = int(g[target].sum())
        predicted_sum = float(g[probability_col].sum())
        rows.append({
            "model_version": model,
            "target": target,
            "probability_type": probability_col,
            "race_id": str(race_id),
            "race_date": g["race_date"].iloc[0],
            "runners": int(len(g)),
            "actual_positive": actual,
            "probability_sum": predicted_sum,
            "sum_error": predicted_sum - actual,
        })
    return rows


def win_distribution_rows(frame, model, probability_col):
    """Normalize per-runner win scores to a race distribution and score winner races."""
    rows = []
    for race_id, g in frame.groupby("race_id", sort=False):
        y = g["target_win"].to_numpy(dtype=int)
        # Exclude races without exactly one labelled winner (e.g. incomplete/dead-heat data).
        if int(y.sum()) != 1:
            continue
        p = np.clip(g[probability_col].to_numpy(dtype=float), 1e-9, None)
        total = p.sum()
        if not np.isfinite(total) or total <= 0:
            continue
        p = p / total
        winner_index = int(np.flatnonzero(y == 1)[0])
        rows.append({
            "model_version": model,
            "probability_type": probability_col,
            "race_id": str(race_id),
            "race_date": g["race_date"].iloc[0],
            "runners": int(len(g)),
            "winner_probability": float(p[winner_index]),
            "race_log_loss": float(-np.log(max(p[winner_index], 1e-12))),
            "race_brier": float(np.sum((p - y) ** 2)),
            "winner_rank": int(np.argsort(-p).tolist().index(winner_index) + 1),
        })
    return rows


def main():
    if not OOF_PATH.exists() or not CAL_PATH.exists():
        raise SystemExit(
            "Saknar kalibreringsfiler. Kör först: python -u calibrate_probabilities.py"
        )
    print("[1/4] Läser OOF-prognoser och kalibratorer...", flush=True)
    df = pd.read_csv(OOF_PATH, dtype={"race_id": "string", "start_number": "string"})
    config = json.loads(CAL_PATH.read_text(encoding="utf-8"))
    required = {
        "race_id", "race_date", "target_win", "target_top3",
        "raw_probability", "model_version", "target_name",
    }
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"OOF-filen saknar kolumner: {sorted(missing)}")
    df["race_date"] = pd.to_datetime(df["race_date"], errors="coerce")
    df["raw_probability"] = pd.to_numeric(df["raw_probability"], errors="coerce")
    df = df.dropna(subset=["race_id", "race_date", "raw_probability"]).copy()
    print(f"      OOF-rader: {len(df):,}", flush=True)

    print("[2/4] Räknar råa och kalibrerade sannolikheter...", flush=True)
    metric_rows, reliability, race_sums, win_distributions = [], [], [], []
    for (model, target), g0 in df.groupby(["model_version", "target_name"]):
        g = g0.copy()
        key = f"{model}::{target}"
        cal_config = config.get("calibrators", {}).get(key)
        g["calibrated_probability"] = (
            apply_saved_calibrator(g, cal_config)
            if cal_config else g["raw_probability"].to_numpy(dtype=float)
        )
        for probability_col in ["raw_probability", "calibrated_probability"]:
            metric_rows.append({
                "model_version": model,
                "target": target,
                "probability_type": probability_col,
                **binary_metrics(g[target], g[probability_col]),
            })
            reliability.extend(reliability_rows(g, probability_col, model, target))
            race_sums.extend(race_diagnostics(g, model, target, probability_col))
            if target == "target_win":
                win_distributions.extend(
                    win_distribution_rows(g, model, probability_col)
                )

    print("[3/4] Sammanställer loppnivå och sannolikhetsintervall...", flush=True)
    metrics_df = pd.DataFrame(metric_rows)
    reliability_df = pd.DataFrame(reliability)
    race_df = pd.DataFrame(race_sums)
    win_df = pd.DataFrame(win_distributions)

    race_summary = (
        race_df.groupby(["model_version", "target", "probability_type"])
        .agg(
            races=("race_id", "nunique"),
            mean_runners=("runners", "mean"),
            mean_probability_sum=("probability_sum", "mean"),
            mean_actual_positive=("actual_positive", "mean"),
            mean_absolute_sum_error=("sum_error", lambda s: float(s.abs().mean())),
            sum_error_sd=("sum_error", "std"),
        ).reset_index()
    )
    win_summary = pd.DataFrame()
    if not win_df.empty:
        win_summary = (
            win_df.groupby(["model_version", "probability_type"])
            .agg(
                races=("race_id", "nunique"),
                mean_winner_probability=("winner_probability", "mean"),
                mean_race_log_loss=("race_log_loss", "mean"),
                mean_race_brier=("race_brier", "mean"),
                winner_rank_1_rate=("winner_rank", lambda s: float((s == 1).mean())),
                winner_in_top3_rate=("winner_rank", lambda s: float((s <= 3).mean())),
            ).reset_index()
        )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(MODEL_DIR / "calibration_runner_metrics.csv", index=False)
    reliability_df.to_csv(MODEL_DIR / "calibration_reliability_bins.csv", index=False)
    race_df.to_csv(MODEL_DIR / "calibration_race_probability_sums.csv", index=False)
    race_summary.to_csv(MODEL_DIR / "calibration_race_summary.csv", index=False)
    win_df.to_csv(MODEL_DIR / "calibration_win_race_distributions.csv", index=False)
    win_summary.to_csv(MODEL_DIR / "calibration_win_race_summary.csv", index=False)

    print("[4/4] KLART – diagnostikfiler sparade.", flush=True)
    print("\n=== STARTNIVÅ: BRIER OCH LOG LOSS ===")
    if not metrics_df.empty:
        print(metrics_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== LOPPNIVÅ: SUMMA SANNOLIKHET JÄMFÖRT MED UTFALL ===")
    if not race_summary.empty:
        print(race_summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== VINST: NORMALISERAD FÖRDELNING INOM VARJE LOPP ===")
    if not win_summary.empty:
        print(win_summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== KALIBRERINGSINTERVALL: EXEMPEL PÅ TOPP 3 ===")
    sample = reliability_df[
        (reliability_df["target"] == "target_top3")
        & (reliability_df["probability_type"] == "calibrated_probability")
    ]
    if not sample.empty:
        print(sample.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nSparat:")
    for name in [
        "calibration_runner_metrics.csv",
        "calibration_reliability_bins.csv",
        "calibration_race_probability_sums.csv",
        "calibration_race_summary.csv",
        "calibration_win_race_distributions.csv",
        "calibration_win_race_summary.csv",
    ]:
        print(f"  models/{name}")
    print(
        "\nOBS: Normalisering inom lopp är en separat utvärdering av vinstfördelning. "
        "Detta ändrar inte live-prognoserna och bevisar inte spelvärde eller lönsamhet."
    )


if __name__ == "__main__":
    main()
