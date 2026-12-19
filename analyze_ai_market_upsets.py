"""Deep-dive the 56 historical winners ranked top-3 by AI but outside ATG top-3.

Uses the same matched OOF/SQLite population as compare_ai_market.py.
Exports race-level winners, all runners in the 56 races, and exploratory
threshold diagnostics. No model/database/live prediction changes.

Run: python -u analyze_ai_market_upsets.py
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

DB = Path("data/trav_ai.sqlite3")
OOF = Path("models/calibration_oof_predictions.csv")
OUT = Path("models")
MODELS = [
    "trainer_driver_context_plus_10_relative_ranks",
    "opponent_full_prospective",
    "opponent_last3_5_trend_prospective",
    "current_field_strength_prospective",
]
AI_MODEL = "opponent_full_prospective"


def load_market():
    with sqlite3.connect(DB) as conn:
        rows = conn.execute("""
            SELECT upper(m.game_type), m.race_date, r.race_id, r.race_number,
                   r.payload_json, h.start_number, h.horse_name, h.odds,
                   h.result_status, h.finish_position, h.scratched, h.payload_json
            FROM meetings m
            JOIN races r ON r.game_id=m.game_id
            JOIN horses h ON h.race_id=r.race_id
            WHERE upper(m.game_type) IN ('V64','V75','V85')
        """).fetchall()
    out = []
    for game, date, race_id, race_no, race_raw, number, name, odds, status, finish, scratched, horse_raw in rows:
        try:
            race_payload = json.loads(race_raw or "{}")
        except (TypeError, json.JSONDecodeError):
            race_payload = {}
        track_obj = race_payload.get("track") if isinstance(race_payload.get("track"), dict) else {}
        track = track_obj.get("name") or track_obj.get("shortName") or race_payload.get("trackName") or ""
        try:
            horse = json.loads(horse_raw or "{}")
            pools = horse.get("pools") if isinstance(horse.get("pools"), dict) else {}
            pool = next((v for k, v in pools.items() if str(k).upper() == str(game).upper() and isinstance(v, dict)), {})
            share = float(pool.get("betDistribution")) if pool.get("betDistribution") is not None else np.nan
        except (TypeError, ValueError, json.JSONDecodeError):
            share = np.nan
        out.append({
            "game_type": game, "race_date": str(date)[:10], "race_id": str(race_id),
            "race_number": race_no or race_payload.get("number") or race_payload.get("raceNumber"),
            "track": track, "start_number": str(number), "horse_name": name,
            "odds": odds, "result_status": status, "finish_position": finish,
            "scratched": str(scratched).strip().lower() in {"1", "true", "yes", "struken"},
            "market_raw": share,
        })
    return pd.DataFrame(out)


def main():
    if not DB.exists() or not OOF.exists():
        raise SystemExit(f"Saknar {DB if not DB.exists() else OOF}. Kör jämförelsen först.")
    print("[1/5] Läser OOF-prognoser och ATG-data...", flush=True)
    pred = pd.read_csv(OOF, dtype={"race_id": "string", "start_number": "string"})
    pred = pred[pred.target_name.eq("target_win") & pred.model_version.isin(MODELS)].copy()
    pred["race_date"] = pd.to_datetime(pred.race_date, errors="coerce")
    pred["raw_probability"] = pd.to_numeric(pred.raw_probability, errors="coerce")
    pred["target_win"] = pd.to_numeric(pred.target_win, errors="coerce")
    pred = pred.dropna(subset=["race_id", "race_date", "start_number", "raw_probability", "target_win"])
    pred["race_key"] = pred.race_date.dt.strftime("%Y-%m-%d") + "::" + pred.race_id.astype(str)
    market = load_market()
    market = market[~market.scratched].copy()
    market["market_raw"] = pd.to_numeric(market.market_raw, errors="coerce")
    market = market[market.market_raw.notna() & (market.market_raw >= 0)].copy()
    market["race_key"] = market.race_date + "::" + market.race_id
    market["market_sum"] = market.groupby(["game_type", "race_key"]).market_raw.transform("sum")
    market["market_pct"] = 100 * market.market_raw / market.market_sum.replace(0, np.nan)

    print("[2/5] Matchar samma lopp och startfält...", flush=True)
    runners = []
    race_count = 0
    for (game, key), m in market.groupby(["game_type", "race_key"], sort=False):
        if not np.isfinite(m.market_pct).all() or m.market_sum.iloc[0] <= 0:
            continue
        p = pred[pred.race_key.eq(key)]
        if p.empty:
            continue
        m = m.sort_values("start_number")
        market_set = set(m.start_number)
        model_frames = {}
        valid = True
        labels = None
        for model in MODELS:
            g = p[p.model_version.eq(model)].copy()
            if g.empty or g.start_number.duplicated().any() or set(g.start_number) != market_set:
                valid = False
                break
            g = g.sort_values("start_number")
            y = g.target_win.to_numpy(dtype=int)
            if int(y.sum()) != 1 or (labels is not None and not np.array_equal(y, labels)):
                valid = False
                break
            labels = y
            model_frames[model] = g
        if not valid:
            continue
        m = m.set_index("start_number").loc[model_frames[AI_MODEL].start_number].reset_index()
        ai = model_frames[AI_MODEL].raw_probability.to_numpy(dtype=float)
        ai = np.clip(ai, 1e-12, None)
        ai_pct = 100 * ai / ai.sum()
        ai_rank = pd.Series(ai_pct).rank(method="min", ascending=False).astype(int).to_numpy()
        market_pct = m.market_pct.to_numpy(dtype=float)
        market_rank = pd.Series(market_pct).rank(method="min", ascending=False).astype(int).to_numpy()
        y = labels
        g = model_frames[AI_MODEL].reset_index(drop=True)
        for i in range(len(g)):
            row = m.iloc[i]
            runners.append({
                "game_type": game, "race_key": key, "race_date": row.race_date,
                "track": row.track, "race_number": row.race_number,
                "start_number": row.start_number, "horse_name": row.horse_name,
                "odds": row.odds, "finish_position": row.finish_position,
                "result_status": row.result_status, "is_winner": int(y[i] == 1),
                "market_share_pct": float(market_pct[i]),
                "market_rank": int(market_rank[i]),
                "ai_probability_pct": float(ai_pct[i]), "ai_rank": int(ai_rank[i]),
                "ai_minus_market_pp": float(ai_pct[i] - market_pct[i]),
                "ai_market_ratio": float(ai_pct[i] / max(market_pct[i], 0.01)),
            })
        race_count += 1

    df = pd.DataFrame(runners)
    if df.empty:
        raise SystemExit("Inga lopp kunde matchas.")
    winners = df[df.is_winner.eq(1)].copy()
    winners["ai_found_winner_outside_market_top3"] = winners.ai_rank.le(3) & winners.market_rank.gt(3)
    focus_keys = set(winners.loc[winners.ai_found_winner_outside_market_top3, "race_key"])
    focus = df[df.race_key.isin(focus_keys)].copy()
    focus_winners = winners[winners.ai_found_winner_outside_market_top3].copy()
    if len(focus_winners) != 56:
        print(f"OBS: Antalet avviker från tidigare körning: {len(focus_winners)} (tidigare 56).")

    print("[3/5] Tar fram signaler och jämförelsemängder...", flush=True)
    summary = []
    for game, g in focus_winners.groupby("game_type"):
        summary.append({
            "game_type": game, "ai_found_winners": len(g),
            "median_market_share_pct": g.market_share_pct.median(),
            "median_ai_probability_pct": g.ai_probability_pct.median(),
            "median_ai_minus_market_pp": g.ai_minus_market_pp.median(),
            "median_ai_market_ratio": g.ai_market_ratio.median(),
            "median_market_rank": g.market_rank.median(),
            "median_ai_rank": g.ai_rank.median(),
        })
    summary = pd.DataFrame(summary)

    threshold_rows = []
    for ai_top in (1, 2, 3, 4):
        for share_max in (5, 8, 10, 12, 15, 20):
            selected = df[df.ai_rank.le(ai_top) & df.market_share_pct.le(share_max)]
            selected_races = set(selected.race_key)
            hit_races = set(winners[winners.race_key.isin(selected_races)].loc[
                lambda x: x.race_key.isin(set(x.loc[x.ai_rank.le(ai_top) & x.market_share_pct.le(share_max), "race_key"])), "race_key"
            ]) if False else set(winners.merge(
                selected[["race_key", "start_number"]], on=["race_key", "start_number"], how="inner"
            ).race_key)
            threshold_rows.append({
                "ai_rank_max": ai_top, "market_share_max_pct": share_max,
                "selected_horses": len(selected), "races_with_candidate": len(selected_races),
                "candidate_winners": len(hit_races),
                "winner_coverage_pct": 100 * len(hit_races) / race_count,
                "candidate_hit_rate_pct": 100 * len(hit_races) / max(len(selected_races), 1),
            })
    thresholds = pd.DataFrame(threshold_rows)

    print("[4/5] Sparar detaljrapporter...", flush=True)
    OUT.mkdir(exist_ok=True)
    focus_winners.sort_values(["game_type", "race_date", "track", "race_number"]).to_csv(
        OUT / "ai_market_56_winners_detail.csv", index=False
    )
    focus.sort_values(["game_type", "race_date", "track", "race_number", "ai_rank"]).to_csv(
        OUT / "ai_market_56_races_all_runners.csv", index=False
    )
    summary.to_csv(OUT / "ai_market_56_summary_by_game.csv", index=False)
    thresholds.to_csv(OUT / "ai_market_upset_thresholds_exploratory.csv", index=False)

    print("[5/5] KLART.")
    print(f"Matchade lopp: {race_count} | AI-top3/marknad-utanför-top3-vinnare: {len(focus_winners)}")
    print("\n=== DE 56 VINNARNA ===")
    cols = ["game_type", "race_date", "track", "race_number", "start_number",
            "horse_name", "market_share_pct", "market_rank", "ai_probability_pct",
            "ai_rank", "ai_minus_market_pp", "ai_market_ratio", "odds"]
    print(focus_winners[cols].sort_values(["game_type", "race_date", "track", "race_number"]).to_string(
        index=False, float_format=lambda x: f"{x:.2f}"
    ))
    print("\n=== SAMMANFATTNING PER SPELFORM ===")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print("\n=== UTFORSKANDE TRÖSKLAR (INTE VALIDERAT TEST) ===")
    print(thresholds.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print("\nFiler:")
    for name in ["ai_market_56_winners_detail.csv", "ai_market_56_races_all_runners.csv",
                 "ai_market_56_summary_by_game.csv", "ai_market_upset_thresholds_exploratory.csv"]:
        print(f"  models/{name}")
    print("OBS: Trösklarna är explorativa och får inte användas som bevis för framtida spelvärde.")


if __name__ == "__main__":
    main()
