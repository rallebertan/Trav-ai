"""Compare TRAV-AI win forecasts with ATG market shares on matched settled races.

Joins temporal OOF runner predictions to the game-specific ATG betDistribution
stored in data/trav_ai.sqlite3 by race_id + start_number. Only races with
identical runner sets, complete market shares, and exactly one labelled winner
are scored. No live predictions or database records are modified.

Run: python -u compare_ai_market.py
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
GAME_TYPES = ("V64", "V75", "V85")
RNG = np.random.default_rng(20261219)


def get_market():
    if not DB.exists():
        raise SystemExit(f"Saknar databas: {DB}")
    conn = sqlite3.connect(DB)
    rows = conn.execute("""
        SELECT upper(m.game_type), m.race_date, r.race_id, h.start_number,
               h.horse_name, h.result_status, h.finish_position, h.scratched,
               h.payload_json
        FROM meetings m
        JOIN races r ON r.game_id=m.game_id
        JOIN horses h ON h.race_id=r.race_id
        WHERE upper(m.game_type) IN ('V64','V75','V85')
    """).fetchall()
    conn.close()
    records = []
    for game_type, race_date, race_id, number, name, status, finish, scratched, raw in rows:
        try:
            horse = json.loads(raw or "{}")
            pools = horse.get("pools") if isinstance(horse.get("pools"), dict) else {}
            pool = next((v for k, v in pools.items()
                         if str(k).upper() == game_type and isinstance(v, dict)), {})
            share = pool.get("betDistribution")
            share = float(share) if share is not None else np.nan
        except (TypeError, ValueError, json.JSONDecodeError):
            share = np.nan
        records.append({
            "game_type": game_type, "db_race_date": race_date,
            "race_id": str(race_id), "start_number": str(number),
            "horse_name": name, "market_raw": share,
            "db_status": status, "db_finish": finish,
            "scratched": str(scratched).lower() == "true",
        })
    return pd.DataFrame(records)


def metrics(y, p):
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1)
    p = p / p.sum()
    winner = int(np.flatnonzero(y == 1)[0])
    order = np.argsort(-p)
    return {
        "log_loss": float(-np.log(p[winner])),
        "brier": float(np.square(p - y).sum()),
        "winner_probability": float(p[winner]),
        "winner_rank": int(np.flatnonzero(order == winner)[0] + 1),
        "winner_top3": int(np.flatnonzero(order == winner)[0] < 3),
        "top1_won": int(order[0] == winner),
        "top1_probability": float(p[order[0]]),
    }


def main():
    if not OOF.exists():
        raise SystemExit(f"Saknar {OOF}. Kör calibrate_probabilities.py först.")
    print("[1/6] Läser OOF-prognoser och ATG-marknadsandelar...", flush=True)
    pred = pd.read_csv(OOF, dtype={"race_id": "string", "start_number": "string"})
    required = {"race_id", "race_date", "start_number", "target_win",
                "raw_probability", "model_version", "target_name"}
    missing = required - set(pred.columns)
    if missing:
        raise SystemExit(f"OOF saknar kolumner: {sorted(missing)}")
    pred = pred[pred.target_name.eq("target_win") & pred.model_version.isin(MODELS)].copy()
    pred["race_date"] = pd.to_datetime(pred.race_date, errors="coerce")
    pred["raw_probability"] = pd.to_numeric(pred.raw_probability, errors="coerce")
    pred["target_win"] = pd.to_numeric(pred.target_win, errors="coerce")
    pred = pred.dropna(subset=["race_id", "race_date", "start_number", "raw_probability", "target_win"])
    pred["race_key"] = pred.race_date.dt.strftime("%Y-%m-%d") + "::" + pred.race_id.astype(str)

    market = get_market()
    if market.empty:
        raise SystemExit("Databasen innehåller inga V64/V75/V85-häststarter.")
    market["race_id"] = market.race_id.astype(str)
    market["start_number"] = market.start_number.astype(str)
    market["market_raw"] = pd.to_numeric(market.market_raw, errors="coerce")
    market["race_key"] = market.db_race_date.astype(str).str[:10] + "::" + market.race_id
    market = market[~market.scratched].copy()
    market = market[market.market_raw.notna() & (market.market_raw >= 0)].copy()
    market["market_sum"] = market.groupby(["game_type", "race_key"]).market_raw.transform("sum")
    market["market_probability"] = market.market_raw / market.market_sum.replace(0, np.nan)

    print("[2/6] Kontrollerar marknadstäckning och matchar startfält...", flush=True)
    rows = []
    excluded = {"no_market_race": 0, "incomplete_market": 0,
                "runner_mismatch": 0, "not_one_winner": 0}
    for (game_type, race_key), mkt in market.groupby(["game_type", "race_key"], sort=False):
        if not mkt.market_probability.notna().all() or mkt.market_sum.iloc[0] <= 0:
            excluded["incomplete_market"] += 1
            continue
        p_race = pred[pred.race_key.eq(race_key)]
        if p_race.empty:
            excluded["no_market_race"] += 1
            continue
        market_set = set(mkt.start_number)
        # One OOF row per model/runner is expected; require exact same set.
        by_model = {}
        valid = True
        labels = None
        for model in MODELS:
            g = p_race[p_race.model_version.eq(model)].copy()
            if g.empty or set(g.start_number) != market_set:
                valid = False
                break
            g = g.sort_values("start_number")
            y = g.target_win.to_numpy(dtype=int)
            if int(y.sum()) != 1 or (labels is not None and not np.array_equal(y, labels)):
                valid = False
                break
            labels = y
            by_model[model] = g
        if not valid:
            excluded["runner_mismatch"] += 1
            continue
        mkt = mkt.sort_values("start_number")
        # Match market order to prediction order exactly.
        market_map = mkt.set_index("start_number").market_probability.to_dict()
        market_p = np.array([market_map[x] for x in by_model[MODELS[0]].start_number.astype(str)])
        if not np.isfinite(market_p).all() or market_p.sum() <= 0:
            excluded["incomplete_market"] += 1
            continue
        market_p = market_p / market_p.sum()
        y = by_model[MODELS[0]].target_win.to_numpy(dtype=int)
        rows.append((game_type, race_key, y, market_p, by_model))
    if not rows:
        raise SystemExit("Inga lopp kunde matchas. Kontrollera race_id/startnummer mellan OOF och SQLite.")
    print(f"      Matchade lopp: {len(rows):,}")
    print(f"      Exkluderade: {excluded}", flush=True)

    print("[3/6] Beräknar marknad, AI och kombinationer...", flush=True)
    records = []
    for game_type, race_key, y, market_p, by_model in rows:
        records.append({"game_type": game_type, "race_key": race_key,
                        "strategy": "ATG market", **metrics(y, market_p)})
        for model, g in by_model.items():
            ai = g.raw_probability.to_numpy(dtype=float)
            ai = np.clip(ai, 1e-12, None)
            ai = ai / ai.sum()
            records.append({"game_type": game_type, "race_key": race_key,
                            "strategy": model, **metrics(y, ai)})
            if model == "opponent_full_prospective":
                for ai_weight in (0.25, 0.50, 0.75):
                    hybrid = ai_weight * ai + (1 - ai_weight) * market_p
                    records.append({
                        "game_type": game_type, "race_key": race_key,
                        "strategy": f"AI/marknad {int(ai_weight*100)}/{int((1-ai_weight)*100)}",
                        **metrics(y, hybrid),
                    })
    result = pd.DataFrame(records)

    print("[4/6] Summerar totalen och per spelform...", flush=True)
    summary = result.groupby(["game_type", "strategy"]).agg(
        races=("race_key", "nunique"),
        log_loss=("log_loss", "mean"),
        brier=("brier", "mean"),
        winner_top1_rate=("top1_won", "mean"),
        winner_top3_rate=("winner_top3", "mean"),
        mean_winner_probability=("winner_probability", "mean"),
    ).reset_index()
    overall = result.groupby("strategy").agg(
        races=("race_key", "nunique"), log_loss=("log_loss", "mean"),
        brier=("brier", "mean"), winner_top1_rate=("top1_won", "mean"),
        winner_top3_rate=("winner_top3", "mean"),
        mean_winner_probability=("winner_probability", "mean"),
    ).reset_index()

    print("[5/6] Räknar marknadsunderskattade vinnare och bootstrap...", flush=True)
    # The market-relative diagnostic is restricted to the best AI model candidate.
    underdog_rows = []
    for game_type, race_key, y, market_p, by_model in rows:
        g = by_model["opponent_full_prospective"].sort_values("start_number")
        ai = g.raw_probability.to_numpy(dtype=float)
        ai = np.clip(ai, 1e-12, None); ai /= ai.sum()
        winner = int(np.flatnonzero(y == 1)[0])
        ai_rank = int(np.argsort(-ai).tolist().index(winner) + 1)
        market_rank = int(np.argsort(-market_p).tolist().index(winner) + 1)
        underdog_rows.append({
            "game_type": game_type, "race_key": race_key,
            "winner_market_share_pct": float(market_p[winner] * 100),
            "winner_ai_probability_pct": float(ai[winner] * 100),
            "winner_ai_rank": ai_rank, "winner_market_rank": market_rank,
            "ai_found_winner_outside_market_top3": int(ai_rank <= 3 and market_rank > 3),
            "market_found_winner_outside_ai_top3": int(market_rank <= 3 and ai_rank > 3),
        })
    underdogs = pd.DataFrame(underdog_rows)
    deltas = []
    wide = result.pivot(index=["game_type", "race_key"], columns="strategy", values="log_loss")
    for strategy in ["ATG market", "opponent_last3_5_trend_prospective",
                     "current_field_strength_prospective",
                     "trainer_driver_context_plus_10_relative_ranks",
                     "AI/marknad 25/75", "AI/marknad 50/50", "AI/marknad 75/25"]:
        if strategy not in wide:
            continue
        d = (wide[strategy] - wide["opponent_full_prospective"]).dropna().to_numpy()
        if len(d):
            boot = RNG.choice(d, size=(1000, len(d)), replace=True).mean(axis=1)
            deltas.append({
                "strategy_minus_opponent_ai": strategy,
                "races": len(d), "mean_logloss_delta": float(d.mean()),
                "bootstrap_95_low": float(np.quantile(boot, .025)),
                "bootstrap_95_high": float(np.quantile(boot, .975)),
                "negative_favors_comparison_strategy": True,
            })
    paired = pd.DataFrame(deltas)

    OUT.mkdir(exist_ok=True)
    result.to_csv(OUT / "ai_market_race_results.csv", index=False)
    summary.to_csv(OUT / "ai_market_summary_by_game.csv", index=False)
    overall.to_csv(OUT / "ai_market_summary_overall.csv", index=False)
    underdogs.to_csv(OUT / "ai_market_underdog_winners.csv", index=False)
    paired.to_csv(OUT / "ai_market_paired_bootstrap.csv", index=False)

    print("[6/6] KLART. Resultat sparade.")
    print("\n=== TOTAL JÄMFÖRELSE ===")
    print(overall.sort_values("log_loss").to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== PER SPELFORM ===")
    print(summary.sort_values(["game_type", "log_loss"]).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== AI VS MARKNAD: VINNARE SOM MARKNADEN UNDERSKATTAT ===")
    print(f"AI rank 1-3, marknad utanför topp 3: {underdogs.ai_found_winner_outside_market_top3.sum()} / {len(underdogs)}")
    print(f"Marknad rank 1-3, AI utanför topp 3: {underdogs.market_found_winner_outside_ai_top3.sum()} / {len(underdogs)}")
    if len(underdogs):
        print(f"Median vinnande hästs marknadsandel: {underdogs.winner_market_share_pct.median():.2f}%")
    print("\n=== PARVIS BOOTSTRAP MOT MOTSTÅNDARMODELLEN ===")
    if not paired.empty:
        print(paired.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print("\nFiler:")
    for name in ["ai_market_race_results.csv", "ai_market_summary_by_game.csv",
                 "ai_market_summary_overall.csv", "ai_market_underdog_winners.csv",
                 "ai_market_paired_bootstrap.csv"]:
        print(f"  models/{name}")
    print("\nOBS: Historisk jämförelse på matchade lopp. Detta är inte ROI eller bevis på lönsamhet.")
    print("Marknadsandel är spelformsspecifik och har normaliserats inom respektive lopp.")


if __name__ == "__main__":
    main()
