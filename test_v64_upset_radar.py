"""Historical V64 upset-radar pilot.

Compares four existing Trav-AI model rankings with the V64 money distribution.
All model training uses races strictly before the target race date. The market
share is used only as a separate ranking signal; it is NOT treated as a
calibrated win probability or compared directly with the model's top-three
probability.

Run: python test_v64_upset_radar.py
Optional: python test_v64_upset_radar.py --date 2026-12-10
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_error_analysis import DATA_PATH, MODEL_DIR, load_data, make_model
from evaluate_opponent_quality import add_opponent_features

DB_PATH = Path("data/trav_ai.sqlite3")
CONTEXT = ["post_position", "distance", "start_method", "track"]
RELATIVE_SOURCE = {
    "driver": [
        "driver_prior_starts", "driver_prior_win_rate", "driver_prior_top3_rate",
        "driver_prior_90d_win_rate", "driver_prior_365d_win_rate",
    ],
    "trainer": [
        "trainer_prior_starts", "trainer_prior_win_rate", "trainer_prior_top3_rate",
        "trainer_prior_90d_win_rate", "trainer_prior_365d_win_rate",
    ],
}
FIELD_COLS = [
    "current_field_strength", "current_field_best_opponent",
    "current_field_opponent_count",
]
VARIANTS = {
    "Kusk- och tränarmodellen": [],
    "Motståndarmodellen": [
        "opponent_strength_last3", "opponent_strength_last5",
        "opponent_strength_trend", "opponent_strength_best_last5",
        "opponent_history_races", *FIELD_COLS,
    ],
    "Form- och trendmodellen": [
        "opponent_strength_last3", "opponent_strength_last5",
        "opponent_strength_trend", "opponent_history_races",
    ],
    "Fältstyrkemodellen": FIELD_COLS,
}


def market_data() -> pd.DataFrame:
    if not DB_PATH.exists():
        raise SystemExit(f"Saknar databas: {DB_PATH}")
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute("""
            SELECT h.race_id, h.start_number, h.scratched, h.payload_json
            FROM horses h
            JOIN races r ON r.race_id=h.race_id
            JOIN meetings m ON m.game_id=r.game_id
            WHERE upper(m.game_type)='V64'
        """).fetchall()

    records = []
    for race_id, start_number, scratched, raw in rows:
        try:
            payload = json.loads(raw or "{}")
        except (TypeError, json.JSONDecodeError):
            payload = {}
        pools = payload.get("pools") if isinstance(payload.get("pools"), dict) else {}
        v64 = pools.get("V64") if isinstance(pools.get("V64"), dict) else {}
        value = v64.get("betDistribution")
        try:
            share = float(value) / 100.0 if value is not None else np.nan
        except (TypeError, ValueError):
            share = np.nan
        is_scratched = str(scratched or "").strip().lower() in {"1", "true", "yes", "struken"}
        records.append({
            "race_id": str(race_id),
            "start_number": str(start_number),
            "v64_share_pct": share,
            "market_scratched": is_scratched,
        })
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default=None, help="Valfritt datum YYYY-MM-DD")
    args = parser.parse_args()

    if not DATA_PATH.exists():
        raise SystemExit(f"Saknar {DATA_PATH}. Kör först featurebygget.")
    base, groups = load_data()
    raw = pd.read_csv(DATA_PATH, dtype={"race_id": "string", "start_number": "string"})
    raw["race_date"] = pd.to_datetime(raw["race_date"], errors="coerce")
    raw = add_opponent_features(raw)

    for col in FIELD_COLS:
        if col not in raw.columns:
            raise SystemExit(f"Saknar fältstyrkefeature: {col}")
        raw[col] = pd.to_numeric(raw[col], errors="coerce")

    merge_cols = [
        "race_id", "start_number",
        "opponent_strength_last3", "opponent_strength_last5",
        "opponent_strength_trend", "opponent_strength_best_last5",
        "opponent_history_races", *FIELD_COLS,
    ]
    # Keep the standard-race training population, but score every imported
    # V64 target race. load_data() intentionally filters unusual distances,
    # tracks and start methods for general model evaluation; that filter must
    # not silently remove V64 legs from the upset-radar target set.
    base = base.drop(columns=[c for c in merge_cols[2:] if c in base.columns])
    base = base.merge(
        raw[merge_cols], on=["race_id", "start_number"],
        how="left", validate="one_to_one"
    )
    base["race_id"] = base["race_id"].astype(str)
    base["start_number"] = base["start_number"].astype(str)
    base["race_date"] = pd.to_datetime(base["race_date"], errors="coerce")

    target_pool = raw.copy()
    target_pool["race_id"] = target_pool["race_id"].astype(str)
    target_pool["start_number"] = target_pool["start_number"].astype(str)
    target_pool["race_date"] = pd.to_datetime(target_pool["race_date"], errors="coerce")

    base_numeric = groups["trainer"] + groups["driver"]
    numeric = []
    for col in base_numeric:
        if col in base.columns and pd.to_numeric(base[col], errors="coerce").notna().any():
            base[col] = pd.to_numeric(base[col], errors="coerce")
            if col in target_pool.columns:
                target_pool[col] = pd.to_numeric(target_pool[col], errors="coerce")
            numeric.append(col)

    rank_features = []
    for source_cols in RELATIVE_SOURCE.values():
        for col in source_cols:
            if col not in base.columns or col not in target_pool.columns:
                continue
            feature = f"rel_rank__{col}"
            base[feature] = pd.to_numeric(base[col], errors="coerce").groupby(base["race_id"]).rank(method="average", pct=True)
            target_pool[feature] = pd.to_numeric(target_pool[col], errors="coerce").groupby(target_pool["race_id"]).rank(method="average", pct=True)
            rank_features.append(feature)

    categorical = [c for c in CONTEXT if c in base.columns and c in target_pool.columns]

    market = market_data()
    if market.empty:
        raise SystemExit("Hittade inga importerade V64-marknadsandelar.")
    market["race_id"] = market["race_id"].astype(str)
    market["start_number"] = market["start_number"].astype(str)
    market = market[~market.market_scratched].copy()
    market_totals = market.groupby("race_id").v64_share_pct.sum(min_count=1)
    valid_market_races = set(market_totals[market_totals.between(98.0, 102.0)].index)
    if not valid_market_races:
        raise SystemExit("Inga V64-lopp har verifierad marknadssumma 98–102%. Kontrollera importen.")
    market = market[market.race_id.isin(valid_market_races)].copy()

    target = target_pool.merge(
        market[["race_id", "start_number", "v64_share_pct"]],
        on=["race_id", "start_number"], how="inner", validate="one_to_one"
    )
    if args.date:
        target = target[target.race_date.eq(pd.Timestamp(args.date))].copy()
    print(
        f"V64-marknadsraces med verifierad summa: {len(valid_market_races)} | "
        f"målstarter efter matchning: {len(target)} | "
        f"målomgångar: {target.race_id.nunique()}"
    )
    if target.empty:
        raise SystemExit("Inga V64-starter med verifierad marknadsdata matchar datumet/modellunderlaget.")
    output = []
    for race_date, target_day in target.groupby(target.race_date.dt.strftime("%Y-%m-%d"), sort=True):
        train = base[
            (base.race_date < pd.Timestamp(race_date))
            & base["current_result_status"].isin(["placerad", "opplacerad", "galopp", "diskvalificerad"])
        ].copy()
        train["target_top3"] = (
            train.current_result_status.eq("placerad")
            & pd.to_numeric(train.current_finish_position, errors="coerce").between(1, 3)
        ).astype(int)
        if train.empty or train.target_top3.nunique() < 2:
            print(f"Hoppar över {race_date}: otillräcklig historisk träning.")
            continue

        scored_variants = []
        for label, extra in VARIANTS.items():
            selected = list(dict.fromkeys(
                c for c in numeric + rank_features + extra
                if c in train.columns and c in target_day.columns
            ))
            if not selected:
                continue
            model = make_model(selected, categorical)
            model.fit(train[selected + categorical], train.target_top3)
            scored = target_day.copy()
            scored["top3_probability"] = model.predict_proba(
                scored[selected + categorical]
            )[:, 1]
            scored["model_rank"] = scored.groupby("race_id").top3_probability.rank(
                method="first", ascending=False
            ).astype(int)
            scored["model_name"] = label
            scored_variants.append(scored)

        if not scored_variants:
            continue
        all_scored = pd.concat(scored_variants, ignore_index=True)
        for race_id, race in all_scored.groupby("race_id", sort=False):
            meta = race.iloc[0]
            market_race = race.drop_duplicates(["start_number"]).copy()
            market_race["market_rank"] = market_race.v64_share_pct.rank(
                method="min", ascending=False
            ).astype(int)
            model_pivot = race.pivot_table(
                index=["start_number", "horse_name"],
                columns="model_name", values="model_rank", aggfunc="first"
            )
            prob_pivot = race.pivot_table(
                index=["start_number", "horse_name"],
                columns="model_name", values="top3_probability", aggfunc="first"
            )
            market_pivot = market_race.set_index(["start_number", "horse_name"])
            joined = model_pivot.join(prob_pivot, rsuffix="_prob").join(
                market_pivot[["v64_share_pct", "market_rank", "current_finish_position",
                              "current_result_status"]], how="left"
            )
            rank_cols = list(VARIANTS.keys())
            present_ranks = [c for c in rank_cols if c in joined.columns]
            present_probs = [c for c in rank_cols if c in prob_pivot.columns]
            joined["ai_mean_rank"] = joined[present_ranks].mean(axis=1)
            joined["ai_top3_votes"] = joined[present_ranks].le(3).sum(axis=1)
            joined["ai_mean_top3_probability"] = prob_pivot[present_probs].mean(axis=1)
            joined["rank_advantage"] = joined["market_rank"] - joined["ai_mean_rank"]
            # Pilot flag: low market support, strong AI rank and at least one model
            # independently placing the horse in its top three.
            joined["upset_candidate"] = (
                joined.v64_share_pct.le(10.0)
                & joined.ai_mean_rank.le(4.0)
                & joined.ai_top3_votes.ge(1)
            )
            joined = joined.sort_values(
                ["upset_candidate", "rank_advantage", "ai_mean_rank", "v64_share_pct"],
                ascending=[False, False, True, True]
            )
            print(f"\n=== {meta.track} | lopp {meta.get('race_number', '?')} | {race_date} ===")
            print(joined[[
                "v64_share_pct", "market_rank", "ai_mean_rank", "ai_top3_votes",
                "rank_advantage", "upset_candidate", "current_finish_position",
                "current_result_status"
            ]].to_string(float_format=lambda x: f"{x:.2f}"))

            for (horse_no, horse_name), row in joined.iterrows():
                output.append({
                    "race_date": race_date, "race_id": race_id,
                    "track": meta.track, "race_number": meta.get("race_number"),
                    "start_number": horse_no, "horse_name": horse_name,
                    "v64_share_pct": row.get("v64_share_pct"),
                    "market_rank": row.get("market_rank"),
                    "ai_mean_rank": row.get("ai_mean_rank"),
                    "ai_top3_votes": row.get("ai_top3_votes"),
                    "ai_mean_top3_probability": row.get("ai_mean_top3_probability"),
                    "rank_advantage": row.get("rank_advantage"),
                    "upset_candidate": bool(row.get("upset_candidate")),
                    "finish_position": row.get("current_finish_position"),
                    "result_status": row.get("current_result_status"),
                    **{c: row.get(c) for c in rank_cols},
                })

    if not output:
        raise SystemExit("Inga resultat skapades.")
    result = pd.DataFrame(output)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    path = MODEL_DIR / "v64_upset_radar_pilot.csv"
    result.to_csv(path, index=False)
    candidates = result[result.upset_candidate]
    settled = result[result.result_status.eq("placerad")]
    winners = settled[settled.finish_position.eq(1)]
    candidate_winners = candidates[candidates.finish_position.eq(1)]
    candidate_top3 = candidates[pd.to_numeric(candidates.finish_position, errors="coerce").between(1, 3)]
    print("\n=== SKRÄLLRADAR – PILOT ===")
    print(f"Lopp analyserade: {result.race_id.nunique()} | Häststarter: {len(result)}")
    print(f"Starter med verifierad V64-insatsandel: {result.v64_share_pct.notna().sum()}/{len(result)}")
    print(f"Skrällkandidater (<=10% marknadsandel, AI-medelrank <=4, minst en modell topp 3): {len(candidates)}")
    print(f"Kandidater som vann: {len(candidate_winners)}")
    print(f"Kandidater som kom topp 3: {len(candidate_top3)}")
    print(f"Alla identifierade vinnare i testet: {len(winners)}")
    print(f"Resultat sparat: {path}")
    print("OBS: Retrospektivt test med historik strikt före tävlingsdagen; inte en sparad förhandsprognos.")
    print("OBS: AI-rank och marknadsandel är olika mått. Detta mäter urval, inte spelvinst eller ROI.")


if __name__ == "__main__":
    main()
