"""Historical V64 upset-radar pilot.

Scores imported V64 races using four existing Trav-AI model variants trained
strictly before the race date, then compares model ranks with ATG V64 pool
betDistribution and actual outcomes. This is a retrospective diagnostic, not
a saved pre-race forecast and not a profitability test.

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

from evaluate_error_analysis import (
    DATA_PATH, MODEL_DIR, PREFIXES, load_data, make_model
)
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


def market_data():
    if not DB_PATH.exists():
        raise SystemExit(f"Saknar databas: {DB_PATH}")
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("""
        SELECT h.race_id, h.start_number, h.payload_json
        FROM horses h
        JOIN races r ON r.race_id=h.race_id
        JOIN meetings m ON m.game_id=r.game_id
        WHERE upper(m.game_type)='V64'
    """).fetchall()
    conn.close()
    records = []
    for race_id, start_number, raw in rows:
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
        records.append({
            "race_id": str(race_id),
            "start_number": str(start_number),
            "v64_share_pct": share,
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

    feature_names = [c for c in FIELD_COLS if c in raw.columns]
    for col in feature_names:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
    if len(feature_names) != len(FIELD_COLS):
        raise SystemExit("Saknar fältstyrkefeatures: " + ", ".join(set(FIELD_COLS)-set(feature_names)))

    base = base.drop(columns=[
        c for c in [
            "opponent_strength_last3", "opponent_strength_last5",
            "opponent_strength_trend", "opponent_strength_best_last5",
            "opponent_history_races", *FIELD_COLS
        ] if c in base.columns
    ])
    merge_cols = [
        "race_id", "start_number",
        "opponent_strength_last3", "opponent_strength_last5",
        "opponent_strength_trend", "opponent_strength_best_last5",
        "opponent_history_races", *FIELD_COLS,
    ]
    base = base.merge(
        raw[merge_cols], on=["race_id", "start_number"],
        how="left", validate="one_to_one"
    )

    market = market_data()
    base["race_id"] = base["race_id"].astype(str)
    base["start_number"] = base["start_number"].astype(str)
    base = base.merge(market, on=["race_id", "start_number"], how="left", validate="one_to_one")

    dates = sorted(base.loc[base["race_id"].str.contains("_6_", regex=False), "race_date"].dropna().dt.strftime("%Y-%m-%d").unique())
    if args.date:
        dates = [args.date]
    if not dates:
        raise SystemExit("Hittade inga V64-race i modellunderlaget. Kontrollera race_id-filter.")

    # Identify V64 races directly from the market snapshot IDs, not by guessing
    # the race number or track name.
    market_races = set(market["race_id"].astype(str))
    target = base[base["race_id"].astype(str).isin(market_races)].copy()
    if args.date:
        target = target[target.race_date.eq(pd.Timestamp(args.date))]
    if target.empty:
        raise SystemExit("Inga V64-starter matchar datumet i modellunderlaget.")

    base_numeric = groups["trainer"] + groups["driver"]
    numeric = []
    for col in base_numeric:
        if col in target.columns and pd.to_numeric(base[col], errors="coerce").notna().any():
            base[col] = pd.to_numeric(base[col], errors="coerce")
            target[col] = pd.to_numeric(target[col], errors="coerce")
            numeric.append(col)
    rank_features = []
    for source_cols in RELATIVE_SOURCE.values():
        for col in source_cols:
            if col not in base.columns:
                continue
            feature = f"rel_rank__{col}"
            base[feature] = pd.to_numeric(base[col], errors="coerce").groupby(base["race_id"]).rank(method="average", pct=True)
            target[feature] = pd.to_numeric(target[col], errors="coerce").groupby(target["race_id"]).rank(method="average", pct=True)
            rank_features.append(feature)
    categorical = [c for c in CONTEXT if c in base.columns]
    base["race_date"] = pd.to_datetime(base["race_date"], errors="coerce")
    target["race_date"] = pd.to_datetime(target["race_date"], errors="coerce")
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
            selected = numeric + rank_features + extra
            selected = list(dict.fromkeys(c for c in selected if c in train.columns and c in target_day.columns))
            if not selected:
                continue
            model = make_model(selected, categorical)
            model.fit(train[selected + categorical], train.target_top3)
            scored = target_day.copy()
            scored["prob"] = model.predict_proba(scored[selected + categorical])[:, 1]
            scored["model_rank"] = scored.groupby("race_id").prob.rank(method="first", ascending=False).astype(int)
            scored["model_name"] = label
            scored_variants.append(scored)

        if not scored_variants:
            continue
        all_scored = pd.concat(scored_variants, ignore_index=True)
        for race_id, race in all_scored.groupby("race_id", sort=False):
            race_meta = race.iloc[0]
            print(f"\n=== {race_meta.track} | lopp {race_meta.get('race_number', '?')} | {race_date} ===")
            model_piv = race.pivot_table(index=["start_number", "horse_name"], columns="model_name", values="model_rank", aggfunc="first")
            market_piv = race.drop_duplicates(["start_number", "horse_name"]).set_index(["start_number", "horse_name"])
            market_piv = market_piv[["v64_share_pct", "current_finish_position", "current_result_status"]]
            joined = model_piv.join(market_piv, how="left")
            rank_cols = list(VARIANTS.keys())
            joined["ai_mean_rank"] = joined[[c for c in rank_cols if c in joined.columns]].mean(axis=1)
            joined["ai_best_rank"] = joined[[c for c in rank_cols if c in joined.columns]].min(axis=1)
            joined["underdog_gap"] = joined["v64_share_pct"] - (100 / len(joined))
            joined = joined.sort_values(["ai_mean_rank", "v64_share_pct"], ascending=[True, True])
            print(joined.to_string(float_format=lambda x: f"{x:.2f}"))
            for (horse_no, horse_name), row in joined.iterrows():
                output.append({
                    "race_date": race_date, "race_id": race_id,
                    "track": race_meta.track, "race_number": race_meta.get("race_number"),
                    "start_number": horse_no, "horse_name": horse_name,
                    "v64_share_pct": row.get("v64_share_pct"),
                    "ai_mean_rank": row.get("ai_mean_rank"),
                    "ai_best_rank": row.get("ai_best_rank"),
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
    print("\n=== SKRÄLLRADAR – PILOT ===")
    print(f"Lopp analyserade: {result.race_id.nunique()} | Häststarter: {len(result)}")
    print(f"Starter med spelprocent: {result.v64_share_pct.notna().sum()}/{len(result)}")
    print(f"Resultat sparat: {path}")
    print("OBS: Retrospektivt test med historik strikt före tävlingsdagen; inte en sparad förhandsprognos.")
    print("OBS: Detta mäter ranking och marknadsskillnad, inte spelvinst eller ROI.")


if __name__ == "__main__":
    main()
