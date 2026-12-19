"""Build a budget-constrained V75 ticket from a frozen TRAV-AI forecast.

Research helper only. It never submits bets. Uses the latest frozen consensus
for the selected date/track and, when available, ATG V75 betDistribution from
the locally stored race cards. V75 costs SEK 0.60 per row.
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

MODEL_DIR = Path("models")
DB_PATH = Path("data/trav_ai.sqlite3")
ROW_PRICE = 0.60


def load_market_shares(db_path: Path) -> pd.DataFrame:
    if not db_path.exists():
        return pd.DataFrame(columns=["race_id", "start_number", "market_share_pct"])
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            "SELECT race_id, start_number, scratched, payload_json FROM horses"
        ).fetchall()
    result = []
    for race_id, start_number, scratched, raw in rows:
        try:
            payload = json.loads(raw or "{}")
        except (TypeError, json.JSONDecodeError):
            continue
        pools = payload.get("pools") if isinstance(payload.get("pools"), dict) else {}
        pool = next((v for k, v in pools.items()
                     if str(k).upper() == "V75" and isinstance(v, dict)), {})
        raw_share = pool.get("betDistribution")
        try:
            share = float(raw_share) / 100.0 if raw_share is not None else np.nan
        except (TypeError, ValueError):
            share = np.nan
        is_scratched = str(scratched or "").strip().lower() in {
            "1", "true", "yes", "struken"
        }
        result.append({
            "race_id": str(race_id),
            "start_number": str(start_number),
            "market_share_pct": share,
            "market_scratched": is_scratched,
        })
    if not result:
        return pd.DataFrame(columns=["race_id", "start_number", "market_share_pct"])
    return pd.DataFrame(result).drop_duplicates(["race_id", "start_number"], keep="last")


def v75_race_ids(db_path: Path, target_date: str) -> set[str]:
    if not db_path.exists():
        return set()
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            """SELECT DISTINCT r.race_id
               FROM meetings m JOIN races r ON r.game_id=m.game_id
               WHERE upper(m.game_type)='V75' AND m.race_date=?""",
            (target_date,),
        ).fetchall()
    return {str(row[0]) for row in rows}


def latest_consensus(target_date: str, track: str) -> Path:
    paths = sorted(
        MODEL_DIR.glob(f"prospective_consensus_predictions_{target_date.replace('-', '')}_*.csv"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for path in paths:
        df = pd.read_csv(path, dtype={"race_id": "string", "start_number": "string"})
        if not df.empty and df["track"].astype(str).str.casefold().eq(track.casefold()).any():
            return path
    raise SystemExit(
        f"Hittar ingen fryst konsensusprognos för {target_date} på {track}. "
        f"Kör först: python lock_live_predictions.py --date {target_date} --track {track}"
    )


def main():
    parser = argparse.ArgumentParser(description="Bygg ett V75-system från fryst TRAV-AI-prognos.")
    parser.add_argument("--date", required=True, help="YYYY-MM-DD")
    parser.add_argument("--track", default="Halmstad")
    parser.add_argument("--budget", type=float, default=100.0, help="Budget i kronor")
    parser.add_argument("--strategy", choices=["ai", "market", "hybrid"], default="hybrid")
    parser.add_argument("--db", default=str(DB_PATH))
    args = parser.parse_args()

    if args.budget < ROW_PRICE:
        raise SystemExit("Budgeten måste vara minst 0,60 kr.")
    path = latest_consensus(args.date, args.track)
    df = pd.read_csv(path, dtype={"race_id": "string", "start_number": "string"})
    df = df[df["track"].astype(str).str.casefold().eq(args.track.casefold())].copy()
    df["race_date"] = pd.to_datetime(df["race_date"], errors="coerce")
    df = df[df["race_date"].dt.strftime("%Y-%m-%d").eq(args.date)]
    v75_ids = v75_race_ids(Path(args.db), args.date)
    if not v75_ids:
        raise SystemExit(
            "Hittar ingen importerad V75-omgång för datumet. "
            "Kör import_history.py för V75 efter att prognosen har låsts."
        )
    df = df[df["race_id"].astype(str).isin(v75_ids)].copy()
    df["model_rank"] = pd.to_numeric(df["model_rank"], errors="coerce")
    df["model_probability_top3"] = pd.to_numeric(df["model_probability_top3"], errors="coerce")
    df["start_number"] = df["start_number"].astype(str)
    if df.empty:
        raise SystemExit("Prognosfilen saknar starter för vald dag och bana.")

    # The V75 card is seven consecutive races. Require exactly seven to avoid
    # silently building a partial ticket from an incomplete race-card import.
    legs = []
    for race_id, race in df.groupby("race_id", sort=False):
        race = race.sort_values(["model_rank", "start_number"]).copy()
        race_number = pd.to_numeric(race["race_number"], errors="coerce").iloc[0]
        legs.append((int(race_number) if pd.notna(race_number) else 0, str(race_id), race))
    legs.sort(key=lambda item: (item[0], item[1]))
    if len(legs) != 7:
        found = ", ".join(f"lopp {n}" for n, _, _ in legs)
        raise SystemExit(
            f"Förväntade 7 V75-avdelningar men prognosen innehåller {len(legs)} lopp ({found}). "
            "Kontrollera att rätt omgång och samtliga lopp är låsta."
        )

    market = load_market_shares(Path(args.db))
    if not market.empty:
        df = df.merge(
            market[["race_id", "start_number", "market_share_pct", "market_scratched"]],
            on=["race_id", "start_number"], how="left",
        )
    else:
        df["market_share_pct"] = np.nan

    # Rebuild the per-leg frames after the market merge.
    leg_frames = []
    for race_no, race_id, _ in legs:
        race = df[df["race_id"].astype(str).eq(race_id)].copy()
        race = race[~race.get("market_scratched", pd.Series(False, index=race.index)).fillna(False)]
        race["model_rank"] = pd.to_numeric(race["model_rank"], errors="coerce")
        race["market_share_pct"] = pd.to_numeric(race["market_share_pct"], errors="coerce")
        race["market_rank"] = race["market_share_pct"].rank(method="min", ascending=False)
        # Relative rank scores are ordering signals, not win probabilities.
        race["ai_score"] = 1.0 / (race["model_rank"].fillna(len(race) + 1) + 0.5)
        if race["market_share_pct"].notna().any():
            race["market_score"] = race["market_share_pct"].fillna(0).clip(lower=0)
            max_market = race["market_score"].max()
            race["market_score"] = race["market_score"] / max_market if max_market > 0 else 0
        else:
            race["market_score"] = np.nan
        if args.strategy == "ai":
            race["score"] = race["ai_score"]
        elif args.strategy == "market":
            if race["market_score"].isna().all():
                raise SystemExit("Market-strategi vald men V75-marknadsandelar saknas i databasen.")
            race["score"] = race["market_score"].fillna(0)
        else:
            if race["market_score"].notna().any():
                race["score"] = 0.65 * race["ai_score"] / race["ai_score"].max() + 0.35 * race["market_score"].fillna(0)
                # A modest Skrällradar boost for AI-ranked outsiders, without
                # overriding the model ranking or pretending it is probability.
                upset = race["market_share_pct"].le(10) & race["model_rank"].le(4)
                race.loc[upset, "score"] *= 1.12
            else:
                race["score"] = race["ai_score"]
        race = race.sort_values(["score", "model_rank", "start_number"], ascending=[False, True, True])
        if race.empty:
            raise SystemExit(f"Lopp {race_no} saknar startande hästar efter strykningar.")
        # Convert within-race scores to a normalized ranking weight. This is
        # only an allocation heuristic, not a calibrated win probability.
        positive = race["score"].clip(lower=0).astype(float)
        total = float(positive.sum())
        race["allocation_weight"] = positive / total if total > 0 else 1.0 / len(race)
        race["selection_order"] = np.arange(1, len(race) + 1)
        leg_frames.append((race_no, race))

    # Allocate rows by marginal increase in approximate ticket coverage.
    # This avoids the previous failure mode where the raw score scale caused
    # almost the whole budget to be spent in only one or two legs.
    max_rows = int(math.floor((args.budget + 1e-9) / ROW_PRICE))
    if max_rows < 1:
        raise SystemExit("Budgeten måste räcka till minst en rad.")
    selected_counts = [1] * 7
    while True:
        current_rows = math.prod(selected_counts)
        best_leg = None
        best_gain = -1.0
        for i, (_, race) in enumerate(leg_frames):
            next_idx = selected_counts[i]
            if next_idx >= len(race):
                continue
            added_rows = current_rows // selected_counts[i]
            if current_rows + added_rows > max_rows:
                continue
            selected_mass = float(race.iloc[:selected_counts[i]]["allocation_weight"].sum())
            next_mass = float(race.iloc[next_idx]["allocation_weight"])
            # Relative gain in this leg's covered ranking mass per extra row.
            gain = math.log1p(next_mass / max(selected_mass, 1e-12)) / added_rows
            if gain > best_gain:
                best_gain, best_leg = gain, i
        if best_leg is None:
            break
        selected_counts[best_leg] += 1

    rows = math.prod(selected_counts)
    cost = rows * ROW_PRICE
    print("=== TRAV-AI | V75 SYSTEMFÖRSLAG ===")
    print(f"Datum: {args.date} | Bana: {args.track} | Strategi: {args.strategy}")
    print(f"Prognos: {path.name}")
    print(f"Budget: {args.budget:.2f} kr | Rader: {rows:,} | Kostnad: {cost:.2f} kr")
    print(f"Marknadsandelar: {'tillgängliga där de matchar' if df['market_share_pct'].notna().any() else 'saknas – AI-ranking används'}")
    for (race_no, race), count in zip(leg_frames, selected_counts):
        chosen = race.head(count)
        print(f"\nV75-{len([x for x in leg_frames if x[0] < race_no]) + 1} | Lopp {race_no} | {count} hästar")
        for _, horse in chosen.iterrows():
            market_text = f" | V75-andel {horse.market_share_pct:.2f}%" if pd.notna(horse.market_share_pct) else ""
            print(
                f"  {int(horse.selection_order)}. nr {horse.start_number} "
                f"{horse.horse_name} | AI-rank {horse.model_rank:.1f}{market_text}"
            )

    output = Path("models") / f"v75_system_{args.date.replace('-', '')}_{args.strategy}_{int(args.budget)}kr.csv"
    ticket_rows = []
    for leg_index, ((race_no, race), count) in enumerate(zip(leg_frames, selected_counts), start=1):
        for _, horse in race.head(count).iterrows():
            ticket_rows.append({
                "date": args.date, "track": args.track, "strategy": args.strategy,
                "budget_requested": args.budget, "rows": rows, "cost_sek": round(cost, 2),
                "leg": leg_index, "race_number": race_no,
                "race_id": str(horse.race_id), "start_number": str(horse.start_number),
                "horse_name": horse.horse_name, "model_rank": horse.model_rank,
                "market_share_pct": horse.market_share_pct,
            })
    pd.DataFrame(ticket_rows).to_csv(output, index=False, encoding="utf-8-sig")
    print(f"\nSystem sparat: {output}")
    print("OBS: Detta är ett analysförslag, inte ett automatiskt spel. Kontrollera strykningar och startlistor före spel.")
    print("AI-rank och marknadsandel är ranking-/marknadssignaler, inte kalibrerade vinstchanser.")


if __name__ == "__main__":
    main()
