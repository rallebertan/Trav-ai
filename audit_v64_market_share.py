"""Build a read-only V64 market-share audit from imported ATG snapshots.

Checks whether per-runner V64 betDistribution can be converted into percentages.
Does not modify SQLite, train models, or change live predictions.

Run: python audit_v64_market_share.py
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd

DB = Path("data/trav_ai.sqlite3")


def main():
    if not DB.exists():
        raise SystemExit(f"Saknar databas: {DB}")
    conn = sqlite3.connect(DB)
    rows = conn.execute("""
        SELECT m.race_date, r.race_id, r.race_number, r.payload_json AS race_json,
               h.horse_name, h.start_number, h.finish_position, h.result_status,
               h.scratched, h.odds, h.payload_json AS horse_json
        FROM meetings m
        JOIN races r ON r.game_id=m.game_id
        JOIN horses h ON h.race_id=r.race_id
        WHERE upper(m.game_type)='V64'
        ORDER BY m.race_date, r.race_number, CAST(h.start_number AS INTEGER)
    """).fetchall()

    cols = [
        "race_date", "race_id", "race_number", "race_json", "horse_name",
        "start_number", "finish_position", "result_status", "scratched",
        "odds", "horse_json"
    ]
    df = pd.DataFrame(rows, columns=cols)
    print("=== V64 MARKNADSDATA ===")
    print(f"Importerade V64-starter: {len(df)}")
    if df.empty:
        print("Inga V64-starter hittades.")
        conn.close()
        return

    extracted = []
    for _, row in df.iterrows():
        try:
            horse = json.loads(row.horse_json or "{}")
        except (TypeError, json.JSONDecodeError):
            horse = {}
        pools = horse.get("pools") if isinstance(horse.get("pools"), dict) else {}
        v64 = pools.get("V64") if isinstance(pools.get("V64"), dict) else {}
        share = v64.get("betDistribution")
        try:
            share = float(share) if share is not None else None
        except (TypeError, ValueError):
            share = None
        try:
            odds = float(row.odds) if row.odds not in (None, "") else None
        except (TypeError, ValueError):
            odds = None
        extracted.append({
            "race_date": row.race_date,
            "race_id": row.race_id,
            "race_number": row.race_number,
            "horse_name": row.horse_name,
            "start_number": row.start_number,
            "finish_position": row.finish_position,
            "result_status": row.result_status,
            "scratched": row.scratched,
            "v64_bet_distribution_raw": share,
            "final_odds": odds,
        })

    out = pd.DataFrame(extracted)
    has = out.v64_bet_distribution_raw.notna()
    print(f"Starter med V64 betDistribution: {int(has.sum())}/{len(out)}")
    if not has.any():
        print("Ingen V64-marknadsandel hittades i hästarnas sparade payloads.")
        print("Kontrollera ATG-snapshotens struktur innan vi bygger skrälltestet.")
        conn.close()
        return

    print("\n=== KONTROLL PER LOPP ===")
    for race_id, race in out.groupby("race_id", sort=False):
        vals = race.v64_bet_distribution_raw.dropna()
        total = vals.sum()
        print(
            f"{race.race_date.iloc[0]} | lopp {race.race_number.iloc[0]} | "
            f"{len(race)} hästar | marknadsvärden {len(vals)} | "
            f"summa råvärden {total:.2f}"
        )
        print(race[[
            "start_number", "horse_name", "v64_bet_distribution_raw",
            "final_odds", "finish_position", "result_status"
        ]].to_string(index=False))

    totals = out.groupby("race_id").v64_bet_distribution_raw.sum().dropna()
    print("\n=== SKALA / PROCENTKONTROLL ===")
    if len(totals):
        print(f"Lopp med marknadsdata: {len(totals)}")
        print(f"Summa råvärde per lopp: min {totals.min():.2f} | median {totals.median():.2f} | max {totals.max():.2f}")
        if totals.between(9900, 10100).all():
            print("Tolkning: råvärdena verkar vara basis points (10000 = 100%).")
            out["v64_bet_share_pct"] = out.v64_bet_distribution_raw / 100
        elif totals.between(99, 101).all():
            print("Tolkning: råvärdena verkar redan vara procent (summa cirka 100).")
            out["v64_bet_share_pct"] = out.v64_bet_distribution_raw
        else:
            print("Tolkning: skalan är inte säkerställd. Vi normaliserar inte automatiskt.")
            out["v64_bet_share_pct"] = pd.NA

    path = Path("models/v64_market_share_audit.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(f"\nDetaljer sparade lokalt: {path}")
    print("Endast granskning/export. Ingen modell har tränats eller ändrats.")
    conn.close()


if __name__ == "__main__":
    main()
