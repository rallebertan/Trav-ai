"""Read-only quality audit of trainer historical features.

Run after: python build_trainer_features.py
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

PATH = Path("data/trainer_historical_features.csv")


def as_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def main():
    if not PATH.exists():
        raise SystemExit("Saknar tränarfilen. Kör först python build_trainer_features.py")
    with PATH.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise SystemExit("Tränarfilen innehåller inga rader.")

    print("=== TRAV-AI: KVALITETSKONTROLL TRÄNARHISTORIK ===")
    print(f"Rader: {len(rows)}")
    print(f"Unika tränare: {len({r['trainer_id'] for r in rows if r.get('trainer_id')})}")
    print(f"Unika lopp: {len({r['race_id'] for r in rows if r.get('race_id')})}")
    dates = sorted({r["race_date"] for r in rows if r.get("race_date")})
    print(f"Datumintervall: {dates[0]} till {dates[-1]}" if dates else "Datum saknas")

    print("\n--- Historik före aktuell start ---")
    for field in ("trainer_prior_starts", "track_prior_starts",
                  "horse_pair_prior_starts", "driver_pair_prior_starts"):
        vals = [as_int(r.get(field, "")) for r in rows]
        print(f"{field:28} med historik: {sum(v > 0 for v in vals):5}/{len(vals)}"
              f" | median: {sorted(vals)[len(vals)//2]} | max: {max(vals)}")

    print("\n--- Saknade ID och indata ---")
    for field in ("trainer_id", "trainer_name", "driver_id", "horse_id", "track"):
        missing = sum(not r.get(field, "").strip() for r in rows)
        print(f"{field:18} {missing:5} ({100*missing/len(rows):.1f}%)")

    print("\n--- Resultatfördelning ---")
    status = Counter(r.get("current_result_status", "") or "okänd" for r in rows)
    for name, count in sorted(status.items()):
        print(f"{name:22} {count:5} ({100*count/len(rows):.1f}%)")

    keys = Counter((r.get("race_id"), r.get("trainer_id"), r.get("horse_id"), r.get("start_number")) for r in rows)
    duplicates = sum(n > 1 for n in keys.values())
    print("\n--- Konsistens ---")
    print(f"Dubblettkombinationer lopp/tränare/häst/startnummer: {duplicates}")

    print("\nIngen modell tränas och inga data ändras.")


if __name__ == "__main__":
    main()
