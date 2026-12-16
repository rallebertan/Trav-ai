"""Read-only quality audit of data/driver_historical_features.csv.

Run after: python build_driver_features.py
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

PATH = Path("data/driver_historical_features.csv")


def as_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def main():
    if not PATH.exists():
        raise SystemExit("Saknar kuskfilen. Kör först python build_driver_features.py")

    with PATH.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise SystemExit("Kuskfilen innehåller inga rader.")

    print("=== TRAV-AI: KVALITETSKONTROLL KUSKHISTORIK ===")
    print(f"Rader: {len(rows)}")
    print(f"Unika kuskar: {len({r['driver_id'] for r in rows if r.get('driver_id')})}")
    print(f"Unika lopp: {len({r['race_id'] for r in rows if r.get('race_id')})}")
    dates = sorted({r["race_date"] for r in rows if r.get("race_date")})
    print(f"Datumintervall: {dates[0]} till {dates[-1]}" if dates else "Datum saknas")

    print("\n--- Historik före aktuell start ---")
    for field in ("driver_prior_starts", "track_prior_starts",
                  "method_prior_starts", "pair_prior_starts"):
        vals = [as_int(r.get(field, "")) for r in rows]
        print(f"{field:28} med historik: {sum(v > 0 for v in vals):4}/{len(vals)}"
              f" | median: {sorted(vals)[len(vals)//2]} | max: {max(vals)}")

    print("\n--- Saknade ID och indata ---")
    for field in ("driver_id", "driver_name", "horse_id", "track", "distance", "start_method"):
        missing = sum(not r.get(field, "").strip() for r in rows)
        print(f"{field:18} {missing:4} ({100*missing/len(rows):.1f}%)")

    print("\n--- Resultatfördelning ---")
    status = Counter(r.get("current_result_status", "") or "okänd" for r in rows)
    for name, count in sorted(status.items()):
        print(f"{name:22} {count:5} ({100*count/len(rows):.1f}%)")

    keys = Counter((r.get("race_id"), r.get("driver_id"), r.get("horse_id"), r.get("start_number")) for r in rows)
    duplicates = sum(n > 1 for n in keys.values())
    print("\n--- Konsistens ---")
    print(f"Dubblettkombinationer lopp/kusk/häst/startnummer: {duplicates}")

    print("\n--- Kuskernas historikdjup ---")
    by_driver = {}
    for r in rows:
        by_driver.setdefault(r["driver_id"], []).append(as_int(r.get("driver_prior_starts", "")))
    counts = sorted((max(v) for v in by_driver.values()), reverse=True)
    for label, n in (("Kuskar med minst 1 tidigare start", sum(x >= 1 for x in counts)),
                     ("Kuskar med minst 5 tidigare starter", sum(x >= 5 for x in counts)),
                     ("Kuskar med minst 10 tidigare starter", sum(x >= 10 for x in counts)),
                     ("Kuskar med minst 20 tidigare starter", sum(x >= 20 for x in counts))):
        print(f"{label}: {n}/{len(counts)}")

    print("\nIngen modell tränas och inga data ändras.")


if __name__ == "__main__":
    main()
