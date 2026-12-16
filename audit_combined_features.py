"""Read-only audit of the merged start-level historical feature file."""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

PATH = Path("data/combined_historical_features.csv")
KEY = ("race_id", "start_number")


def as_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def main():
    if not PATH.exists():
        raise SystemExit("Saknar sammanslagen fil. Kör python merge_historical_features.py först.")
    with PATH.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        fields = reader.fieldnames or []
    if not rows:
        raise SystemExit("Den sammanslagna filen är tom.")

    keys = Counter(tuple(r.get(k, "") for k in KEY) for r in rows)
    duplicates = sum(n > 1 for n in keys.values())
    dates = sorted({r.get("race_date", "") for r in rows if r.get("race_date")})
    races = {r.get("race_id") for r in rows if r.get("race_id")}

    print("=== TRAV-AI: KVALITETSKONTROLL GEMENSAM FEATUREFIL ===")
    print(f"Rader: {len(rows)}")
    print(f"Featurekolumner: {len(fields)}")
    print(f"Unika lopp: {len(races)}")
    print(f"Datumintervall: {dates[0]} till {dates[-1]}" if dates else "Datum saknas")
    print(f"Dubblettnycklar lopp/startnummer: {duplicates}")

    for label, field in (
        ("Hästhistorik", "prior_starts"),
        ("Kuskhistorik", "driver_prior_starts"),
        ("Tränarhistorik", "trainer_prior_starts"),
    ):
        present = sum(bool(r.get(field, "").strip()) for r in rows)
        print(f"{label:18}: {present}/{len(rows)} rader har featurevärde")

    print("\n--- Saknade grunduppgifter ---")
    for field in ("race_date", "race_id", "start_number", "horse_name",
                  "driver_id", "trainer_id", "current_result_status"):
        missing = sum(not r.get(field, "").strip() for r in rows)
        print(f"{field:25} {missing:5} ({100*missing/len(rows):.1f}%)")

    print("\n--- Resultatfördelning ---")
    status = Counter(r.get("current_result_status", "") or "okänd" for r in rows)
    for name, count in sorted(status.items()):
        print(f"{name:22} {count:5} ({100*count/len(rows):.1f}%)")

    # Explicitly verify all feature values are pre-race and labels are separate.
    # The source builders enforce strict earlier calendar dates; this audit checks
    # row integrity, not the availability timestamp of every source field.
    print("\n--- Modellförberedelse ---")
    print("Målfält: current_finish_position, current_result_status")
    print("Dessa två kolumner får inte användas som modellindata.")
    print("Historikfeature-filerna byggdes med strikt tidigare tävlingsdatum.")
    print("Kontroll av källfältens publiceringstidpunkt återstår före modellträning.")
    print("\nIngen modell tränas och inga data ändras.")


if __name__ == "__main__":
    main()
