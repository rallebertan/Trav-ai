"""Audit temporal cutoffs recorded by the historical feature builders.

Run after rebuilding all three historical feature files and merging them:
  python audit_temporal_leakage.py

This checks that the latest contributing historical date for each source is
strictly earlier than the current race date. It does not prove that ATG exposed
every raw source field before the race; publication-time verification remains
a separate limitation.
"""
from __future__ import annotations

import csv
from pathlib import Path

PATH = Path("data/combined_historical_features.csv")
CUTOFF_COLUMNS = (
    "horse_max_history_date",
    "driver_max_history_date",
    "trainer_max_history_date",
)


def main():
    if not PATH.exists():
        raise SystemExit(f"Saknar {PATH}. Bygg och slå ihop historikfilerna först.")

    totals = {name: 0 for name in CUTOFF_COLUMNS}
    with PATH.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        fields = set(reader.fieldnames or [])
        missing = set(("race_date", "race_id", "start_number", *CUTOFF_COLUMNS)) - fields
        if missing:
            raise SystemExit(
                "Saknar tidsstämpelkolumner. Kör om samtliga byggsteg efter git pull: "
                + ", ".join(sorted(missing))
            )

        rows = 0
        violations = []
        for row in reader:
            rows += 1
            race_date = (row.get("race_date") or "").strip()
            if not race_date:
                violations.append((row.get("race_id"), "saknar race_date"))
                continue
            for column in CUTOFF_COLUMNS:
                history_date = (row.get(column) or "").strip()
                if not history_date:
                    continue
                totals[column] += 1
                # ISO YYYY-MM-DD strings sort chronologically.
                if history_date >= race_date:
                    violations.append((row.get("race_id"), column, history_date, race_date))

    print("=== TRAV-AI: TIDSLÄCKAGEKONTROLL ===")
    print(f"Rader granskade: {rows}")
    for column in CUTOFF_COLUMNS:
        print(f"{column}: {totals[column]} rader med historikdatum")
    print(f"Brott mot strikt tidigare datum: {len(violations)}")
    if violations:
        print("Exempel på avvikelser:")
        for item in violations[:10]:
            print("  ", item)
        raise SystemExit("UNDERKÄND: historik innehåller datum som inte är före aktuell start.")

    print("GODKÄND: samtliga registrerade historikdatum ligger före aktuell tävlingsdag.")
    print("Begränsning: detta verifierar datumgränsen, inte exakt publiceringstid för ATG:s källdata.")


if __name__ == "__main__":
    main()
