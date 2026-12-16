"""Audit generated historical features and target labels.

Read-only. Does not train a model or change the database.
Run after build_historical_features.py:
  python audit_historical_features.py
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

FEATURES = Path("data/historical_features.csv")


def bucket(value):
    if value == 0:
        return "0"
    if value <= 2:
        return "1-2"
    if value <= 5:
        return "3-5"
    if value <= 10:
        return "6-10"
    return "11+"


def main():
    if not FEATURES.exists():
        raise SystemExit("Saknar data/historical_features.csv. Kör först python build_historical_features.py")

    with FEATURES.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))

    print("=== TRAV-AI: GRANSKNING AV HISTORIKFEATURES ===")
    print(f"Rader: {len(rows)}")
    if not rows:
        print("Ingen data att granska.")
        return

    history = Counter()
    targets = Counter()
    dates = sorted({row["race_date"] for row in rows if row.get("race_date")})
    horses = {row["horse_id"] for row in rows if row.get("horse_id")}
    races = {row["race_id"] for row in rows if row.get("race_id")}
    keys = Counter((row["race_id"], row["horse_id"], row["start_number"]) for row in rows)

    for row in rows:
        try:
            prior = int(row["prior_starts"])
        except (TypeError, ValueError):
            prior = -1
        history[bucket(prior)] += 1

        place = row.get("current_finish_position", "")
        status = row.get("current_result_status", "") or "okänd"
        if place == "1":
            targets["Vinst"] += 1
        elif place in ("2", "3"):
            targets["Topp 3 (ej vinst)"] += 1
        elif place:
            targets["Övrig officiell placering"] += 1
        else:
            targets[status] += 1

    print(f"Unika hästar i filen: {len(horses)}")
    print(f"Unika lopp i filen: {len(races)}")
    print(f"Datumintervall: {dates[0]} till {dates[-1]}" if dates else "Datum saknas")

    print("\n--- Hur mycket tidigare historik har starterna? ---")
    for label in ("0", "1-2", "3-5", "6-10", "11+"):
        count = history[label]
        print(f"  {label:8} {count:5} ({100*count/len(rows):.1f}%)")

    print("\n--- Målfördelning (aktuellt lopps resultat) ---")
    for label, count in sorted(targets.items()):
        print(f"  {label:32} {count:5} ({100*count/len(rows):.1f}%)")

    missing = Counter()
    for field in ("post_position", "distance", "start_method", "track", "driver", "trainer"):
        missing[field] = sum(not row.get(field, "").strip() for row in rows)
    print("\n--- Saknade potentiella indatafält ---")
    for field, count in missing.items():
        print(f"  {field:20} {count:5} ({100*count/len(rows):.1f}%)")

    duplicate_groups = sum(1 for count in keys.values() if count > 1)
    print("\n--- Konsistenskontroller ---")
    print(f"  Dubblettkombinationer lopp/häst/startnummer: {duplicate_groups}")
    print(f"  Rader utan tidigare historik: {history['0']}")
    print("  Historiken byggdes enbart från strikt tidigare tävlingsdatum.")
    print("  Detta är en kontroll av filen, inte ett bevis på att alla källfält")
    print("  var tillgängliga före start eller att historiken är komplett.")

    if dates:
        split_index = max(1, int(len(dates) * 0.8))
        print("\n--- Förslag till tidsbaserad utvärdering ---")
        print(f"  Tidig period (ca 80% datum): t.o.m. {dates[split_index-1]}")
        if split_index < len(dates):
            print(f"  Sen testperiod (ca 20% datum): fr.o.m. {dates[split_index]}")
        else:
            print("  För få datum för att skapa en separat testperiod.")

    print("\nIngen modell tränas. Ingen fil eller databas skrivs om.")


if __name__ == "__main__":
    main()
