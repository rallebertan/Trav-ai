"""Merge horse, driver and trainer historical features into one start-level file.

Join key: race_id + start_number. The driver file is the master because it
contains all imported starts. Missing horse/trainer history remains blank.
Aborts on duplicate keys or conflicting identities/labels.
No database changes and no model training.
Run: python merge_historical_features.py
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

HORSE = Path("data/historical_features.csv")
DRIVER = Path("data/driver_historical_features.csv")
TRAINER = Path("data/trainer_historical_features.csv")
OUTPUT = Path("data/combined_historical_features.csv")

KEY = ("race_id", "start_number")
IDENTITY = ("race_date", "horse_id", "horse_name", "current_finish_position",
            "current_result_status")


def read_csv(path):
    if not path.exists():
        raise SystemExit(f"Saknar {path}. Bygg först respektive historikfil.")
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        fields = reader.fieldnames or []
    if not rows:
        raise SystemExit(f"{path} är tom.")
    return rows, fields


def index_rows(rows, path):
    indexed = {}
    duplicates = []
    for row in rows:
        key = tuple(row.get(field, "").strip() for field in KEY)
        if not all(key):
            raise SystemExit(f"{path}: rad saknar lopp-ID eller startnummer: {key}")
        if key in indexed:
            duplicates.append(key)
        indexed[key] = row
    if duplicates:
        raise SystemExit(f"{path}: {len(duplicates)} dubblettnycklar, exempel: {duplicates[:5]}")
    return indexed


def main():
    horse_rows, horse_fields = read_csv(HORSE)
    driver_rows, driver_fields = read_csv(DRIVER)
    trainer_rows, trainer_fields = read_csv(TRAINER)

    horse = index_rows(horse_rows, HORSE)
    driver = index_rows(driver_rows, DRIVER)
    trainer = index_rows(trainer_rows, TRAINER)

    if not set(horse).issubset(set(driver)):
        raise SystemExit("Hästfilen innehåller startnycklar som saknas i kuskfilen.")
    if not set(trainer).issubset(set(driver)):
        raise SystemExit("Tränarfilen innehåller startnycklar som saknas i kuskfilen.")

    # Verify overlapping identity/target fields before selecting the master row.
    conflicts = Counter()
    for source_name, source in (("horse", horse), ("trainer", trainer)):
        for key, row in source.items():
            base = driver[key]
            for field in IDENTITY:
                left, right = base.get(field, "").strip(), row.get(field, "").strip()
                if left and right and left != right:
                    conflicts[(source_name, field)] += 1
    if conflicts:
        details = ", ".join(f"{name}.{field}={count}" for (name, field), count in conflicts.items())
        raise SystemExit("Identitets-/resultatkonflikter, avbryter sammanslagning: " + details)

    common = set(KEY) | set(IDENTITY)
    driver_feature_fields = [f for f in driver_fields if f not in common]
    horse_feature_fields = [f for f in horse_fields if f not in common]
    trainer_feature_fields = [f for f in trainer_fields if f not in common]
    output_fields = list(driver_fields)
    for field in horse_feature_fields + trainer_feature_fields:
        if field in output_fields:
            raise SystemExit(f"Kolumnkrock i sammanslagningen: {field}")
        output_fields.append(field)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    matched_horse = matched_trainer = 0
    with OUTPUT.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=output_fields)
        writer.writeheader()
        for base in driver_rows:
            key = tuple(base[field].strip() for field in KEY)
            horse_row = horse.get(key)
            trainer_row = trainer.get(key)
            output = dict(base)
            if horse_row:
                matched_horse += 1
                output.update({f: horse_row.get(f, "") for f in horse_feature_fields})
            else:
                output.update({f: "" for f in horse_feature_fields})
            if trainer_row:
                matched_trainer += 1
                output.update({f: trainer_row.get(f, "") for f in trainer_feature_fields})
            else:
                output.update({f: "" for f in trainer_feature_fields})
            writer.writerow(output)

    print("=== TRAV-AI: SAMMANSLAGNA HISTORIKFEATURES ===")
    print(f"Rader i huvudfilen (kusk): {len(driver_rows)}")
    print(f"Hästhistorik kopplad: {matched_horse}/{len(driver_rows)}")
    print(f"Tränarhistorik kopplad: {matched_trainer}/{len(driver_rows)}")
    print(f"Saknad hästhistorik: {len(driver_rows) - matched_horse}")
    print(f"Saknad tränarhistorik: {len(driver_rows) - matched_trainer}")
    print(f"Antal featurekolumner: {len(output_fields)}")
    print(f"Skapad fil: {OUTPUT}")
    print("Join: race_id + start_number. En rad per start.")
    print("Ingen databas ändras och ingen modell tränas.")


if __name__ == "__main__":
    main()
