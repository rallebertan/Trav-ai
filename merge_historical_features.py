"""Merge horse, driver and trainer historical features into one start-level file.

Join key: race_id + start_number. Driver data is the master (all starts).
Shared descriptive columns already in the master are not duplicated.
Any genuine feature-name collision is source-prefixed automatically.
Missing horse/trainer rows remain blank. No database changes or model training.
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


def make_column_map(source_fields, existing_fields, source_prefix):
    mapping = {}
    for field in source_fields:
        if field in KEY or field in IDENTITY:
            continue
        # The driver/master row already carries shared race and start metadata.
        if field in existing_fields:
            continue
        output_name = field
        if output_name in mapping.values() or output_name in existing_fields:
            output_name = f"{source_prefix}_{field}"
        if output_name in existing_fields or output_name in mapping.values():
            raise SystemExit(f"Kan inte skapa unikt kolumnnamn för {source_prefix}.{field}")
        mapping[field] = output_name
    return mapping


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

    conflicts = Counter()
    for source_name, source in (("horse", horse), ("trainer", trainer)):
        for key, row in source.items():
            base = driver[key]
            for field in IDENTITY:
                left = base.get(field, "").strip()
                right = row.get(field, "").strip()
                if left and right and left != right:
                    conflicts[(source_name, field)] += 1
    if conflicts:
        details = ", ".join(
            f"{name}.{field}={count}" for (name, field), count in conflicts.items()
        )
        raise SystemExit("Identitets-/resultatkonflikter, avbryter: " + details)

    output_fields = list(driver_fields)
    horse_map = make_column_map(horse_fields, output_fields, "horse")
    output_fields.extend(horse_map.values())
    trainer_map = make_column_map(trainer_fields, output_fields, "trainer")
    output_fields.extend(trainer_map.values())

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
                output.update({dest: horse_row.get(src, "") for src, dest in horse_map.items()})
            if trainer_row:
                matched_trainer += 1
                output.update({dest: trainer_row.get(src, "") for src, dest in trainer_map.items()})
            writer.writerow(output)

    print("=== TRAV-AI: SAMMANSLAGNA HISTORIKFEATURES ===")
    print(f"Rader i huvudfilen (kusk): {len(driver_rows)}")
    print(f"Hästhistorik kopplad: {matched_horse}/{len(driver_rows)}")
    print(f"Tränarhistorik kopplad: {matched_trainer}/{len(driver_rows)}")
    print(f"Saknad hästhistorik: {len(driver_rows) - matched_horse}")
    print(f"Saknad tränarhistorik: {len(driver_rows) - matched_trainer}")
    print(f"Antal kolumner: {len(output_fields)}")
    print(f"Skapad fil: {OUTPUT}")
    print("Join: race_id + start_number. En rad per start.")
    print("Delade grundfält behålls en gång; historikfält från alla tre källor behålls.")
    print("Ingen databas ändras och ingen modell tränas.")


if __name__ == "__main__":
    main()
