"""Audit imported ATG history before any model training.

This is a read-only audit. It does not modify the database or train a model.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from trav_ai.storage import connect, extract_horses

DB_PATH = Path("data/trav_ai.sqlite3")
VALID_STATUSES = {"placerad", "opplacerad", "galopp", "diskvalificerad", "struken", "okänd"}


def as_number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def main():
    conn = connect(DB_PATH)
    issues = []
    warnings = []

    races = conn.execute(
        "SELECT race_id, payload_json FROM races ORDER BY race_id"
    ).fetchall()
    horses = conn.execute(
        """SELECT horse_key, race_id, horse_name, start_number, driver, trainer, finish_position,
                  finish_order, odds, scratched, galloped, disqualified,
                  result_status, payload_json
           FROM horses ORDER BY race_id, start_number"""
    ).fetchall()

    print("=== TRAV-AI DATAKVALITET ===")
    print(f"Databas: {DB_PATH.resolve()}")
    print(f"Omgångar: {conn.execute('SELECT COUNT(*) FROM meetings').fetchone()[0]}")
    print(f"Lopp: {len(races)}")
    print(f"Häststarter: {len(horses)}")

    status_counts = Counter(row["result_status"] or "NULL" for row in horses)
    print("\nResultatstatus:")
    for status, count in sorted(status_counts.items()):
        print(f"  {status}: {count}")

    # Check that every raw start in each race has a corresponding normalized row.
    print("\nKontroll av lopp och råstarter:")
    no_starts = 0
    count_mismatches = []
    raw_starts_without_result = 0
    # Build counts in memory once. Querying SQLite once per race caused a
    # full horses-table scan thousands of times on large historical databases.
    stored_counts = Counter(row["race_id"] for row in horses)
    for race in races:
        try:
            payload = json.loads(race["payload_json"])
        except (TypeError, json.JSONDecodeError):
            issues.append(f"Ogiltig JSON i lopp {race['race_id']}")
            continue
        starts = extract_horses(payload)
        stored_count = stored_counts.get(race["race_id"], 0)
        if not starts:
            no_starts += 1
        if len(starts) != stored_count:
            count_mismatches.append((race["race_id"], len(starts), stored_count))
        for start in starts:
            result = start.get("result")
            if not isinstance(result, dict) or not result:
                raw_starts_without_result += 1

    print(f"  Lopp utan identifierade starter: {no_starts}")
    print(f"  Lopp där råstarter != sparade starter: {len(count_mismatches)}")
    for race_id, raw_count, stored_count in count_mismatches[:10]:
        issues.append(
            f"Starter skiljer i {race_id}: rådata={raw_count}, databas={stored_count}"
        )
    print(f"  Starter utan result-objekt: {raw_starts_without_result}")
    if no_starts:
        issues.append(f"{no_starts} lopp saknar identifierade starter")
    if raw_starts_without_result:
        warnings.append(
            f"{raw_starts_without_result} starter saknar result-objekt i rådata"
        )

    # Check row-level completeness and plausibility.
    missing_names = sum(not (r["horse_name"] or "").strip() for r in horses)
    missing_drivers = sum(not (r["driver"] or "").strip() for r in horses)
    missing_trainers = sum(not (r["trainer"] or "").strip() for r in horses)
    duplicate_numbers = []
    active_zero_odds = 0
    invalid_odds = 0
    invalid_status = 0
    unknown_status = 0
    status_conflicts = 0
    missing_finish_for_placed = 0

    seen_numbers = set()
    for row in horses:
        try:
            raw = json.loads(row["payload_json"])
        except (TypeError, json.JSONDecodeError):
            issues.append(f"Ogiltig häst-JSON: {row['horse_key']}")
            continue
        horse_obj = raw.get("horse") if isinstance(raw.get("horse"), dict) else {}
        key = (row["race_id"], row["start_number"])
        if row["start_number"] and key in seen_numbers:
            duplicate_numbers.append(key)
        seen_numbers.add(key)

        odds = as_number(row["odds"])
        is_scratched = str(row["scratched"]).lower() in {"true", "1"}
        if odds is None:
            invalid_odds += 1
        elif odds < 0:
            invalid_odds += 1
        elif odds == 0 and not is_scratched:
            active_zero_odds += 1

        status = row["result_status"]
        if status not in VALID_STATUSES:
            invalid_status += 1
        if status == "okänd":
            unknown_status += 1
        if status == "placerad" and (as_number(row["finish_position"]) or 0) <= 0:
            missing_finish_for_placed += 1

        # A scratched start must not be classified as an active result.
        if is_scratched and status != "struken":
            status_conflicts += 1

    print("\nKontroll av fält:")
    print(f"  Saknar hästnamn: {missing_names}")
    print(f"  Saknar tränaruppgift i rådata: {missing_trainers}")
    print(f"  Saknar giltig oddsuppgift: {invalid_odds}")
    print(f"  Aktiva starter med odds 0: {active_zero_odds}")
    print(f"  Dubbletter av startnummer inom lopp: {len(duplicate_numbers)}")
    print(f"  Okänd status: {unknown_status}")
    print(f"  Ogiltiga statusvärden: {invalid_status}")
    print(f"  Struken/status-konflikter: {status_conflicts}")
    print(f"  Placerad utan positiv placering: {missing_finish_for_placed}")

    if missing_names:
        issues.append(f"{missing_names} starter saknar hästnamn")
    if duplicate_numbers:
        issues.append(f"{len(duplicate_numbers)} dubblerade startnummer inom lopp")
    if invalid_status:
        issues.append(f"{invalid_status} starter har ogiltig resultatstatus")
    if status_conflicts:
        issues.append(f"{status_conflicts} strukna starter har fel resultatstatus")
    if missing_finish_for_placed:
        issues.append(f"{missing_finish_for_placed} placerade saknar positiv placering")
    if active_zero_odds:
        warnings.append(f"{active_zero_odds} aktiva starter har odds 0")
    if unknown_status:
        warnings.append(f"{unknown_status} starter har status okänd")
    if invalid_odds:
        warnings.append(f"{invalid_odds} starter saknar numeriska eller har negativa odds")
    if missing_drivers:
        warnings.append(f"{missing_drivers} starter saknar föraruppgift")
    if missing_trainers:
        warnings.append(f"{missing_trainers} starter saknar tränaruppgift")

    orphaned = conn.execute(
        "SELECT COUNT(*) FROM horses h LEFT JOIN races r ON r.race_id=h.race_id WHERE r.race_id IS NULL"
    ).fetchone()[0]
    print(f"  Starter utan kopplat lopp: {orphaned}")
    if orphaned:
        issues.append(f"{orphaned} starter saknar kopplat lopp")

    conn.close()
    print("\n=== BEDÖMNING ===")
    if issues:
        print("UNDERKÄND – åtgärda felen innan modellträning.")
        for item in issues:
            print(f"  FEL: {item}")
    elif warnings:
        print("GRANSKNING KRÄVS – inga blockerande strukturfel hittades, men kontrollera varningarna.")
        for item in warnings:
            print(f"  VARNING: {item}")
    else:
        print("GODKÄND – grundläggande datakontroller passerade.")
    print("Ingen modell har tränats och databasen har inte ändrats.")


if __name__ == "__main__":
    main()
