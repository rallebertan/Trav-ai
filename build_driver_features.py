"""Build leakage-safe historical driver features from earlier imported race dates.

Only starts on strictly earlier calendar dates contribute. Same-day races are
excluded because exact ordering can be ambiguous. Writes a separate CSV and
does not modify the database or train a model.

Run: python build_driver_features.py
"""
from __future__ import annotations

import csv
import json
import sqlite3
from collections import defaultdict
from datetime import date
from pathlib import Path

DB_PATH = Path("data/trav_ai.sqlite3")
OUT_PATH = Path("data/driver_historical_features.csv")


def load_json(value):
    try:
        data = json.loads(value)
        return data if isinstance(data, dict) else {}
    except (TypeError, json.JSONDecodeError):
        return {}


def int_or_none(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def date_or_none(value):
    try:
        return date.fromisoformat(str(value)[:10])
    except (TypeError, ValueError):
        return None


def person_name(person):
    if not isinstance(person, dict):
        return None
    parts = [person.get("firstName"), person.get("lastName")]
    name = " ".join(str(part).strip() for part in parts if part)
    return name or person.get("name") or person.get("shortName")


def main():
    if not DB_PATH.exists():
        raise SystemExit(f"Hittar inte databasen: {DB_PATH}")

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    race_info = {}
    for row in conn.execute("SELECT race_id, payload_json FROM races"):
        payload = load_json(row["payload_json"])
        track = payload.get("track") if isinstance(payload.get("track"), dict) else {}
        race_info[row["race_id"]] = {
            "date": date_or_none(payload.get("date")),
            "track": track.get("name"),
            "distance": payload.get("distance"),
            "start_method": payload.get("startMethod"),
        }

    starts = []
    missing_driver_id = 0
    missing_date = 0
    for row in conn.execute("""
        SELECT race_id, horse_name, start_number, finish_position,
               result_status, payload_json
        FROM horses
    """):
        payload = load_json(row["payload_json"])
        driver = payload.get("driver") if isinstance(payload.get("driver"), dict) else {}
        driver_id = driver.get("id")
        race = race_info.get(row["race_id"], {})
        race_date = race.get("date")
        if driver_id is None:
            missing_driver_id += 1
        if race_date is None:
            missing_date += 1
        if driver_id is None or race_date is None:
            continue
        starts.append({
            "driver_id": str(driver_id),
            "driver_name": person_name(driver) or "",
            "race_id": row["race_id"],
            "race_date": race_date,
            "horse_name": row["horse_name"] or "",
            "start_number": row["start_number"] or "",
            "track": race.get("track") or "",
            "distance": race.get("distance") or "",
            "start_method": race.get("start_method") or "",
            "finish_position": int_or_none(row["finish_position"]),
            "result_status": row["result_status"] or "okänd",
        })
    conn.close()

    by_driver = defaultdict(list)
    for start in starts:
        by_driver[start["driver_id"]].append(start)
    for history in by_driver.values():
        history.sort(key=lambda item: (item["race_date"], item["race_id"]))

    fields = [
        "race_date", "race_id", "driver_id", "driver_name", "horse_name",
        "start_number", "track", "distance", "start_method",
        "driver_prior_starts", "driver_prior_wins", "driver_prior_top3",
        "driver_prior_win_rate", "driver_prior_top3_rate",
        "driver_days_since_last_drive", "driver_last5_places",
        "driver_last5_wins", "current_finish_position", "current_result_status",
    ]
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    feature_rows = 0
    with OUT_PATH.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for current in sorted(starts, key=lambda item: (
            item["race_date"], item["race_id"], item["start_number"]
        )):
            history = [
                old for old in by_driver[current["driver_id"]]
                if old["race_date"] < current["race_date"]
                and old["result_status"] not in ("okänd", "struken")
            ]
            wins = sum(old["finish_position"] == 1 for old in history)
            top3 = sum(old["finish_position"] in (1, 2, 3) for old in history)
            last5 = history[-5:]
            days_since = (
                (current["race_date"] - history[-1]["race_date"]).days
                if history else ""
            )
            writer.writerow({
                "race_date": current["race_date"].isoformat(),
                "race_id": current["race_id"],
                "driver_id": current["driver_id"],
                "driver_name": current["driver_name"],
                "horse_name": current["horse_name"],
                "start_number": current["start_number"],
                "track": current["track"],
                "distance": current["distance"],
                "start_method": current["start_method"],
                "driver_prior_starts": len(history),
                "driver_prior_wins": wins,
                "driver_prior_top3": top3,
                "driver_prior_win_rate": round(wins / len(history), 4) if history else "",
                "driver_prior_top3_rate": round(top3 / len(history), 4) if history else "",
                "driver_days_since_last_drive": days_since,
                "driver_last5_places": "|".join(
                    str(item["finish_position"]) if item["finish_position"] is not None
                    else item["result_status"] for item in last5
                ),
                "driver_last5_wins": sum(item["finish_position"] == 1 for item in last5),
                "current_finish_position": current["finish_position"] if current["finish_position"] is not None else "",
                "current_result_status": current["result_status"],
            })
            feature_rows += 1

    print("=== TRAV-AI: HISTORISKA KUSKFEATURES ===")
    print(f"Starter med kusk-ID och datum: {len(starts)}")
    print(f"Starter med saknat kusk-ID: {missing_driver_id}")
    print(f"Starter med saknat tävlingsdatum: {missing_date}")
    print(f"Rader i kuskfilen: {feature_rows}")
    print(f"Unika kuskar med identifierbar historik: {len(by_driver)}")
    print(f"Skapad fil: {OUT_PATH}")
    print("\nMetod:")
    print("- Kusk identifieras med ATG:s kusk-ID, inte enbart namn.")
    print("- Endast starter från strikt tidigare tävlingsdatum används.")
    print("- Strukna och okända resultat räknas inte som genomförda kuskstarter.")
    print("- Nuvarande lopps resultat är endast målvärde, aldrig feature.")
    print("- Ingen modell tränas och databasen ändras inte.")


if __name__ == "__main__":
    main()
