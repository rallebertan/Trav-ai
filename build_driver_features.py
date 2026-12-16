"""Build leakage-safe historical driver and driver/horse features.

Only starts from strictly earlier calendar dates contribute. Same-day starts
are excluded because their order may be ambiguous. Writes a separate CSV;
never modifies the SQLite database and never trains a model.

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


def summarize(history, prefix, current_date):
    # Scratched starts are not driving performances; gallops and DQs remain starts.
    valid = [x for x in history if x['status'] not in ('', 'okänd', 'struken')]
    last5, last10 = valid[-5:], valid[-10:]
    wins = sum(x['place'] == 1 for x in valid)
    top3 = sum(x['place'] in (1, 2, 3) for x in valid)
    result = {
        f'{prefix}_starts': len(valid),
        f'{prefix}_wins': wins,
        f'{prefix}_top3': top3,
        f'{prefix}_win_rate': round(wins / len(valid), 4) if valid else '',
        f'{prefix}_top3_rate': round(top3 / len(valid), 4) if valid else '',
        f'{prefix}_last5_wins': sum(x['place'] == 1 for x in last5),
        f'{prefix}_last5_top3': sum(x['place'] in (1, 2, 3) for x in last5),
        f'{prefix}_last10_wins': sum(x['place'] == 1 for x in last10),
        f'{prefix}_last10_top3': sum(x['place'] in (1, 2, 3) for x in last10),
        f'{prefix}_days_since_last_start': (current_date - valid[-1]['date']).days if valid else '',
    }
    for days in (90, 365):
        window = [x for x in valid if 0 < (current_date - x['date']).days <= days]
        window_wins = sum(x['place'] == 1 for x in window)
        window_top3 = sum(x['place'] in (1, 2, 3) for x in window)
        result.update({
            f'{prefix}_{days}d_starts': len(window),
            f'{prefix}_{days}d_wins': window_wins,
            f'{prefix}_{days}d_top3': window_top3,
            f'{prefix}_{days}d_win_rate': round(window_wins / len(window), 4) if window else '',
            f'{prefix}_{days}d_top3_rate': round(window_top3 / len(window), 4) if window else '',
        })
    return result

def main():
    if not DB_PATH.exists():
        raise SystemExit(f"Hittar inte databasen: {DB_PATH}")

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    races = {}
    for row in conn.execute("SELECT race_id, payload_json FROM races"):
        payload = load_json(row["payload_json"])
        track = payload.get("track") if isinstance(payload.get("track"), dict) else {}
        races[row["race_id"]] = {
            "date": date_or_none(payload.get("date")),
            "track": track.get("name") or track.get("shortName") or "",
            "distance": int_or_none(payload.get("distance")),
            "start_method": payload.get("startMethod") or "",
        }

    starts = []
    missing_driver_id = missing_date = missing_horse_id = 0
    for row in conn.execute("""
        SELECT race_id, horse_name, start_number, finish_position,
               result_status, payload_json
        FROM horses
    """):
        payload = load_json(row["payload_json"])
        driver = payload.get("driver") if isinstance(payload.get("driver"), dict) else {}
        horse = payload.get("horse") if isinstance(payload.get("horse"), dict) else {}
        race = races.get(row["race_id"], {})
        race_date = race.get("date")
        driver_id = driver.get("id")
        horse_id = horse.get("id")
        if driver_id is None:
            missing_driver_id += 1
        if race_date is None:
            missing_date += 1
        if horse_id is None:
            missing_horse_id += 1
        if driver_id is None or race_date is None:
            continue
        name = " ".join(str(v).strip() for v in
                        (driver.get("firstName"), driver.get("lastName")) if v)
        starts.append({
            "driver_id": str(driver_id),
            "driver_name": name or driver.get("name") or driver.get("shortName") or "",
            "horse_id": str(horse_id) if horse_id is not None else "",
            "race_id": row["race_id"],
            "date": race_date,
            "horse_name": row["horse_name"] or "",
            "start_number": row["start_number"] or "",
            "track": race.get("track", ""),
            "distance": race.get("distance"),
            "start_method": race.get("start_method", ""),
            "place": int_or_none(row["finish_position"]),
            "status": row["result_status"] or "okänd",
        })
    conn.close()

    by_driver, by_pair = defaultdict(list), defaultdict(list)
    for item in starts:
        by_driver[item["driver_id"]].append(item)
        if item["horse_id"]:
            by_pair[(item["driver_id"], item["horse_id"])].append(item)
    for groups in (by_driver, by_pair):
        for history in groups.values():
            history.sort(key=lambda x: (x["date"], x["race_id"]))

    base_fields = [
        "race_date", "race_id", "driver_id", "driver_name", "horse_id", "driver_max_history_date",
        "horse_name", "start_number", "track", "distance", "start_method",
        "current_finish_position", "current_result_status",
    ]
    # Keep CSV columns synchronized with every statistic returned by summarize().
    stat_fields = list(summarize([], "driver_prior", date.today()).keys())
    stat_fields += list(summarize([], "track_prior", date.today()).keys())
    stat_fields += list(summarize([], "method_prior", date.today()).keys())
    stat_fields += list(summarize([], "pair_prior", date.today()).keys())
    fields = base_fields + stat_fields

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    feature_count = 0
    with OUT_PATH.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for current in sorted(starts, key=lambda x: (x["date"], x["race_id"], x["start_number"])):
            # Exclude same-day starts to prevent uncertain ordering/leakage.
            driver_history = [
                x for x in by_driver[current["driver_id"]]
                if x["date"] < current["date"] and x["status"] not in ("", "okänd")
            ]
            valid_driver_history = [x for x in driver_history if x["status"] not in ("", "okänd", "struken")]
            max_history_date = max((x["date"] for x in valid_driver_history), default=None)
            track_history = [x for x in driver_history
                             if current["track"] and x["track"] == current["track"]]
            method_history = [x for x in driver_history
                              if current["start_method"] and x["start_method"] == current["start_method"]]
            pair_history = [
                x for x in by_pair.get((current["driver_id"], current["horse_id"]), [])
                if current["horse_id"] and x["date"] < current["date"]
                and x["status"] not in ("", "okänd")
            ]

            output = {
                "race_date": current["date"].isoformat(),
                "race_id": current["race_id"],
                "driver_id": current["driver_id"],
                "driver_name": current["driver_name"],
                "horse_id": current["horse_id"],
                "horse_name": current["horse_name"],
                "start_number": current["start_number"],
                "driver_max_history_date": max_history_date.isoformat() if max_history_date else "",
                "track": current["track"],
                "distance": current["distance"] if current["distance"] is not None else "",
                "start_method": current["start_method"],
                "current_finish_position": current["place"] if current["place"] is not None else "",
                "current_result_status": current["status"],
            }
            output.update(summarize(driver_history, "driver_prior", current["date"]))
            output.update(summarize(track_history, "track_prior", current["date"]))
            output.update(summarize(method_history, "method_prior", current["date"]))
            output.update(summarize(pair_history, "pair_prior", current["date"]))
            writer.writerow(output)
            feature_count += 1

    print("=== TRAV-AI: HISTORISKA KUSKFEATURES ===")
    print(f"Starter i databasen: {len(starts) + missing_driver_id}")
    print(f"Starter med saknat kusk-ID: {missing_driver_id}")
    print(f"Starter med saknat tävlingsdatum: {missing_date}")
    print(f"Starter med saknat häst-ID (påverkar endast kusk/häst-par): {missing_horse_id}")
    print(f"Rader i kuskfilen: {feature_count}")
    print(f"Unika kuskar med identifierbar historik: {len(by_driver)}")
    print(f"Unika kusk/häst-par: {len(by_pair)}")
    print(f"Skapad fil: {OUT_PATH}")
    print("\nMetod:")
    print("- Kusk identifieras med ATG:s kusk-ID, inte enbart namn.")
    print("- Endast starter från strikt tidigare tävlingsdatum används.")
    print("- Strukna och okända resultat räknas inte som genomförda starter.")
    print("- Statistik beräknas totalt, per bana, per startmetod och för kusk/häst-par.")
    print("- Rullande 90/365 dagar samt senaste 5/10 starter beräknas separat.")
    print("- Livstidshistorik behålls som långsiktig bakgrund.")
    print("- Aktuellt lopps resultat sparas endast som målvärde, aldrig som feature.")
    print("- Ingen modell tränas och databasen ändras inte.")


if __name__ == "__main__":
    main()
