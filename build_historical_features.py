"""Build leakage-safe historical horse features from earlier imported race dates.

Only races on strictly earlier calendar dates contribute to a start's features.
Same-day races are excluded because exact ordering may be ambiguous.
Writes data/historical_features.csv; never changes the SQLite database and
never trains a model.

Run: python build_historical_features.py
"""
from __future__ import annotations

import csv
import json
import sqlite3
from collections import defaultdict
from datetime import date
from pathlib import Path

DB_PATH = Path("data/trav_ai.sqlite3")
OUT_PATH = Path("data/historical_features.csv")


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


def main():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    races = {}
    for row in conn.execute("SELECT race_id, game_id, race_number, payload_json FROM races"):
        payload = load_json(row["payload_json"])
        races[row["race_id"]] = {
            "date": date_or_none(payload.get("date")),
            "race_number": row["race_number"],
            "track": (payload.get("track") or {}).get("name") if isinstance(payload.get("track"), dict) else None,
            "distance": payload.get("distance"),
            "start_method": payload.get("startMethod"),
            "scheduled_start": payload.get("scheduledStartTime"),
        }

    rows = []
    missing_horse_id = 0
    missing_race_date = 0
    for row in conn.execute("""
        SELECT horse_key, race_id, horse_name, start_number, driver, trainer,
               post_position, finish_position, result_status, payload_json
        FROM horses
    """):
        payload = load_json(row["payload_json"])
        horse = payload.get("horse") if isinstance(payload.get("horse"), dict) else {}
        horse_id = horse.get("id")
        race = races.get(row["race_id"], {})
        race_date = race.get("date")
        if horse_id is None:
            missing_horse_id += 1
        if race_date is None:
            missing_race_date += 1
        result = payload.get("result") if isinstance(payload.get("result"), dict) else {}
        rows.append({
            "horse_id": str(horse_id) if horse_id is not None else None,
            "race_id": row["race_id"],
            "race_date": race_date,
            "horse_name": row["horse_name"],
            "start_number": row["start_number"],
            "driver": row["driver"],
            "trainer": row["trainer"],
            "post_position": row["post_position"],
            "distance": race.get("distance") or payload.get("distance"),
            "start_method": race.get("start_method") or payload.get("startMethod"),
            "track": race.get("track"),
            "finish_position": int_or_none(row["finish_position"]),
            "result_status": row["result_status"],
            "galloped": result.get("galloped") is True,
            "disqualified": result.get("disqualified") is True,
        })
    conn.close()

    by_horse = defaultdict(list)
    for item in rows:
        if item["horse_id"] and item["race_date"]:
            by_horse[item["horse_id"]].append(item)
    for history in by_horse.values():
        history.sort(key=lambda x: (x["race_date"], x["race_id"]))

    fields = [
        "race_date", "race_id", "horse_id", "horse_name", "start_number", "horse_max_history_date",
        "driver", "trainer", "post_position", "distance", "start_method", "track",
        "prior_starts", "prior_wins", "prior_top3", "prior_win_rate",
        "prior_top3_rate", "days_since_last_start", "last5_prior_places",
        "last5_prior_wins", "last10_prior_wins", "last10_prior_top3",
        "last3_avg_finish", "last5_avg_finish", "last3_top3_rate",
        "last5_top3_rate", "recent_form_trend", "last5_gallops",
        "last10_gallops", "last5_gallop_rate", "last10_gallop_rate",
        "prior_90d_starts", "prior_90d_wins", "prior_90d_top3",
        "prior_90d_win_rate", "prior_90d_top3_rate",
        "prior_365d_starts", "prior_365d_wins", "prior_365d_top3",
        "prior_365d_win_rate", "prior_365d_top3_rate",
        "current_finish_position", "current_result_status",
    ]
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    feature_count = 0
    with OUT_PATH.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for current in sorted(rows, key=lambda x: (
            x["race_date"] or date.max, x["race_id"], x["start_number"] or ""
        )):
            if not current["race_date"] or not current["horse_id"]:
                continue
            # Strictly earlier dates only: no same-day information can leak.
            history = [
                old for old in by_horse[current["horse_id"]]
                if old["race_date"] < current["race_date"]
                and old["result_status"] not in (None, "okänd", "struken")
            ]
            places = [old["finish_position"] for old in history if old["finish_position"] and old["finish_position"] > 0]
            max_history_date = max((old["race_date"] for old in history), default=None)
            last3 = history[-3:]
            last5 = history[-5:]
            last10 = history[-10:]
            last3_places = [old["finish_position"] for old in last3
                            if old["finish_position"] and old["finish_position"] > 0]
            last5_valid_places = [old["finish_position"] for old in last5
                                  if old["finish_position"] and old["finish_position"] > 0]
            previous3 = history[-6:-3]
            previous3_places = [old["finish_position"] for old in previous3
                                if old["finish_position"] and old["finish_position"] > 0]
            last5_gallops = sum(bool(old["galloped"]) for old in last5)
            last10_gallops = sum(bool(old["galloped"]) for old in last10)
            last5_places = [
                str(old["finish_position"]) if old["finish_position"] is not None else old["result_status"]
                for old in last5
            ]
            wins = sum(1 for old in history if old["finish_position"] == 1)
            top3 = sum(1 for old in history if old["finish_position"] in (1, 2, 3))
            days_since = (current["race_date"] - history[-1]["race_date"]).days if history else ""
            windows = {}
            for days in (90, 365):
                window = [old for old in history
                          if 0 < (current["race_date"] - old["race_date"]).days <= days]
                window_wins = sum(old["finish_position"] == 1 for old in window)
                window_top3 = sum(old["finish_position"] in (1, 2, 3) for old in window)
                windows.update({
                    f"prior_{days}d_starts": len(window),
                    f"prior_{days}d_wins": window_wins,
                    f"prior_{days}d_top3": window_top3,
                    f"prior_{days}d_win_rate": round(window_wins / len(window), 4) if window else "",
                    f"prior_{days}d_top3_rate": round(window_top3 / len(window), 4) if window else "",
                })
            output = {
                "race_date": current["race_date"].isoformat(),
                "race_id": current["race_id"],
                "horse_id": current["horse_id"],
                "horse_name": current["horse_name"],
                "start_number": current["start_number"],
                "horse_max_history_date": max_history_date.isoformat() if max_history_date else "",
                "driver": current["driver"],
                "trainer": current["trainer"],
                "post_position": current["post_position"],
                "distance": current["distance"],
                "start_method": current["start_method"],
                "track": current["track"],
                "prior_starts": len(history),
                "prior_wins": wins,
                "prior_top3": top3,
                "prior_win_rate": round(wins / len(history), 4) if history else "",
                "prior_top3_rate": round(top3 / len(history), 4) if history else "",
                "days_since_last_start": days_since,
                "last5_prior_places": "|".join(last5_places),
                "last5_prior_wins": sum(1 for old in last5 if old["finish_position"] == 1),
                "last10_prior_wins": sum(1 for old in last10 if old["finish_position"] == 1),
                "last10_prior_top3": sum(1 for old in last10 if old["finish_position"] in (1, 2, 3)),
                "last3_avg_finish": round(sum(last3_places) / len(last3_places), 3) if last3_places else "",
                "last5_avg_finish": round(sum(last5_valid_places) / len(last5_valid_places), 3) if last5_valid_places else "",
                "last3_top3_rate": round(sum(place in (1, 2, 3) for place in last3_places) / len(last3_places), 4) if last3_places else "",
                "last5_top3_rate": round(sum(place in (1, 2, 3) for place in last5_valid_places) / len(last5_valid_places), 4) if last5_valid_places else "",
                # Positive means the latest three starts have a better (lower) average placing.
                "recent_form_trend": round(
                    sum(previous3_places) / len(previous3_places)
                    - sum(last3_places) / len(last3_places), 3
                ) if previous3_places and last3_places else "",
                "last5_gallops": last5_gallops,
                "last10_gallops": last10_gallops,
                "last5_gallop_rate": round(last5_gallops / len(last5), 4) if last5 else "",
                "last10_gallop_rate": round(last10_gallops / len(last10), 4) if last10 else "",
                "current_finish_position": current["finish_position"] if current["finish_position"] is not None else "",
                "current_result_status": current["result_status"] or "",
            }
            output.update(windows)
            writer.writerow(output)
            feature_count += 1

    print("=== TRAV-AI: HISTORISKA HÄSTFEATURES ===")
    print(f"Rader i databasen: {len(rows)}")
    print(f"Rader med saknat häst-ID: {missing_horse_id}")
    print(f"Rader med saknat tävlingsdatum: {missing_race_date}")
    print(f"Rader i featurefilen: {feature_count}")
    print(f"Hästar med identifierbar historik: {len(by_horse)}")
    print(f"Skapad fil: {OUT_PATH}")
    print("\nMetod:")
    print("- Endast starter från strikt tidigare tävlingsdatum används.")
    print("- Rullande 90/365 dagar samt senaste 5/10 starter beräknas separat.")
    print("- Livstidshistorik behålls som långsiktig bakgrund.")
    print("- Samma dags lopp exkluderas för att undvika oklar startordning.")
    print("- Okänd resultatstatus utesluts ur historiken.")
    print("- Nuvarande lopps resultat sparas endast som målvärde, aldrig som feature.")
    print("- Ingen modell tränas och databasen ändras inte.")


if __name__ == "__main__":
    main()
