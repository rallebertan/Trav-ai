"""Build leakage-safe historical trainer features.

Uses only starts from strictly earlier calendar dates. Writes a separate CSV;
does not modify the SQLite database or train a model.
Run: python build_trainer_features.py
"""
from __future__ import annotations

import csv
import json
import sqlite3
from collections import defaultdict
from datetime import date
from pathlib import Path

DB_PATH = Path("data/trav_ai.sqlite3")
OUT_PATH = Path("data/trainer_historical_features.csv")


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
    valid = [x for x in history if x["status"] not in ("", "okänd", "struken")]
    last5, last10 = valid[-5:], valid[-10:]
    wins = sum(x["place"] == 1 for x in valid)
    top3 = sum(x["place"] in (1, 2, 3) for x in valid)
    result = {
        f"{prefix}_starts": len(valid),
        f"{prefix}_wins": wins,
        f"{prefix}_top3": top3,
        f"{prefix}_win_rate": round(wins / len(valid), 4) if valid else "",
        f"{prefix}_top3_rate": round(top3 / len(valid), 4) if valid else "",
        f"{prefix}_last5_wins": sum(x["place"] == 1 for x in last5),
        f"{prefix}_last5_top3": sum(x["place"] in (1, 2, 3) for x in last5),
        f"{prefix}_last10_wins": sum(x["place"] == 1 for x in last10),
        f"{prefix}_last10_top3": sum(x["place"] in (1, 2, 3) for x in last10),
        f"{prefix}_days_since_last_start": (current_date - valid[-1]["date"]).days if valid else "",
    }
    for days in (90, 365):
        window = [x for x in valid if 0 < (current_date - x["date"]).days <= days]
        window_wins = sum(x["place"] == 1 for x in window)
        window_top3 = sum(x["place"] in (1, 2, 3) for x in window)
        result.update({
            f"{prefix}_{days}d_starts": len(window),
            f"{prefix}_{days}d_wins": window_wins,
            f"{prefix}_{days}d_top3": window_top3,
            f"{prefix}_{days}d_win_rate": round(window_wins / len(window), 4) if window else "",
            f"{prefix}_{days}d_top3_rate": round(window_top3 / len(window), 4) if window else "",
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
        }

    starts = []
    missing_trainer_id = missing_date = missing_horse_id = missing_driver_id = 0
    total_starts = conn.execute("SELECT COUNT(*) FROM horses").fetchone()[0]
    for row in conn.execute("""
        SELECT race_id, horse_name, start_number, finish_position,
               result_status, payload_json
        FROM horses
    """):
        payload = load_json(row["payload_json"])
        horse = payload.get("horse") if isinstance(payload.get("horse"), dict) else {}
        trainer = horse.get("trainer") if isinstance(horse.get("trainer"), dict) else {}
        driver = payload.get("driver") if isinstance(payload.get("driver"), dict) else {}
        race = races.get(row["race_id"], {})
        race_date = race.get("date")
        trainer_id = trainer.get("id")
        horse_id = horse.get("id")
        driver_id = driver.get("id")

        if trainer_id is None:
            missing_trainer_id += 1
        if race_date is None:
            missing_date += 1
        if horse_id is None:
            missing_horse_id += 1
        if driver_id is None:
            missing_driver_id += 1
        if trainer_id is None or race_date is None:
            continue

        trainer_name = " ".join(str(v).strip() for v in
                                (trainer.get("firstName"), trainer.get("lastName")) if v)
        driver_name = " ".join(str(v).strip() for v in
                               (driver.get("firstName"), driver.get("lastName")) if v)
        starts.append({
            "trainer_id": str(trainer_id),
            "trainer_name": trainer_name or trainer.get("name") or trainer.get("shortName") or "",
            "horse_id": str(horse_id) if horse_id is not None else "",
            "driver_id": str(driver_id) if driver_id is not None else "",
            "driver_name": driver_name or driver.get("shortName") or "",
            "race_id": row["race_id"],
            "date": race_date,
            "horse_name": row["horse_name"] or "",
            "start_number": row["start_number"] or "",
            "track": race.get("track", ""),
            "place": int_or_none(row["finish_position"]),
            "status": row["result_status"] or "okänd",
        })
    conn.close()

    by_trainer = defaultdict(list)
    by_track = defaultdict(list)
    by_trainer_horse = defaultdict(list)
    by_trainer_driver = defaultdict(list)
    for item in starts:
        by_trainer[item["trainer_id"]].append(item)
        by_track[(item["trainer_id"], item["track"])].append(item)
        if item["horse_id"]:
            by_trainer_horse[(item["trainer_id"], item["horse_id"])].append(item)
        if item["driver_id"]:
            by_trainer_driver[(item["trainer_id"], item["driver_id"])].append(item)

    groups = (by_trainer, by_track, by_trainer_horse, by_trainer_driver)
    for group in groups:
        for history in group.values():
            history.sort(key=lambda x: (x["date"], x["race_id"], x["start_number"]))

    base_fields = [
        "race_date", "race_id", "trainer_id", "trainer_name", "driver_id", "trainer_max_history_date",
        "driver_name", "horse_id", "horse_name", "start_number", "track",
        "current_finish_position", "current_result_status",
    ]
    stat_fields = []
    for prefix in ("trainer_prior", "track_prior", "horse_pair_prior", "driver_pair_prior"):
        stat_fields.extend(summarize([], prefix, date.today()).keys())
    fields = base_fields + stat_fields

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    feature_count = 0
    with OUT_PATH.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for current in sorted(starts, key=lambda x: (x["date"], x["race_id"], x["start_number"])):
            cutoff = current["date"]
            trainer_history = [x for x in by_trainer[current["trainer_id"]]
                               if x["date"] < cutoff and x["status"] not in ("", "okänd")]
            valid_trainer_history = [x for x in trainer_history if x["status"] not in ("", "okänd", "struken")]
            max_history_date = max((x["date"] for x in valid_trainer_history), default=None)
            track_history = [x for x in by_track[(current["trainer_id"], current["track"])]
                             if x["date"] < cutoff and x["status"] not in ("", "okänd")]
            horse_history = [x for x in by_trainer_horse.get(
                (current["trainer_id"], current["horse_id"]), [])
                if current["horse_id"] and x["date"] < cutoff and x["status"] not in ("", "okänd")]
            driver_history = [x for x in by_trainer_driver.get(
                (current["trainer_id"], current["driver_id"]), [])
                if current["driver_id"] and x["date"] < cutoff and x["status"] not in ("", "okänd")]

            output = {
                "race_date": cutoff.isoformat(),
                "race_id": current["race_id"],
                "trainer_id": current["trainer_id"],
                "trainer_name": current["trainer_name"],
                "driver_id": current["driver_id"],
                "driver_name": current["driver_name"],
                "horse_id": current["horse_id"],
                "horse_name": current["horse_name"],
                "start_number": current["start_number"],
                "trainer_max_history_date": max_history_date.isoformat() if max_history_date else "",
                "track": current["track"],
                "current_finish_position": current["place"] if current["place"] is not None else "",
                "current_result_status": current["status"],
            }
            output.update(summarize(trainer_history, "trainer_prior", cutoff))
            output.update(summarize(track_history, "track_prior", cutoff))
            output.update(summarize(horse_history, "horse_pair_prior", cutoff))
            output.update(summarize(driver_history, "driver_pair_prior", cutoff))
            writer.writerow(output)
            feature_count += 1

    print("=== TRAV-AI: HISTORISKA TRÄNARFEATURES ===")
    print(f"Starter i databasen: {total_starts}")
    print(f"Starter med saknat tränar-ID: {missing_trainer_id}")
    print(f"Starter med saknat kusk-ID: {missing_driver_id}")
    print(f"Starter med saknat häst-ID (påverkar endast hästpar): {missing_horse_id}")
    print(f"Starter med saknat tävlingsdatum: {missing_date}")
    print(f"Rader i tränarfilen: {feature_count}")
    print(f"Unika tränare med identifierbar historik: {len(by_trainer)}")
    print(f"Unika tränare/häst-par: {len(by_trainer_horse)}")
    print(f"Unika tränare/kusk-par: {len(by_trainer_driver)}")
    print(f"Skapad fil: {OUT_PATH}")
    print("\nMetod:")
    print("- Tränare identifieras med ATG:s tränar-ID, inte enbart namn.")
    print("- Endast starter från strikt tidigare tävlingsdatum används.")
    print("- Strukna och okända resultat räknas inte som genomförda starter.")
    print("- Statistik beräknas totalt, per bana, tränare/häst och tränare/kusk.")
    print("- Rullande 90/365 dagar samt senaste 5/10 starter beräknas separat.")
    print("- Aktuellt lopps resultat sparas endast som målvärde, aldrig som feature.")
    print("- Ingen modell tränas och databasen ändras inte.")


if __name__ == "__main__":
    main()
