"""Read-only coverage audit for imported ATG race history.

Streams database rows so large histories do not require loading every JSON
payload into memory at once. Does not modify data or train a model.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from trav_ai.storage import connect

DB_PATH = Path("data/trav_ai.sqlite3")


def load_json(value):
    try:
        obj = json.loads(value)
        return obj if isinstance(obj, dict) else {}
    except (TypeError, json.JSONDecodeError):
        return {}


def get_path(obj, path):
    value = obj
    for part in path.split("."):
        if isinstance(value, dict):
            value = value.get(part)
        else:
            return None
    return value


def present(value):
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, dict)):
        return bool(value)
    return True


def flatten(value, prefix=""):
    """Return observed leaf paths for one payload only."""
    found = set()
    if isinstance(value, dict):
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(child, dict):
                found.update(flatten(child, path))
            elif isinstance(child, list):
                found.add(path + "[]")
                for item in child[:1]:
                    if isinstance(item, dict):
                        found.update(flatten(item, path + "[]"))
            else:
                found.add(path)
    return found


def pct(count, total):
    return f"{(100 * count / total):5.1f}%" if total else "n/a"


def main():
    conn = connect(DB_PATH)
    total_races = conn.execute("SELECT COUNT(*) FROM races").fetchone()[0]
    total_starts = conn.execute("SELECT COUNT(*) FROM horses").fetchone()[0]
    meeting_count = conn.execute("SELECT COUNT(*) FROM meetings").fetchone()[0]

    feature_groups = {
        "Startidentitet": {
            "Hästens namn": ["horse.name", "name", "horseName"],
            "Startnummer": ["number", "startNumber", "programNumber"],
            "Häst-ID": ["horse.id"],
        },
        "Människor": {
            "Kusk": ["driver", "driverName", "driverFullName"],
            "Kusk-ID": ["driver.id"],
            "Tränare": ["horse.trainer", "trainer", "trainerName", "trainerFullName"],
            "Tränar-ID": ["horse.trainer.id"],
        },
        "Förutsättningar": {
            "Startspår/postposition": ["postPosition", "trackNumber", "gate"],
            "Distans": ["distance"],
            "Startmetod": ["startMethod"],
            "Skor": ["horse.shoes", "shoes", "shoeInfo", "shoeing"],
            "Vagn": ["horse.sulky", "sulky", "sulkyInfo", "cart"],
            "Kön": ["horse.gender", "gender"],
            "Ålder": ["horse.age", "age"],
        },
        "Marknad": {
            "Slutodds": ["result.finalOdds", "odds", "winOdds"],
            "Vinnarspel-fördelning": ["pools.V75.betDistribution", "pools.V85.betDistribution"],
        },
        "Resultat": {
            "Officiell placering": ["result.place"],
            "Rå finishOrder": ["result.finishOrder"],
            "Galoppflagga": ["result.galloped"],
            "Diskvalificerad-flagga": ["result.disqualified"],
            "Struken-flagga": ["scratched", "out"],
        },
    }
    feature_counts = {
        (group, label): 0
        for group, fields in feature_groups.items() for label in fields
    }

    race_fields = {
        "Lopp-ID": ["id"],
        "Loppnummer": ["number", "raceNumber"],
        "Distans": ["distance"],
        "Bana/arena": ["track.name", "track", "venue.name", "venue"],
        "Startmetod": ["startMethod"],
        "Loppstatus/resultat": ["result"],
        "Väder": ["weather"],
        "Banförhållande": ["trackCondition", "track.condition"],
    }
    race_field_counts = Counter()
    start_keys = Counter()
    race_keys = Counter()

    print("=== TRAV-AI: DATA-TÄCKNING ===")
    print(f"Omgångar: {meeting_count}")
    print(f"Lopp: {total_races}")
    print(f"Häststarter: {total_starts}")

    # Process one start payload at a time; never retain all 83k JSON objects.
    for row in conn.execute("SELECT payload_json FROM horses"):
        obj = load_json(row["payload_json"])
        for group, fields in feature_groups.items():
            for label, paths in fields.items():
                if any(present(get_path(obj, path)) for path in paths):
                    feature_counts[(group, label)] += 1
        start_keys.update(flatten(obj))

    print("\n--- Täckning per häststart ---")
    for group, fields in feature_groups.items():
        print(f"\n{group}")
        for label in fields:
            count = feature_counts[(group, label)]
            print(f"  {label:30} {count:5}/{total_starts:<5} {pct(count, total_starts)}")

    # Process one race payload at a time. Meetings only contains V-game
    # meetings, so use race payload dates for the actual imported date range.
    race_dates = set()
    for row in conn.execute("SELECT payload_json FROM races"):
        obj = load_json(row["payload_json"])
        for label, paths in race_fields.items():
            if any(present(get_path(obj, path)) for path in paths):
                race_field_counts[label] += 1
        race_keys.update(flatten(obj))
        race_date = obj.get("date")
        if isinstance(race_date, str) and race_date.strip():
            race_dates.add(race_date[:10])

    print("\n--- Täckning per lopp ---")
    for label in race_fields:
        count = race_field_counts[label]
        print(f"  {label:30} {count:5}/{total_races:<5} {pct(count, total_races)}")

    print("\n--- Vanligaste rådatafält i starter (fältvägar) ---")
    for path, count in start_keys.most_common(35):
        print(f"  {path:55} {count:5}/{total_starts} {pct(count, total_starts)}")

    print("\n--- Vanligaste rådatafält i lopp (fältvägar) ---")
    for path, count in race_keys.most_common(35):
        print(f"  {path:55} {count:5}/{total_races} {pct(count, total_races)}")

    meeting_rows = conn.execute(
        "SELECT race_date, game_type FROM meetings ORDER BY race_date"
    ).fetchall()
    dates = sorted(race_dates)
    meeting_dates = sorted({r["race_date"] for r in meeting_rows if r["race_date"]})
    print("\n--- Historisk spridning ---")
    print(f"Unika tävlingsdatum i loppen: {len(dates)}")
    if dates:
        print(f"Första tävlingsdatum: {dates[0]}")
        print(f"Sista tävlingsdatum:  {dates[-1]}")
    print(f"Datum i V-omgångstabellen: {len(meeting_dates)}")
    game_types = Counter(r["game_type"] or "okänd" for r in meeting_rows)
    print("Omgångstyper: " + (", ".join(f"{k}: {v}" for k, v in game_types.items()) or "inga"))

    print("\nOBS: Täckning visar att fält finns, inte att värdena är korrekta")
    print("eller tillgängliga före loppstart. Historisk läckagekontroll återstår.")
    conn.close()


if __name__ == "__main__":
    main()
