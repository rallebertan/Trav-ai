"""Read-only coverage audit for imported ATG race history.

Reports field availability in stored race/start payloads. Does not modify data
or train a model. Run: python coverage_audit.py
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from trav_ai.storage import connect, extract_horses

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
    """Yield observed leaf paths without exposing values."""
    found = set()
    if isinstance(value, dict):
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(child, dict):
                found.update(flatten(child, path))
            elif isinstance(child, list):
                if child:
                    found.add(path + "[]")
                    for item in child[:1]:
                        if isinstance(item, dict):
                            found.update(flatten(item, path + "[]"))
                else:
                    found.add(path + "[]")
            else:
                found.add(path)
    return found


def pct(count, total):
    return f"{(100 * count / total):5.1f}%" if total else "n/a"


def main():
    conn = connect(DB_PATH)
    race_rows = conn.execute(
        "SELECT race_id, game_id, payload_json FROM races ORDER BY race_id"
    ).fetchall()
    start_rows = conn.execute(
        "SELECT race_id, payload_json FROM horses ORDER BY race_id, start_number"
    ).fetchall()

    races = [(r["race_id"], r["game_id"], load_json(r["payload_json"])) for r in race_rows]
    starts = [(r["race_id"], load_json(r["payload_json"])) for r in start_rows]
    total_races, total_starts = len(races), len(starts)

    print("=== TRAV-AI: DATA-TÄCKNING ===")
    print(f"Omgångar: {conn.execute('SELECT COUNT(*) FROM meetings').fetchone()[0]}")
    print(f"Lopp: {total_races}")
    print(f"Häststarter: {total_starts}")

    # Feature candidates reflect common ATG payload locations; raw keys are
    # also listed below so newly encountered fields are not silently ignored.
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

    print("\n--- Täckning per häststart ---")
    for group, fields in feature_groups.items():
        print(f"\n{group}")
        for label, paths in fields.items():
            count = sum(any(present(get_path(obj, p)) for p in paths) for _, obj in starts)
            print(f"  {label:30} {count:5}/{total_starts:<5} {pct(count, total_starts)}")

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
    print("\n--- Täckning per lopp ---")
    for label, paths in race_fields.items():
        count = sum(any(present(get_path(obj, p)) for p in paths) for _, _, obj in races)
        print(f"  {label:30} {count:5}/{total_races:<5} {pct(count, total_races)}")

    start_keys = Counter()
    race_keys = Counter()
    for _, obj in starts:
        start_keys.update(flatten(obj))
    for _, _, obj in races:
        race_keys.update(flatten(obj))

    print("\n--- Vanligaste rådatafält i starter (fältvägar) ---")
    for path, count in start_keys.most_common(35):
        print(f"  {path:55} {count:5}/{total_starts} {pct(count, total_starts)}")

    print("\n--- Vanligaste rådatafält i lopp (fältvägar) ---")
    for path, count in race_keys.most_common(35):
        print(f"  {path:55} {count:5}/{total_races} {pct(count, total_races)}")

    # Count distinct imported dates and date span from meetings.
    meeting_rows = conn.execute(
        "SELECT race_date, game_type FROM meetings ORDER BY race_date"
    ).fetchall()
    dates = sorted({r["race_date"] for r in meeting_rows if r["race_date"]})
    print("\n--- Historisk spridning ---")
    print(f"Unika tävlingsdatum: {len(dates)}")
    if dates:
        print(f"Första datum: {dates[0]}")
        print(f"Sista datum:  {dates[-1]}")
    print("Omgångstyper: " + (", ".join(f"{k}: {v}" for k, v in Counter(
        r["game_type"] or "okänd" for r in meeting_rows
    ).items()) or "inga"))

    print("\nOBS: Täckning visar att fält finns, inte att värdena är korrekta")
    print("eller tillgängliga före loppstart. Historisk läckagekontroll återstår.")
    conn.close()


if __name__ == "__main__":
    main()
