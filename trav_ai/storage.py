import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path("data/trav_ai.sqlite3")
SCHEMA = """
CREATE TABLE IF NOT EXISTS snapshots (id INTEGER PRIMARY KEY AUTOINCREMENT, fetched_at TEXT NOT NULL, endpoint TEXT NOT NULL, object_id TEXT, payload_json TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_snapshots_endpoint ON snapshots(endpoint);
CREATE TABLE IF NOT EXISTS meetings (game_id TEXT PRIMARY KEY, game_type TEXT, race_date TEXT, payload_json TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS races (race_id TEXT PRIMARY KEY, game_id TEXT, race_number INTEGER, payload_json TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS horses (
    horse_key TEXT PRIMARY KEY, race_id TEXT NOT NULL, horse_name TEXT,
    start_number TEXT, driver TEXT, trainer TEXT, post_position TEXT,
    finish_position TEXT, odds TEXT, shoe_info TEXT, sulky_info TEXT,
    payload_json TEXT NOT NULL, updated_at TEXT NOT NULL, scratched TEXT,
    finish_order TEXT, galloped TEXT, disqualified TEXT, result_status TEXT
);
"""

def connect(path=DB_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)

    columns = {row[1] for row in conn.execute("PRAGMA table_info(horses)")}
    new_columns = {
        "scratched": "TEXT",
        "finish_order": "TEXT",
        "galloped": "TEXT",
        "disqualified": "TEXT",
        "result_status": "TEXT",
    }
    for column, data_type in new_columns.items():
        if column not in columns:
            conn.execute(f"ALTER TABLE horses ADD COLUMN {column} {data_type}")

    conn.commit()
    return conn

def save_snapshot(conn, endpoint, object_id, payload):
    now = datetime.now(timezone.utc).isoformat()
    conn.execute(
        "INSERT INTO snapshots(fetched_at,endpoint,object_id,payload_json) VALUES(?,?,?,?)",
        (now, endpoint, object_id, json.dumps(payload, ensure_ascii=False)),
    )

def save_meeting(conn, game_id, game_type, race_date, payload):
    now = datetime.now(timezone.utc).isoformat()
    conn.execute(
        """INSERT INTO meetings VALUES(?,?,?,?,?)
        ON CONFLICT(game_id) DO UPDATE SET game_type=excluded.game_type,
        race_date=excluded.race_date,payload_json=excluded.payload_json,
        updated_at=excluded.updated_at""",
        (game_id, game_type, race_date, json.dumps(payload, ensure_ascii=False), now),
    )

def first(obj, keys):
    if not isinstance(obj, dict):
        return None
    for key in keys:
        value = obj.get(key)
        if isinstance(value, (str, int, float)) and str(value).strip():
            return value
    return None

def nested(obj, *path):
    value = obj
    for key in path:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value

def person_name(value):
    if isinstance(value, dict):
        parts = [value.get("firstName"), value.get("lastName")]
        name = " ".join(str(part).strip() for part in parts if part)
        return name or value.get("name") or value.get("shortName")
    if isinstance(value, (str, int, float)) and str(value).strip():
        return value
    return None

def as_text(value):
    if value is None:
        return None
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)

def extract_horses(obj):
    found, seen = [], set()
    def walk(x):
        if isinstance(x, dict):
            for key, value in x.items():
                if key.lower() in {"horses", "starts", "starters", "participants", "competitors"} and isinstance(value, list):
                    for item in value:
                        if isinstance(item, dict):
                            marker = json.dumps(item, sort_keys=True, ensure_ascii=False)
                            if marker not in seen:
                                seen.add(marker)
                                found.append(item)
                walk(value)
        elif isinstance(x, list):
            for item in x:
                walk(item)
    walk(obj)
    return found

def classify_result_status(scratched, disqualified, galloped, finish, finish_order):
    """Classify a start without discarding ATG's original result fields."""
    if scratched:
        return "struken"
    if disqualified:
        return "diskvalificerad"
    if galloped:
        return "galopp"

    try:
        finish_number = float(finish) if finish is not None else None
    except (TypeError, ValueError):
        finish_number = None

    try:
        finish_order_number = int(finish_order) if finish_order is not None else None
    except (TypeError, ValueError):
        finish_order_number = None

    if finish_number is not None and finish_number > 0:
        return "placerad"
    # place=0 means no official placing. finishOrder records the order,
    # including low finishing positions outside the prize places.
    if finish_number == 0 and finish_order_number is not None and finish_order_number > 0:
        return "opplacerad"
    return "okänd"


def save_race(conn, race_id, game_id, payload, race_number=None):
    now = datetime.now(timezone.utc).isoformat()
    conn.execute(
        """INSERT INTO races VALUES(?,?,?,?,?)
        ON CONFLICT(race_id) DO UPDATE SET
        game_id=excluded.game_id,
        race_number=excluded.race_number,
        payload_json=excluded.payload_json,
        updated_at=excluded.updated_at""",
        (race_id, game_id, race_number, json.dumps(payload, ensure_ascii=False), now),
    )

    for horse in extract_horses(payload):
        horse_obj = horse.get("horse") if isinstance(horse.get("horse"), dict) else {}
        result = horse.get("result") if isinstance(horse.get("result"), dict) else {}

        number = first(horse, ["number", "startNumber", "programNumber"]) or first(result, ["startNumber"])
        name = first(horse, ["name", "horseName", "fullName"])
        if name is None:
            name = first(horse_obj, ["name"])

        driver = person_name(horse.get("driver")) or person_name(
            first(horse, ["driverName", "driverFullName"])
        )
        trainer_obj = horse_obj.get("trainer") if isinstance(horse_obj.get("trainer"), dict) else horse.get("trainer")
        trainer = person_name(trainer_obj) or person_name(
            first(horse, ["trainerName", "trainerFullName"])
        )

        # ATG's place is the actual placing when supplied; preserve place=0.
        finish = first(result, ["place"])
        if finish is None:
            finish = first(horse, ["finishPosition", "place"])

        # Keep the raw ATG finish code separately from the actual placing.
        finish_order = first(result, ["finishOrder"])

        # Preserve finalOdds=0.0 (commonly used for scratched starts).
        odds = first(result, ["finalOdds"])
        if odds is None:
            odds = first(horse, ["odds", "winOdds"])

        post = first(horse, ["postPosition", "trackNumber", "gate"]) or first(result, ["startNumber"])
        shoes = horse.get("shoes") if "shoes" in horse else first(horse, ["shoeInfo", "shoeing"])
        sulky = horse.get("sulky") if "sulky" in horse else first(horse, ["sulkyInfo", "cart"])

        race_result = payload.get("result") if isinstance(payload.get("result"), dict) else {}
        scratchings = race_result.get("scratchings", [])
        scratched_numbers = {str(value) for value in scratchings} if isinstance(scratchings, list) else set()
        # ATG marks some withdrawn starts with out=true; other meetings expose
        # the same information through race.result.scratchings.
        scratched = (
            horse.get("scratched") is True
            or result.get("scratched") is True
            or horse.get("out") is True
            or (number is not None and str(number) in scratched_numbers)
        )
        galloped = result.get("galloped", False)
        disqualified = result.get("disqualified", False)
        result_status = classify_result_status(
            scratched, disqualified, galloped, finish, finish_order
        )

        key = f"{race_id}:{number or name or len(horse)}"
        values = (
            key, race_id, as_text(name), as_text(number), as_text(driver),
            as_text(trainer), as_text(post), as_text(finish), as_text(odds),
            as_text(shoes), as_text(sulky), json.dumps(horse, ensure_ascii=False),
            now, as_text(scratched), as_text(finish_order), as_text(galloped),
            as_text(disqualified), result_status,
        )
        conn.execute(
            """INSERT INTO horses
            (horse_key,race_id,horse_name,start_number,driver,trainer,post_position,
             finish_position,odds,shoe_info,sulky_info,payload_json,updated_at,
             scratched,finish_order,galloped,disqualified,result_status)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(horse_key) DO UPDATE SET
             horse_name=excluded.horse_name,start_number=excluded.start_number,
             driver=excluded.driver,trainer=excluded.trainer,
             post_position=excluded.post_position,finish_position=excluded.finish_position,
             odds=excluded.odds,shoe_info=excluded.shoe_info,sulky_info=excluded.sulky_info,
             payload_json=excluded.payload_json,updated_at=excluded.updated_at,
             scratched=excluded.scratched,finish_order=excluded.finish_order,
             galloped=excluded.galloped,disqualified=excluded.disqualified,
             result_status=excluded.result_status""",
            values,
        )
