import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
DB_PATH=Path("data/trav_ai.sqlite3")
SCHEMA="""
CREATE TABLE IF NOT EXISTS snapshots (id INTEGER PRIMARY KEY AUTOINCREMENT, fetched_at TEXT NOT NULL, endpoint TEXT NOT NULL, object_id TEXT, payload_json TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_snapshots_endpoint ON snapshots(endpoint);
CREATE TABLE IF NOT EXISTS meetings (game_id TEXT PRIMARY KEY, game_type TEXT, race_date TEXT, payload_json TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS races (race_id TEXT PRIMARY KEY, game_id TEXT, race_number INTEGER, payload_json TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS horses (horse_key TEXT PRIMARY KEY, race_id TEXT NOT NULL, horse_name TEXT, start_number TEXT, driver TEXT, trainer TEXT, post_position TEXT, finish_position TEXT, odds TEXT, shoe_info TEXT, sulky_info TEXT, payload_json TEXT NOT NULL, updated_at TEXT NOT NULL);
"""
def connect(path=DB_PATH):
    path.parent.mkdir(parents=True,exist_ok=True)
    conn=sqlite3.connect(path); conn.row_factory=sqlite3.Row; conn.executescript(SCHEMA); return conn
def save_snapshot(conn,endpoint,object_id,payload):
    now=datetime.now(timezone.utc).isoformat()
    conn.execute("INSERT INTO snapshots(fetched_at,endpoint,object_id,payload_json) VALUES(?,?,?,?)",(now,endpoint,object_id,json.dumps(payload,ensure_ascii=False)))
def save_meeting(conn,game_id,game_type,race_date,payload):
    now=datetime.now(timezone.utc).isoformat()
    conn.execute("""INSERT INTO meetings VALUES(?,?,?,?,?) ON CONFLICT(game_id) DO UPDATE SET game_type=excluded.game_type,race_date=excluded.race_date,payload_json=excluded.payload_json,updated_at=excluded.updated_at""",(game_id,game_type,race_date,json.dumps(payload,ensure_ascii=False),now))
def first(obj,keys):
    for key in keys:
        value=obj.get(key)
        if isinstance(value,(str,int,float)) and str(value).strip(): return value
    return None
def extract_horses(obj):
    found,seen=[],set()
    def walk(x):
        if isinstance(x,dict):
            for key,value in x.items():
                if key.lower() in {"horses","starts","starters","participants","competitors"} and isinstance(value,list):
                    for item in value:
                        if isinstance(item,dict):
                            marker=json.dumps(item,sort_keys=True,ensure_ascii=False)
                            if marker not in seen: seen.add(marker); found.append(item)
                walk(value)
        elif isinstance(x,list):
            for item in x: walk(item)
    walk(obj); return found
def save_race(conn,race_id,game_id,payload,race_number=None):
    now=datetime.now(timezone.utc).isoformat()
    conn.execute("""INSERT INTO races VALUES(?,?,?,?,?) ON CONFLICT(race_id) DO UPDATE SET game_id=excluded.game_id,race_number=excluded.race_number,payload_json=excluded.payload_json,updated_at=excluded.updated_at""",(race_id,game_id,race_number,json.dumps(payload,ensure_ascii=False),now))
    for horse in extract_horses(payload):
        name=first(horse,["name","horseName","fullName"]); number=first(horse,["number","startNumber","programNumber"])
        key=f"{race_id}:{number or name or len(horse)}"
        vals=[first(horse,["driverName","driver","driverFullName"]),first(horse,["trainerName","trainer","trainerFullName"]),first(horse,["postPosition","trackNumber","gate"]),first(horse,["finishPosition","place","result"]),first(horse,["odds","winOdds","finalOdds"]),first(horse,["shoes","shoeInfo","shoeing"]),first(horse,["sulky","sulkyInfo","cart"])]
        vals=[str(v) if v is not None else None for v in vals]
        conn.execute("""INSERT INTO horses VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(horse_key) DO UPDATE SET horse_name=excluded.horse_name,start_number=excluded.start_number,driver=excluded.driver,trainer=excluded.trainer,post_position=excluded.post_position,finish_position=excluded.finish_position,odds=excluded.odds,shoe_info=excluded.shoe_info,sulky_info=excluded.sulky_info,payload_json=excluded.payload_json,updated_at=excluded.updated_at""",(key,race_id,name,str(number) if number is not None else None,*vals,json.dumps(horse,ensure_ascii=False),now))
