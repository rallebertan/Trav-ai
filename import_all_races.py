"""Import all Swedish trotting race cards/results from ATG, not only V-game meetings.

Uses calendar/day/{date} -> tracks[].races[].id -> races/{race_id}.
Resumable and idempotent by race_id. Skips future dates by default and keeps
a two-day safety lag so results have time to settle. Does not place bets.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import requests

from trav_ai.atg import AtgClient, walk_dicts
from trav_ai.storage import connect, save_race, save_snapshot


def parse_date(value: str) -> date:
    return date.fromisoformat(value)


def calendar_races(payload):
    """Yield race metadata from track cards, carrying track country/sport."""
    seen = set()
    tracks = payload.get("tracks", []) if isinstance(payload, dict) else []
    if isinstance(tracks, list):
        for track in tracks:
            if not isinstance(track, dict):
                continue
            country = str(track.get("countryCode") or "").upper()
            sport = str(track.get("sport") or "").lower()
            track_id = track.get("id")
            track_name = track.get("name") or track.get("shortName") or ""
            races = track.get("races", [])
            if not isinstance(races, list):
                continue
            for race in races:
                if not isinstance(race, dict):
                    continue
                race_id = race.get("id") or race.get("raceId")
                if not race_id:
                    continue
                race_id = str(race_id)
                if race_id in seen:
                    continue
                seen.add(race_id)
                yield {
                    "id": race_id,
                    "number": race.get("number") or race.get("raceNumber"),
                    "country": country,
                    "sport": sport,
                    "track_id": track_id,
                    "track_name": track_name,
                    "status": race.get("status") or "",
                }

    # Defensive fallback for calendar variants that nest track objects.
    # Do not accept unclassified races in this fallback; country/sport must be explicit.
    for obj in walk_dicts(payload):
        if not isinstance(obj, dict):
            continue
        if not (obj.get("countryCode") and obj.get("sport") and isinstance(obj.get("races"), list)):
            continue
        country = str(obj.get("countryCode")).upper()
        sport = str(obj.get("sport")).lower()
        for race in obj["races"]:
            if not isinstance(race, dict):
                continue
            race_id = race.get("id") or race.get("raceId")
            if not race_id or str(race_id) in seen:
                continue
            seen.add(str(race_id))
            yield {
                "id": str(race_id),
                "number": race.get("number") or race.get("raceNumber"),
                "country": country,
                "sport": sport,
                "track_id": obj.get("id"),
                "track_name": obj.get("name") or obj.get("shortName") or "",
                "status": race.get("status") or "",
            }


def get_with_retry(client, path, retries):
    for attempt in range(retries):
        try:
            return client.get_json(path)
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            if status == 404:
                return None
            if status not in (429, 500, 502, 503, 504) or attempt + 1 == retries:
                raise
            time.sleep(min(60, 2 ** (attempt + 1)))
        except (requests.Timeout, requests.ConnectionError):
            if attempt + 1 == retries:
                raise
            time.sleep(min(60, 2 ** (attempt + 1)))


def main():
    parser = argparse.ArgumentParser(
        description="Importera samtliga svenska travlopp, inte bara V75/V85."
    )
    parser.add_argument("--start", default=(date.today() - timedelta(days=365)).isoformat())
    parser.add_argument("--end", default=(date.today() - timedelta(days=2)).isoformat())
    parser.add_argument("--interval", type=float, default=1.5)
    parser.add_argument("--retry", type=int, default=3)
    parser.add_argument("--db", default="data/trav_ai.sqlite3")
    parser.add_argument("--refresh-existing", action="store_true",
                        help="Hämta även lopp som redan finns i databasen.")
    args = parser.parse_args()

    start, end = parse_date(args.start), parse_date(args.end)
    if end < start:
        parser.error("--end måste vara samma datum eller senare än --start")
    if end >= date.today():
        parser.error("--end måste vara före dagens datum; använd minst två dagars marginal.")

    db_path = Path(args.db)
    conn = connect(db_path)
    client = AtgClient(min_interval=args.interval)
    days = races_found = races_imported = races_skipped = not_trot = not_sweden = errors = not_found = 0

    print(f"Trav-AI: komplett svensk travimport {start} till {end}")
    print(f"Databas: {db_path.resolve()}")
    print("Källa: ATG kalender -> enskilda lopp. Endast Sverige + trav.")
    print("Återuppta genom att köra samma kommando igen. Ingen modell tränas.")

    current = start
    try:
        while current <= end:
            day = current.isoformat()
            days += 1
            try:
                calendar = get_with_retry(client, f"calendar/day/{day}", args.retry)
                if calendar is None:
                    not_found += 1
                    current += timedelta(days=1)
                    continue
                save_snapshot(conn, f"calendar/day/{day}", day, calendar)
                day_races = list(calendar_races(calendar))
                for meta in day_races:
                    if meta["country"] != "SE":
                        not_sweden += 1
                        continue
                    if meta["sport"] != "trot":
                        not_trot += 1
                        continue
                    races_found += 1
                    race_id = meta["id"]
                    exists = conn.execute(
                        "SELECT 1 FROM races WHERE race_id=?", (race_id,)
                    ).fetchone()
                    if exists and not args.refresh_existing:
                        races_skipped += 1
                        continue
                    race_payload = get_with_retry(client, f"races/{race_id}", args.retry)
                    if race_payload is None:
                        not_found += 1
                        continue
                    save_snapshot(conn, f"races/{race_id}", race_id, race_payload)
                    save_race(conn, race_id, None, race_payload, meta["number"])
                    conn.commit()
                    races_imported += 1
                conn.commit()
                if days % 10 == 0 or current == end:
                    print(
                        f"{days} dagar | lopp hittade: {races_found} | nya/uppdaterade: "
                        f"{races_imported} | redan fanns: {races_skipped} | "
                        f"ej trav: {not_trot} | ej Sverige: {not_sweden} | "
                        f"404: {not_found} | fel: {errors}",
                        flush=True,
                    )
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                errors += 1
                conn.commit()
                print(f"FEL {day}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            current += timedelta(days=1)
    except KeyboardInterrupt:
        print("\\nAvbruten. Sparade lopp finns kvar; kör samma kommando igen.")
    finally:
        conn.commit()
        counts = {
            "omgångar": conn.execute("SELECT COUNT(*) FROM meetings").fetchone()[0],
            "lopp": conn.execute("SELECT COUNT(*) FROM races").fetchone()[0],
            "häststarter": conn.execute("SELECT COUNT(*) FROM horses").fetchone()[0],
        }
        conn.close()
        print("KLART / PAUSAT")
        print(json.dumps({
            "dagar": days, "lopp_hittade": races_found,
            "nya_eller_uppdaterade_lopp": races_imported,
            "redan_importerade_lopp": races_skipped,
            "ej_trav": not_trot, "ej_sverige": not_sweden,
            "404_eller_saknas": not_found, "fel": errors, **counts,
        }, ensure_ascii=False, indent=2))
        print("Kör audit_data.py och coverage_audit.py efter importen.")


if __name__ == "__main__":
    main()
