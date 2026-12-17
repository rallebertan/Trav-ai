"""Audit available historical V64 market data for the upset-radar experiment.

Read-only: inspects imported ATG meeting/race snapshots and stored horse odds.
Does not modify the database, train models, or change live predictions.

Run: python audit_upset_data.py
"""
from __future__ import annotations

import json
import sqlite3
from collections import Counter
from pathlib import Path

DB_PATH = Path("data/trav_ai.sqlite3")
TOKENS = ("bet", "percent", "share", "pool", "odds", "stake", "procent", "insats")


def walk(value, path=""):
    if isinstance(value, dict):
        for key, child in value.items():
            current = f"{path}.{key}" if path else str(key)
            yield current, child
            yield from walk(child, current)
    elif isinstance(value, list):
        for index, child in enumerate(value[:3]):
            yield from walk(child, f"{path}[{index}]")


def main():
    if not DB_PATH.exists():
        raise SystemExit(f"Saknar databas: {DB_PATH}")
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    meetings = conn.execute("""
        SELECT game_id, game_type, race_date, payload_json
        FROM meetings WHERE upper(game_type)='V64'
        ORDER BY race_date
    """).fetchall()
    print("=== TRAV-AI: SKRÄLLRADAR – DATAGRANSKNING ===")
    print(f"V64-omgångar i databasen: {len(meetings)}")
    if meetings:
        print(f"Datumintervall: {meetings[0]['race_date']} till {meetings[-1]['race_date']}")

    key_counts = Counter()
    examples = {}
    payload_parse_errors = 0
    for meeting in meetings:
        try:
            payload = json.loads(meeting["payload_json"])
        except (TypeError, json.JSONDecodeError):
            payload_parse_errors += 1
            continue
        for path, value in walk(payload):
            leaf = path.rsplit(".", 1)[-1].split("[", 1)[0].lower()
            if any(token in leaf for token in TOKENS):
                key_counts[path] += 1
                if path not in examples and value not in (None, "", [], {}):
                    examples[path] = value

    print(f"Felaktiga mötespayloads: {payload_parse_errors}")
    print("\n=== FÄLT SOM KAN INNEHÅLLA SPELPROCENT / ODDS ===")
    if not key_counts:
        print("Inga matchande fältnamn hittades i mötespayloads.")
    for path, count in key_counts.most_common(60):
        value = examples.get(path)
        rendered = json.dumps(value, ensure_ascii=False)
        if len(rendered) > 240:
            rendered = rendered[:237] + "..."
        print(f"{count:>4} | {path} | exempel: {rendered}")

    horse_stats = conn.execute("""
        SELECT COUNT(*) AS total,
               SUM(CASE WHEN odds IS NOT NULL AND trim(odds)<>'' THEN 1 ELSE 0 END) AS with_odds,
               SUM(CASE WHEN scratched IN ('1','true','True') OR result_status='struken' THEN 1 ELSE 0 END) AS scratched
        FROM horses h
        JOIN races r ON r.race_id=h.race_id
        JOIN meetings m ON m.game_id=r.game_id
        WHERE upper(m.game_type)='V64'
    """).fetchone()
    print("\n=== SPARADE HÄSTODDS ===")
    print(f"Starter: {horse_stats['total'] or 0}")
    print(f"Med odds: {horse_stats['with_odds'] or 0}")
    print(f"Strukna: {horse_stats['scratched'] or 0}")

    race_stats = conn.execute("""
        SELECT COUNT(DISTINCT r.race_id) AS races,
               COUNT(DISTINCT r.race_id || ':' || h.start_number) AS starters
        FROM races r
        JOIN meetings m ON m.game_id=r.game_id
        LEFT JOIN horses h ON h.race_id=r.race_id
        WHERE upper(m.game_type)='V64'
    """).fetchone()
    print(f"V64-lopp: {race_stats['races'] or 0} | Häststarter: {race_stats['starters'] or 0}")

    print("\n=== TOLKNING ===")
    print("- Slutodds är inte samma sak som spelprocent i V64-poolen.")
    print("- Skrällradarns marknadsjämförelse ska använda poolprocent bara om den finns i sparade data.")
    print("- Om poolprocent saknas kan vi först testa AI-rankning mot slutodds, tydligt märkt som en separat proxy.")
    print("- Ingen modell har tränats och inga prognoser eller databastabeller har ändrats.")
    conn.close()


if __name__ == "__main__":
    main()
