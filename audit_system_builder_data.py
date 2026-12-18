"""Audit historical ATG data needed for a system-builder backtest.

Read-only. Checks pool market shares, settled race results, game-level payout
fields and game/leg coverage for V64/V75/V85. It does not create tickets,
train models, or estimate ROI.

Run: python audit_system_builder_data.py
"""
from __future__ import annotations

import json
import sqlite3
from collections import Counter
from pathlib import Path

DB = Path("data/trav_ai.sqlite3")
GAME_TYPES = ("V64", "V75", "V85")
POOL_KEYS = ("V64", "V75", "V85")
PAYOUT_TOKENS = ("dividend", "payout", "utdel", "winning", "winner", "correct", "value")
RESULT_STATUSES = {"placerad", "opplacerad", "galopp", "diskvalificerad"}


def walk(value, path=""):
    if isinstance(value, dict):
        for key, child in value.items():
            current = f"{path}.{key}" if path else str(key)
            yield current, child
            yield from walk(child, current)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from walk(child, f"{path}[{index}]")


def safe_json(raw):
    try:
        value = json.loads(raw or "{}")
        return value if isinstance(value, dict) else {}
    except (TypeError, json.JSONDecodeError):
        return {}


def main():
    if not DB.exists():
        raise SystemExit(f"Saknar databas: {DB}")

    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    meetings = conn.execute("""
        SELECT m.game_id, upper(m.game_type) AS game_type, m.race_date,
               m.payload_json,
               COUNT(DISTINCT r.race_id) AS race_count,
               COUNT(h.horse_key) AS starter_count,
               SUM(CASE WHEN h.result_status IN
                   ('placerad','opplacerad','galopp','diskvalificerad')
                   THEN 1 ELSE 0 END) AS settled_count
        FROM meetings m
        LEFT JOIN races r ON r.game_id=m.game_id
        LEFT JOIN horses h ON h.race_id=r.race_id
        WHERE upper(m.game_type) IN ('V64','V75','V85')
        GROUP BY m.game_id
        ORDER BY m.race_date, m.game_type
    """).fetchall()

    horse_rows = conn.execute("""
        SELECT upper(m.game_type) AS game_type, m.game_id, r.race_id,
               r.race_number, h.start_number, h.finish_position,
               h.finish_order, h.result_status, h.scratched, h.payload_json
        FROM meetings m
        JOIN races r ON r.game_id=m.game_id
        JOIN horses h ON h.race_id=r.race_id
        WHERE upper(m.game_type) IN ('V64','V75','V85')
    """).fetchall()

    market_by_game = Counter()
    market_races_by_game = Counter()
    payout_paths = {kind: Counter() for kind in GAME_TYPES}
    payout_examples = {kind: {} for kind in GAME_TYPES}
    meeting_summaries = []

    for row in meetings:
        kind = row["game_type"]
        payload = safe_json(row["payload_json"])
        pool = payload.get("pools") if isinstance(payload.get("pools"), dict) else {}
        pool_obj = next((v for k, v in pool.items() if str(k).upper() == kind and isinstance(v, dict)), {})
        # Capture actual ATG payout/dividend fields only; do not infer them.
        for path, value in walk(pool_obj, f"pools.{kind}"):
            leaf = path.rsplit(".", 1)[-1].split("[", 1)[0].lower()
            if any(token in leaf for token in PAYOUT_TOKENS):
                payout_paths[kind][path] += 1
                if path not in payout_examples[kind] and value not in (None, "", [], {}):
                    payout_examples[kind][path] = value
        meeting_summaries.append({
            "game_type": kind,
            "game_id": row["game_id"],
            "date": row["race_date"],
            "races": row["race_count"] or 0,
            "starters": row["starter_count"] or 0,
            "settled": row["settled_count"] or 0,
            "pool_keys": ",".join(sorted(str(k) for k in pool.keys())),
            "pool_object_keys": ",".join(sorted(str(k) for k in pool_obj.keys())),
        })

    for row in horse_rows:
        kind = row["game_type"]
        horse = safe_json(row["payload_json"])
        pools = horse.get("pools") if isinstance(horse.get("pools"), dict) else {}
        pool_obj = next((v for k, v in pools.items() if str(k).upper() == kind and isinstance(v, dict)), {})
        raw = pool_obj.get("betDistribution")
        try:
            if raw is not None and float(raw) >= 0:
                market_by_game[(kind, row["game_id"])] += 1
                market_races_by_game[(kind, row["game_id"], row["race_id"])] += 1
        except (TypeError, ValueError):
            pass

    print("=== TRAV-AI – SYSTEMBYGGARE: DATAREVISION ===")
    print(f"Omgångar i databasen: {len(meetings)}")
    for kind in GAME_TYPES:
        games = [m for m in meeting_summaries if m["game_type"] == kind]
        starters = sum(m["starters"] for m in games)
        settled = sum(m["settled"] for m in games)
        complete_market = sum(
            1 for m in games
            if market_by_game[(kind, m["game_id"])] > 0
        )
        print(f"\n--- {kind} ---")
        print(f"Omgångar: {len(games)} | Häststarter: {starters} | Avgjorda: {settled}")
        print(f"Omgångar med minst en sparad marknadsandel: {complete_market}/{len(games)}")
        print("Payout-/utdelningsfält i mötespayload:")
        if payout_paths[kind]:
            for path, count in payout_paths[kind].most_common(25):
                example = json.dumps(payout_examples[kind].get(path), ensure_ascii=False)
                if len(example) > 180:
                    example = example[:177] + "..."
                print(f"  {path} | förekomster {count} | exempel {example}")
        else:
            print("  Inga identifierade utdelningsfält under poolobjektet.")

    print("\n=== SENASTE OMGÅNGAR (urval) ===")
    for m in meeting_summaries[-15:]:
        kind = m["game_type"]
        share_count = market_by_game[(kind, m["game_id"])]
        print(
            f"{m['date']} | {kind} | lopp {m['races']} | starter {m['starters']} "
            f"| avgjorda {m['settled']} | starter med poolandel {share_count} "
            f"| poolnycklar [{m['pool_keys']}]"
        )

    print("\n=== VIKTIGT ===")
    print("- ROI kräver officiell utdelning för rätt antal rätt i varje omgång.")
    print("- Slutodds ersätter inte poolens streck-/insatsandel.")
    print("- Omgångar utan komplett marknadsdata eller verifierad utdelning ska exkluderas från ROI.")
    print("- Den här revisionen är helt läsande och ändrar inte databasen.")
    conn.close()


if __name__ == "__main__":
    main()
