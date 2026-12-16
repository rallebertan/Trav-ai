"""Inspect whether stored ATG fields are meaningful and usable before a race.

Read-only. Does not train a model or change the database.
Run: python feature_readiness.py
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from trav_ai.storage import connect

DB_PATH = Path("data/trav_ai.sqlite3")


def obj(value):
    try:
        value = json.loads(value)
        return value if isinstance(value, dict) else {}
    except (TypeError, json.JSONDecodeError):
        return {}


def path_value(data, path):
    value = data
    for part in path.split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(part)
    return value


def nonempty(value):
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (dict, list)):
        return bool(value)
    return True


def pct(n, total):
    return f"{100*n/total:.1f}%" if total else "n/a"


def main():
    conn = connect(DB_PATH)
    race_rows = conn.execute(
        "SELECT race_id, game_id, payload_json FROM races ORDER BY race_id"
    ).fetchall()
    start_rows = conn.execute(
        "SELECT race_id, horse_name, payload_json FROM horses ORDER BY race_id, start_number"
    ).fetchall()
    races = {r["race_id"]: (r["game_id"], obj(r["payload_json"])) for r in race_rows}
    starts = [(r["race_id"], obj(r["payload_json"])) for r in start_rows]
    n = len(starts)
    nr = len(races)

    print("=== TRAV-AI: FEATURE-READINESS ===")
    print(f"Lopp: {nr} | Häststarter: {n}")

    print("\n--- Meningsfull täckning per start ---")
    checks = [
        ("Häst-ID", lambda s: path_value(s, "horse.id")),
        ("Kusk-ID", lambda s: path_value(s, "driver.id")),
        ("Tränar-ID", lambda s: path_value(s, "horse.trainer.id")),
        ("Startspår", lambda s: path_value(s, "postPosition")),
        ("Hästens kön", lambda s: path_value(s, "horse.sex")),
        ("Hästens ålder", lambda s: path_value(s, "horse.age")),
        ("Hästens livsstatistik", lambda s: path_value(s, "horse.statistics.life")),
        ("Senaste fem starter-statistik", lambda s: path_value(s, "horse.statistics.lastFiveStarts")),
        ("Skoinfo rapporterad", lambda s: path_value(s, "horse.shoes.reported") is True),
        ("Vagninfo rapporterad", lambda s: path_value(s, "horse.sulky.reported") is True),
        ("Resultat/slutodds (EFTER lopp)", lambda s: path_value(s, "result.finalOdds")),
    ]
    for label, getter in checks:
        count = sum(nonempty(getter(s)) for _, s in starts)
        print(f"  {label:38} {count:5}/{n:<5} {pct(count,n)}")

    print("\n--- Loppförutsättningar ---")
    race_checks = [
        ("Startmetod", lambda r: r.get("startMethod")),
        ("Bana", lambda r: path_value(r, "track.name")),
        ("Banförhållande", lambda r: r.get("trackCondition") or path_value(r, "track.condition")),
        ("Distans", lambda r: r.get("distance")),
        ("Starttid", lambda r: r.get("scheduledStartTime")),
        ("Prissumma", lambda r: r.get("prize")),
    ]
    for label, getter in race_checks:
        count = sum(nonempty(getter(payload)) for _, payload in races.values())
        print(f"  {label:38} {count:5}/{nr:<5} {pct(count,nr)}")

    print("\n--- Skor och vagn: rapporteringsstatus ---")
    for label, path in (("Skor", "horse.shoes.reported"), ("Vagn", "horse.sulky.reported")):
        values = Counter(str(path_value(s, path)).lower() for _, s in starts)
        print(f"  {label}: " + ", ".join(f"{k}={v}" for k, v in sorted(values.items())))

    print("\n--- Årsstatistik: vilka år finns i startpayloaden? ---")
    years = Counter()
    for _, s in starts:
        stats = path_value(s, "horse.statistics.years")
        if isinstance(stats, dict):
            years.update(stats.keys())
    print("  " + (", ".join(f"{year}: {count} starter" for year, count in sorted(years.items())) or "Ingen årsstatistik hittad"))

    print("\n--- Exempel på nycklar i senaste-fem-starter-statistiken ---")
    sample = next((path_value(s, "horse.statistics.lastFiveStarts") for _, s in starts
                   if isinstance(path_value(s, "horse.statistics.lastFiveStarts"), dict)), {})
    print("  " + (", ".join(sorted(sample.keys())) if sample else "Ingen sådan struktur hittad"))

    print("\n--- Databasens råa loppdatum ---")
    dates = sorted({str(path_value(p, "date") or "") for _, p in races.values() if path_value(p, "date")})
    if dates:
        print(f"  {dates[0]} till {dates[-1]} ({len(dates)} unika datum)")

    print("\n--- Viktig tolkning ---")
    print("  result.*, finalOdds och poolernas slut-/resultatfält är efterhandsdata")
    print("  och får inte användas som prediktionsindata före start.")
    print("  Hästens års- och livsstatistik måste tidsstämplas eller återskapas")
    print("  från tidigare lopp innan den kan godkännas för historiskt test.")
    print("  shoes.reported/sulky.reported visar om uppgiften rapporterats,")
    print("  inte om hästen har skor eller vilken vagn som faktiskt används.")
    conn.close()


if __name__ == "__main__":
    main()
