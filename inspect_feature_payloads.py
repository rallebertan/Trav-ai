"""Inspect nested ATG feature payloads (read-only; no model training).

Run: python inspect_feature_payloads.py
"""
from __future__ import annotations
import json
from collections import Counter, defaultdict
from pathlib import Path
from trav_ai.storage import connect

DB = Path("data/trav_ai.sqlite3")


def load(value):
    try:
        data = json.loads(value)
        return data if isinstance(data, dict) else {}
    except (TypeError, json.JSONDecodeError):
        return {}


def walk(value, prefix=""):
    if isinstance(value, dict):
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(child, dict):
                yield from walk(child, path)
            elif isinstance(child, list):
                yield path + "[]", child
                for item in child[:2]:
                    if isinstance(item, dict):
                        yield from walk(item, path + "[]")
            else:
                yield path, child


def short(value):
    text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return text if len(text) <= 180 else text[:177] + "..."


def main():
    conn = connect(DB)
    rows = conn.execute("SELECT race_id, payload_json FROM races ORDER BY race_id").fetchall()
    counts = Counter()
    samples = defaultdict(list)
    dates = {}
    for row in rows:
        race = load(row["payload_json"])
        dates[row["race_id"]] = race.get("date")
        starts = race.get("starts") or race.get("starters") or race.get("horses") or []
        for start in starts:
            if not isinstance(start, dict):
                continue
            horse = start.get("horse") if isinstance(start.get("horse"), dict) else {}
            for section in ("statistics", "shoes", "sulky", "sex", "age"):
                value = horse.get(section)
                if isinstance(value, (dict, list)):
                    for path, leaf in walk(value, "horse." + section):
                        counts[path] += 1
                        if len(samples[path]) < 3 and leaf is not None:
                            samples[path].append(leaf)
                elif value is not None:
                    path = "horse." + section
                    counts[path] += 1
                    if len(samples[path]) < 3:
                        samples[path].append(value)

    print("=== ATG: DETALJGRANSKNING AV STATISTIK, SKOR OCH VAGN ===")
    print(f"Lopp analyserade: {len(rows)}")
    print("\n--- Statistikfält (fältvägar och exempelvärden) ---")
    for path, count in counts.most_common():
        if path.startswith("horse.statistics."):
            print(f"{path:62} {count:5} | " + " ; ".join(short(x) for x in samples[path]))

    print("\n--- Skor och vagn (fältvägar och exempelvärden) ---")
    for section in ("horse.shoes", "horse.sulky"):
        print(f"\n{section}")
        found = [(p,c) for p,c in counts.items() if p == section or p.startswith(section + ".")]
        if not found:
            print("  Inga fält hittades")
        for path, count in sorted(found):
            print(f"  {path:58} {count:5} | " + " ; ".join(short(x) for x in samples[path]))

    print("\n--- Kontroll av statistikens årtal ---")
    year_paths = [p for p in counts if p.startswith("horse.statistics.years.")]
    years = sorted({p.split(".")[3] for p in year_paths if len(p.split(".")) > 3})
    print("Årsnycklar: " + (", ".join(years) if years else "inga"))
    print("OBS: fältens existens visar inte när statistiken senast uppdaterades.")
    print("Jämför inte 2026-årsstatistik i ett historiskt lopp med facit utan")
    print("att först verifiera att statistiken avser läget före loppets start.")
    conn.close()


if __name__ == "__main__":
    main()
