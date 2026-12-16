"""Inspect unknown result rows against their full ATG race payloads.

Read-only: prints race-level scratchings and every start's result fields.
"""
import json
from trav_ai.storage import connect

def main():
    conn = connect()
    unknowns = conn.execute(
        """SELECT race_id, horse_name, start_number
           FROM horses WHERE result_status='okänd'
           ORDER BY race_id, CAST(start_number AS INTEGER)"""
    ).fetchall()

    print(f"Okända starter: {len(unknowns)}")
    seen = set()
    for row in unknowns:
        race_id = row["race_id"]
        if race_id in seen:
            continue
        seen.add(race_id)
        race = conn.execute(
            "SELECT payload_json FROM races WHERE race_id=?", (race_id,)
        ).fetchone()
        if not race:
            print(f"\nSAKNAR LOPP: {race_id}")
            continue

        payload = json.loads(race["payload_json"])
        race_result = payload.get("result") if isinstance(payload.get("result"), dict) else {}
        scratchings = race_result.get("scratchings", [])
        print(f"\n=== {race_id} ===")
        print("Race result:", json.dumps(race_result, ensure_ascii=False))
        print("Scratchings:", json.dumps(scratchings, ensure_ascii=False))

        starts = payload.get("starts") or payload.get("starters") or payload.get("horses") or []
        for start in starts:
            if not isinstance(start, dict):
                continue
            result = start.get("result") if isinstance(start.get("result"), dict) else {}
            horse = start.get("horse") if isinstance(start.get("horse"), dict) else {}
            print(json.dumps({
                "number": start.get("number") or start.get("startNumber"),
                "name": horse.get("name") or start.get("name"),
                "out": start.get("out"),
                "scratched": start.get("scratched"),
                "place": result.get("place"),
                "finishOrder": result.get("finishOrder"),
                "galloped": result.get("galloped"),
                "disqualified": result.get("disqualified"),
                "scratched_result": result.get("scratched"),
            }, ensure_ascii=False))

    conn.close()

if __name__ == "__main__":
    main()
