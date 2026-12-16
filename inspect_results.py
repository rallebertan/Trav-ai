"""Inspect ATG result and odds encodings without making assumptions about their meaning."""
import json
from collections import Counter
from trav_ai.storage import connect

def main():
    conn = connect()
    rows = conn.execute(
        "SELECT horse_name, start_number, finish_position, odds, scratched, payload_json "
        "FROM horses ORDER BY race_id, CAST(start_number AS INTEGER)"
    ).fetchall()

    finish_counts = Counter()
    odds_counts = Counter()
    scratched_counts = Counter()
    samples = []

    for row in rows:
        raw = json.loads(row["payload_json"])
        result = raw.get("result") if isinstance(raw.get("result"), dict) else {}
        finish = result.get("finishOrder", row["finish_position"])
        odds = result.get("finalOdds", row["odds"])
        finish_counts[str(finish)] += 1
        odds_counts[str(odds)] += 1
        scratched_counts[str(raw.get("scratched", row["scratched"]))] += 1
        if len(samples) < 20 and (finish is not None or raw.get("scratched")):
            samples.append({
                "horse": row["horse_name"],
                "number": row["start_number"],
                "finishOrder": finish,
                "finalOdds": odds,
                "scratched": raw.get("scratched"),
                "result_keys": sorted(result.keys()),
            })

    print("ANTAL STARTER:", len(rows))
    print("\nFINISHORDER – vanligaste råvärden:")
    for value, count in finish_counts.most_common(30):
        print(f"  {value}: {count}")
    print("\nFINALODDS – vanligaste råvärden:")
    for value, count in odds_counts.most_common(20):
        print(f"  {value}: {count}")
    print("\nSTRYKNINGSVÄRDEN:")
    for value, count in scratched_counts.items():
        print(f"  {value}: {count}")
    print("\nEXEMPEL – rådata:")
    for item in samples:
        print(json.dumps(item, ensure_ascii=False))
    conn.close()

if __name__ == "__main__":
    main()
