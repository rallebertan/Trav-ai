"""Summarize ATG result status fields alongside finishOrder and place."""
import json
from collections import defaultdict, Counter
from trav_ai.storage import connect

def main():
    conn = connect()
    rows = conn.execute("SELECT payload_json FROM horses").fetchall()
    by_finish = defaultdict(Counter)
    examples = defaultdict(list)
    status_counts = Counter()

    for row in rows:
        start = json.loads(row["payload_json"])
        result = start.get("result") if isinstance(start.get("result"), dict) else {}
        finish = result.get("finishOrder")
        place = result.get("place")
        status = (
            "struken" if start.get("scratched") is True else
            "diskvalificerad" if result.get("disqualified") is True else
            "galopp" if result.get("galloped") is True else
            "övrig/normal"
        )
        status_counts[status] += 1
        by_finish[str(finish)][f"place={place!r}; status={status}"] += 1
        if len(examples[str(finish)]) < 3:
            examples[str(finish)].append({
                "finishOrder": finish,
                "place": place,
                "status": status,
                "result": result,
            })

    print("STATUSFÖRDELNING:")
    for key, count in status_counts.most_common():
        print(f"  {key}: {count}")

    print("\nFINISHORDER MED PLACE/STATUS:")
    for finish in sorted(by_finish, key=lambda x: (int(x) if x.lstrip("-").isdigit() else 99999, x)):
        print(f"\n  finishOrder={finish}")
        for signature, count in by_finish[finish].most_common():
            print(f"    {signature}: {count}")
        for sample in examples[finish][:1]:
            print("    Exempel:", json.dumps(sample, ensure_ascii=False))

    conn.close()

if __name__ == "__main__":
    main()
