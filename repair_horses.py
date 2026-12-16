"""Rebuild normalized horse rows from the ATG race JSON already stored locally."""
import json
from trav_ai.storage import connect, save_race

def main():
    conn = connect()
    races = conn.execute(
        "SELECT race_id, game_id, race_number, payload_json FROM races ORDER BY race_id"
    ).fetchall()
    processed = 0
    for row in races:
        payload = json.loads(row["payload_json"])
        save_race(conn, row["race_id"], row["game_id"], payload, row["race_number"])
        processed += 1
        if processed % 25 == 0:
            conn.commit()
    conn.commit()

    print(f"Lopp ombearbetade: {processed}")
    print(f"Häststarter: {conn.execute('SELECT COUNT(*) FROM horses').fetchone()[0]}")
    for column in ("horse_name", "driver", "trainer", "finish_position", "odds"):
        missing = conn.execute(
            f"SELECT COUNT(*) FROM horses WHERE {column} IS NULL OR {column} = ''"
        ).fetchone()[0]
        print(f"Saknar {column}: {missing}")
    print("Strukna:", conn.execute(
        "SELECT COUNT(*) FROM horses WHERE scratched IN ('true','1','True')"
    ).fetchone()[0])
    conn.close()

if __name__ == "__main__":
    main()
