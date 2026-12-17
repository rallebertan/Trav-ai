"""Import historical V64/V75/V85 meetings. Resumable; does not place bets."""
from __future__ import annotations
import argparse, json, sys, time
from datetime import date, timedelta
from pathlib import Path
from trav_ai.atg import AtgClient, find_games, walk_dicts
from trav_ai.storage import connect, save_meeting, save_snapshot, save_race

def parse_date(value: str) -> date: return date.fromisoformat(value)
def find_race_objects(payload):
    found, seen = [], set()
    for obj in walk_dicts(payload):
        rid = obj.get("id") or obj.get("raceId")
        starts = obj.get("starts") or obj.get("starters") or obj.get("horses")
        if rid and isinstance(starts, list) and str(rid) not in seen:
            seen.add(str(rid)); found.append(obj)
    return found
def main():
    parser = argparse.ArgumentParser(description="Importera historiska V64/V75/V85-data till Trav-AI")
    parser.add_argument("--start", default="2011-01-01")
    parser.add_argument("--end", default=date.today().isoformat())
    parser.add_argument("--types", default="V64,V75,V85", help="Spelformer, t.ex. V64,V75,V85")
    parser.add_argument("--interval", type=float, default=1.2)
    parser.add_argument("--db", default="data/trav_ai.sqlite3")
    parser.add_argument("--retry", type=int, default=3)
    args = parser.parse_args()
    start, end = parse_date(args.start), parse_date(args.end)
    if end < start: parser.error("--end måste vara samma datum eller senare än --start")
    game_types = [x.strip().upper() for x in args.types.split(",") if x.strip()]
    db_path = Path(args.db); conn = connect(db_path); client = AtgClient(min_interval=args.interval)
    total_days = (end-start).days+1; imported=skipped=errors=games_seen=0
    print(f"Trav-AI historikimport: {', '.join(game_types)} | {start} till {end}")
    print(f"Databas: {db_path.resolve()} | {total_days} kalenderdagar")
    print("Importen kan ta tid. Avbryt med Ctrl+C och kör samma kommando igen för att fortsätta.")
    current=start; day_index=0
    try:
        while current <= end:
            day_index+=1; day_string=current.isoformat()
            try:
                calendar=None
                for attempt in range(args.retry):
                    try: calendar=client.get_json(f"calendar/day/{day_string}"); break
                    except Exception:
                        if attempt+1 == args.retry: raise
                        time.sleep(min(10,2**attempt))
                save_snapshot(conn,f"calendar/day/{day_string}",day_string,calendar)
                day_games=[]
                for game_type in game_types: day_games.extend(find_games(calendar,game_type))
                unique={str(g.get("id")):g for g in day_games if g.get("id")}
                for game_id,game_meta in unique.items():
                    games_seen+=1
                    if conn.execute("SELECT 1 FROM meetings WHERE game_id=?",(game_id,)).fetchone():
                        skipped+=1; continue
                    game_payload=None
                    for attempt in range(args.retry):
                        try: game_payload=client.get_json(f"games/{game_id}"); break
                        except Exception:
                            if attempt+1 == args.retry: raise
                            time.sleep(min(10,2**attempt))
                    save_snapshot(conn,f"games/{game_id}",game_id,game_payload)
                    game_type=str(game_meta.get("type") or game_meta.get("gameType") or "").upper()
                    if not game_type: game_type=next((t for t in game_types if t in game_id.upper()),"UNKNOWN")
                    save_meeting(conn,game_id,game_type,day_string,game_payload)
                    for race in find_race_objects(game_payload):
                        race_id=str(race.get("id") or race.get("raceId"))
                        race_number=race.get("number") or race.get("raceNumber")
                        save_race(conn,race_id,game_id,race,race_number)
                    conn.commit(); imported+=1
                if day_index%25==0 or day_index==total_days:
                    conn.commit()
                    print(f"{day_index}/{total_days} dagar | omgångar hittade: {games_seen} | nya: {imported} | redan fanns: {skipped} | fel: {errors}",flush=True)
            except KeyboardInterrupt: raise
            except Exception as exc:
                errors+=1; conn.commit()
                print(f"FEL {day_string}: {type(exc).__name__}: {exc}",file=sys.stderr,flush=True)
            current+=timedelta(days=1)
    except KeyboardInterrupt: print("\nAvbruten. Sparade data finns kvar; kör samma kommando igen för att fortsätta.")
    finally:
        conn.commit()
        counts={"omgångar":conn.execute("SELECT COUNT(*) FROM meetings").fetchone()[0],"lopp":conn.execute("SELECT COUNT(*) FROM races").fetchone()[0],"häststarter":conn.execute("SELECT COUNT(*) FROM horses").fetchone()[0]}
        conn.close(); print("KLART / PAUSAT")
        print(json.dumps({"nya_omgangar":imported,"redan_importerade":skipped,"fel":errors,**counts},ensure_ascii=False,indent=2))
        print("Kontrollera felraderna och jämför urvalet mot ATG innan materialet används för modellträning.")
if __name__=="__main__": main()
