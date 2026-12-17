"""Evaluate immutable prospective predictions against official ATG results.

Reads one or more models/prospective_predictions_*.csv files and matches
race_id + start_number to the local SQLite horses table after results have
been refreshed with import_all_races.py --refresh-existing.

This evaluates hit rates only. It does NOT calculate ROI because the current
locked prediction files do not contain a verified pre-race win-odds snapshot.
Never overwrite or edit the original locked prediction files.

Examples:
  python evaluate_prospective_predictions.py
  python evaluate_prospective_predictions.py --date 2026-12-17
  python evaluate_prospective_predictions.py --file models/prospective_predictions_20261217_20261216_201704.csv
"""
from __future__ import annotations

import argparse
import glob
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

DB_DEFAULT = Path("data/trav_ai.sqlite3")
PREDICTION_GLOB = "models/prospective_predictions_*.csv"
OUTPUT_DIR = Path("models")


def load_results(db_path: Path) -> pd.DataFrame:
    if not db_path.exists():
        raise SystemExit(f"Saknar databas: {db_path}")
    with sqlite3.connect(db_path) as conn:
        results = pd.read_sql_query(
            """
            SELECT r.race_id, r.race_number, r.payload_json AS race_payload,
                   h.start_number, h.horse_name, h.finish_position,
                   h.finish_order, h.result_status, h.odds,
                   h.scratched, h.galloped, h.disqualified
            FROM horses h
            JOIN races r ON r.race_id = h.race_id
            """,
            conn,
        )
    if results.empty:
        raise SystemExit("Databasen innehåller inga hästresultat.")
    results["race_id"] = results["race_id"].astype(str)
    results["start_number"] = results["start_number"].astype(str)
    results["finish_position"] = pd.to_numeric(results["finish_position"], errors="coerce")
    results["finish_order"] = pd.to_numeric(results["finish_order"], errors="coerce")
    results["result_status"] = results["result_status"].fillna("").astype(str).str.lower().str.strip()
    results["scratched"] = results["scratched"].fillna("").astype(str).str.lower()
    return results


def read_predictions(files: list[Path]) -> pd.DataFrame:
    frames = []
    for path in files:
        frame = pd.read_csv(path, dtype={"race_id": "string", "start_number": "string"})
        required = {"race_id", "start_number", "model_rank", "horse_name"}
        missing = required - set(frame.columns)
        if missing:
            raise SystemExit(f"{path} saknar kolumner: {', '.join(sorted(missing))}")
        frame["source_file"] = path.name
        frames.append(frame)
    if not frames:
        raise SystemExit("Hittade inga låsta prognosfiler.")
    pred = pd.concat(frames, ignore_index=True)
    pred["race_id"] = pred["race_id"].astype(str)
    pred["start_number"] = pred["start_number"].astype(str)
    pred["model_rank"] = pd.to_numeric(pred["model_rank"], errors="coerce")
    pred["race_date"] = pd.to_datetime(pred["race_date"], errors="coerce")
    return pred


def main():
    parser = argparse.ArgumentParser(description="Rätta låsta TRAV-AI-prognoser mot ATG-resultat.")
    parser.add_argument("--db", default=str(DB_DEFAULT))
    parser.add_argument("--date", help="Begränsa till tävlingsdatum YYYY-MM-DD.")
    parser.add_argument("--file", help="En specifik låst prognos-CSV.")
    args = parser.parse_args()

    if args.file:
        files = [Path(args.file)]
        if not files[0].exists():
            raise SystemExit(f"Hittar inte prognosfilen: {files[0]}")
    else:
        model_files = [Path(p) for p in sorted(glob.glob(PREDICTION_GLOB))]
        consensus_files = [Path(p) for p in sorted(glob.glob("models/prospective_consensus_predictions_*.csv"))]
        files = model_files + consensus_files
    if args.file:
        consensus_file = Path(str(files[0]).replace("prospective_predictions_", "prospective_consensus_predictions_"))
        if consensus_file.exists():
            files.append(consensus_file)
    pred = read_predictions(files)
    if args.date:
        pred = pred[pred["race_date"].dt.strftime("%Y-%m-%d").eq(args.date)].copy()
    if pred.empty:
        raise SystemExit("Inga prognoser matchade valt datum.")

    results = load_results(Path(args.db))
    merged = pred.merge(
        results,
        on=["race_id", "start_number"],
        how="left",
        suffixes=("_prediction", "_result"),
        validate="many_to_one",
    )
    # A result is considered settled only if ATG has assigned a placing,
    # non-placing, disqualification, gallop, or scratching status.
    settled_status = {"placerad", "opplacerad", "diskvalificerad", "galopp", "struken"}
    merged["settled"] = merged["result_status"].isin(settled_status)
    merged["is_scratched"] = (
        merged["result_status"].eq("struken")
        | merged["scratched"].isin({"true", "1"})
    )
    merged["is_winner"] = merged["finish_position"].eq(1) & ~merged["is_scratched"]
    merged["is_top3"] = (
        merged["result_status"].eq("placerad")
        & merged["finish_position"].between(1, 3)
    )
    merged["model_rank"] = pd.to_numeric(merged["model_rank"], errors="coerce")

    race_rows = []
    for (race_id, race_date, model_version, source_file), race in merged.groupby(
        ["race_id", "race_date", "model_version", "source_file"], dropna=False
    ):
        settled = race[race["settled"] & ~race["is_scratched"]].copy()
        if settled.empty:
            continue
        ranked = settled.sort_values(["model_rank", "start_number"])
        top3 = ranked[ranked["model_rank"] <= 3]
        winners = settled[settled["is_winner"]]
        winner_rank = float(winners["model_rank"].min()) if not winners.empty else np.nan
        race_rows.append({
            "race_date": race_date.date().isoformat() if pd.notna(race_date) else "",
            "race_id": str(race_id),
            "track": str(race["track"].iloc[0]) if "track" in race else "",
            "race_number": str(race["race_number_prediction"].iloc[0]) if "race_number_prediction" in race and pd.notna(race["race_number_prediction"].iloc[0]) and str(race["race_number_prediction"].iloc[0]).strip() not in {"", "nan"} else (str(race["race_number_result"].iloc[0]) if "race_number_result" in race and pd.notna(race["race_number_result"].iloc[0]) else ""),
            "source_file": str(source_file),
            "model_version": str(model_version) if pd.notna(model_version) else "unknown",
            "settled_starters": int(len(settled)),
            "top3_picks": int(len(top3)),
            "top3_hits": int(top3["is_top3"].sum()),
            "top3_precision": float(top3["is_top3"].mean()) if len(top3) else np.nan,
            "winner_model_rank": winner_rank,
            "winner_in_top3": int(pd.notna(winner_rank) and winner_rank <= 3),
            "winner_top1": int(pd.notna(winner_rank) and winner_rank == 1),
            "winner_known": int(not winners.empty),
        })

    races = pd.DataFrame(race_rows)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    evaluated_at = datetime.now(timezone.utc).isoformat()
    if not races.empty:
        races["evaluated_at_utc"] = evaluated_at

    # Durable local history: one row per locked prediction file + race.
    # Re-running updates the same race row instead of duplicating it.
    history_path = OUTPUT_DIR / "prospective_history.csv"
    if history_path.exists():
        history = pd.read_csv(history_path, dtype={"race_id": "string", "source_file": "string"})
        if not races.empty:
            history = pd.concat([history, races], ignore_index=True, sort=False)
        if not history.empty:
            history = history.drop_duplicates(
                subset=["model_version", "source_file", "race_id"], keep="last"
            )
    else:
        history = races.copy()
    if not history.empty:
        history = history.sort_values(["race_date", "model_version", "track", "race_id"])
        history.to_csv(history_path, index=False, encoding="utf-8-sig")
    merged.to_csv(OUTPUT_DIR / "prospective_runner_results.csv", index=False, encoding="utf-8-sig")
    races.to_csv(OUTPUT_DIR / "prospective_race_results.csv", index=False, encoding="utf-8-sig")

    # Keep model versions separate: never let results from different locked
    # model versions blur into one headline score.
    version_rows = []
    if not races.empty:
        for version, group in races.groupby("model_version", dropna=False):
            settled_group = group[group["winner_known"].eq(1)]
            picks = int(settled_group["top3_picks"].sum()) if not settled_group.empty else 0
            hits = int(settled_group["top3_hits"].sum()) if not settled_group.empty else 0
            version_rows.append({
                "model_version": str(version),
                "prediction_files": ";".join(sorted(group["source_file"].astype(str).unique())),
                "settled_races": int(len(settled_group)),
                "settled_starters": int(group["settled_starters"].sum()),
                "top3_picks": picks,
                "top3_hits": hits,
                "top3_precision": float(hits / picks) if picks else None,
                "winner_in_top3": float(settled_group["winner_in_top3"].mean()) if not settled_group.empty else None,
                "winner_top1": float(settled_group["winner_top1"].mean()) if not settled_group.empty else None,
            })
    version_summary = pd.DataFrame(version_rows)
    version_summary.to_csv(OUTPUT_DIR / "prospective_model_version_summary.csv", index=False, encoding="utf-8-sig")

    settled_races = races[races["winner_known"].eq(1)]
    total_top3_picks = int(settled_races["top3_picks"].sum()) if not settled_races.empty else 0
    total_hits = int(settled_races["top3_hits"].sum()) if not settled_races.empty else 0
    summary = {
        "prediction_files": [p.name for p in files],
        "prediction_starts": int(len(pred)),
        "matched_starts": int(merged["result_status"].notna().sum()),
        "settled_starts": int(merged["settled"].sum()),
        "settled_races_with_winner": int(len(settled_races)),
        "top3_picks": total_top3_picks,
        "top3_hits": total_hits,
        "top3_precision": float(total_hits / total_top3_picks) if total_top3_picks else None,
        "winner_in_top3": float(settled_races["winner_in_top3"].mean()) if not settled_races.empty else None,
        "winner_top1": float(settled_races["winner_top1"].mean()) if not settled_races.empty else None,
        "roi_calculated": False,
        "roi_note": "Ingen verifierad förhandsodds-snapshot finns i nuvarande låsta prognosfiler; ROI beräknas därför inte.",
    }
    (OUTPUT_DIR / "prospective_evaluation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("=== TRAV-AI: FRAMÅTTEST – RÄTTNING AV LÅSTA PROGNOSER ===")
    print(f"Prognosstarter: {summary['prediction_starts']} | matchade starter: {summary['matched_starts']}")
    print(f"Färdiga starter: {summary['settled_starts']} | färdiga lopp med identifierad vinnare: {summary['settled_races_with_winner']}")
    if summary["top3_precision"] is not None:
        print(f"Topp 3-träff: {summary['top3_hits']}/{summary['top3_picks']} = {summary['top3_precision']:.2%}")
        print(f"Vinnaren i modellens topp 3: {summary['winner_in_top3']:.2%}")
        print(f"Vinnaren rankad etta: {summary['winner_top1']:.2%}")
    else:
        print("Inga färdiga lopp med identifierad vinnare ännu.")
    print("\n=== RESULTAT PER LOPP ===")
    if races.empty:
        print("Inga färdiga lopp matchades mot databasen.")
    else:
        print(races.to_string(index=False))
    print("\nSparat: models/prospective_runner_results.csv")
    print("Sparat: models/prospective_race_results.csv")
    print("Sparat historik: models/prospective_history.csv")
    print("Sparat: models/prospective_evaluation_summary.json")
    if not version_summary.empty:
        print("\n=== RESULTAT PER MODELLVERSION ===")
        print(version_summary.to_string(index=False))
    print("\nSparat: models/prospective_model_version_summary.csv")
    print("ROI beräknas inte: förhandsodds har ännu inte sparats separat.")


if __name__ == "__main__":
    main()
