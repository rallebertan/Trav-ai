"""Create immutable pre-race predictions for upcoming Swedish trot races.

The script fetches today's Swedish trot race cards, stores the raw cards in the
local SQLite database, rebuilds historical features, trains the locked
trainer+driver+context model on completed races strictly before the target
date, adds the 10 within-race percentile-rank features, and saves predictions
for races whose scheduled start is still in the future.

No odds, IDs, names, current results, or post-race fields are model inputs.
Each run creates a new timestamped file; existing prediction files are never
overwritten. Research only; does not place bets.

Run:
  python lock_live_predictions.py --date 2026-12-17 --track Bergsåker
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from trav_ai.atg import AtgClient
from trav_ai.storage import connect, save_race, save_snapshot
from import_all_races import calendar_races
from evaluate_error_analysis import PREFIXES, make_model
from evaluate_opponent_quality import add_opponent_features

DB_PATH = Path("data/trav_ai.sqlite3")
COMBINED_PATH = Path("data/combined_historical_features.csv")
MODEL_DIR = Path("models")
CONTEXT = ["post_position", "distance", "start_method", "track"]
RELATIVE_SOURCE = {
    "driver": [
        "driver_prior_starts", "driver_prior_win_rate", "driver_prior_top3_rate",
        "driver_prior_90d_win_rate", "driver_prior_365d_win_rate",
    ],
    "trainer": [
        "trainer_prior_starts", "trainer_prior_win_rate", "trainer_prior_top3_rate",
        "trainer_prior_90d_win_rate", "trainer_prior_365d_win_rate",
    ],
}
EXCLUDED_STATUS = {"", "okänd", "struken"}
SPECIAL_TRACK_TERMS = ("riders league", "horse show", "göteborg trav")


def parse_time(value):
    if not value:
        return None
    try:
        result = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if result.tzinfo is None:
            result = result.replace(tzinfo=ZoneInfo("Europe/Stockholm"))
        return result.astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def fetch_upcoming_races(target_date, db_path, track_filter=None):
    client = AtgClient(min_interval=1.2)
    calendar = client.get_json(f"calendar/day/{target_date}")
    if not isinstance(calendar, dict):
        raise SystemExit("ATG returnerade ingen giltig tävlingskalender.")
    conn = connect(db_path)
    found, saved, skipped = [], 0, []
    now = datetime.now(timezone.utc)

    for meta in calendar_races(calendar):
        if meta["country"] != "SE" or meta["sport"] != "trot":
            continue
        payload = client.get_json(f"races/{meta['id']}")
        if not isinstance(payload, dict):
            continue
        scheduled = parse_time(payload.get("scheduledStartTime"))
        race_date = str(payload.get("date") or "")[:10]
        track_obj = payload.get("track") if isinstance(payload.get("track"), dict) else {}
        track = track_obj.get("name") or track_obj.get("shortName") or meta.get("track_name") or ""
        if track_filter and track.strip().casefold() != track_filter.strip().casefold():
            continue
        if race_date != target_date:
            skipped.append((meta["id"], "datumet i loppkortet avviker"))
            continue
        if scheduled is None:
            skipped.append((meta["id"], "saknar läsbar planerad starttid"))
            continue
        if scheduled <= now:
            skipped.append((meta["id"], "starttiden har passerat"))
            continue
        # Race payload is saved locally so the feature builders can create
        # pre-race histories. Features themselves use strictly earlier dates.
        save_snapshot(conn, f"races/{meta['id']}", meta["id"], payload)
        save_race(conn, meta["id"], None, payload, meta.get("number"))
        conn.commit()
        found.append({
            "race_id": str(meta["id"]),
            "race_number": meta.get("number"),
            "track": str(track),
            "scheduled_start_utc": scheduled.isoformat(),
        })
        saved += 1

    conn.close()
    return found, saved, skipped


def rebuild_features():
    scripts = [
        "build_historical_features.py",
        "build_driver_features.py",
        "build_trainer_features.py",
        "merge_historical_features.py",
    ]
    for script in scripts:
        result = subprocess.run([sys.executable, script], text=True)
        if result.returncode:
            raise SystemExit(f"Featurebygget misslyckades: {script}")


def prepare_frame(path):
    if not path.exists():
        raise SystemExit(f"Saknar {path}.")
    df = pd.read_csv(path, dtype={"race_id": "string", "start_number": "string"})
    df["race_date"] = pd.to_datetime(df["race_date"], errors="coerce")
    df["current_result_status"] = (
        df["current_result_status"].fillna("").astype(str).str.lower().str.strip()
    )
    df["current_finish_position"] = pd.to_numeric(
        df["current_finish_position"], errors="coerce"
    )
    df["distance"] = pd.to_numeric(df["distance"], errors="coerce")
    df["track"] = df["track"].fillna("Okänt").astype(str).str.strip()
    df["start_method"] = (
        df["start_method"].fillna("Okänt").astype(str).str.strip().str.lower()
    )
    for col in df.columns:
        if col.startswith(("driver_prior_", "track_prior_", "method_prior_",
                           "pair_prior_", "trainer_prior_", "trainer_track_prior_",
                           "horse_pair_prior_", "driver_pair_prior_")):
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def main():
    parser = argparse.ArgumentParser(description="Lås förhandsprognoser för kommande travlopp.")
    parser.add_argument("--date", required=True, help="Tävlingsdatum YYYY-MM-DD")
    parser.add_argument("--track", default=None, help="Begränsa prognosen till en bana, t.ex. Bergsåker")
    parser.add_argument("--db", default=str(DB_PATH))
    parser.add_argument("--features", default=str(COMBINED_PATH))
    args = parser.parse_args()
    try:
        target = datetime.strptime(args.date, "%Y-%m-%d").date()
    except ValueError:
        parser.error("--date måste anges som YYYY-MM-DD")
    target_date = target.isoformat()

    db_path = Path(args.db)
    print(f"=== TRAV-AI: LÅSER FÖRHANDSPROGNOSER {target_date} ===")
    races, saved, skipped = fetch_upcoming_races(target_date, db_path, args.track)
    if args.track:
        print(f"Bana: {args.track}")
    if not races:
        print("Inga kommande svenska travlopp hittades med giltig framtida starttid.")
        print("Inga prognoser skapades.")
        for race_id, reason in skipped[:20]:
            print(f"  {race_id}: {reason}")
        return

    print(f"Hämtade och sparade {saved} kommande loppkort lokalt.")
    rebuild_features()
    df = prepare_frame(Path(args.features))
    # Add leak-safe opponent-strength features using each horse's opponent
    # history strictly before the date of the corresponding historical race.
    df = add_opponent_features(df)

    # Train only on completed historical starts from dates before target day.
    known = ~df["current_result_status"].isin(EXCLUDED_STATUS)
    known &= ~(
        df["current_result_status"].eq("placerad")
        & df["current_finish_position"].isna()
    )
    train = df[(df["race_date"] < pd.Timestamp(target_date)) & known].copy()
    train["target_top3"] = (
        train["current_result_status"].eq("placerad")
        & train["current_finish_position"].between(1, 3)
    ).astype(int)

    # Keep the same standard-race population as the model evaluation.
    ordinary = ~df["track"].str.lower().apply(
        lambda value: any(term in value for term in SPECIAL_TRACK_TERMS)
    )
    standard = (
        ordinary
        & df["distance"].between(1500, 3500)
        & df["start_method"].isin({"auto", "volte"})
    )
    train = train[standard.loc[train.index]].copy()
    if train.empty or train["target_top3"].nunique() < 2:
        raise SystemExit("Otillräckligt historiskt träningsunderlag före tävlingsdagen.")

    target_ids = {item["race_id"] for item in races}
    live = df[
        (df["race_date"] == pd.Timestamp(target_date))
        & df["race_id"].astype(str).isin(target_ids)
    ].copy()
    # Score every fetched future race card, including races outside the standard
    # evaluation population. The standard filter applies to training only.
    if live.empty:
        raise SystemExit("Inga starter hittades i de hämtade kommande loppkorten.")

    numeric = []
    for prefix_tuple in PREFIXES.values():
        for col in df.columns:
            if col.startswith(prefix_tuple) and col not in numeric:
                if pd.to_numeric(train[col], errors="coerce").notna().any():
                    train[col] = pd.to_numeric(train[col], errors="coerce")
                    live[col] = pd.to_numeric(live[col], errors="coerce")
                    numeric.append(col)
    if not numeric:
        raise SystemExit("Hittade inga tillåtna kusk-/tränarfeatures.")

    rank_features = []
    for source_cols in RELATIVE_SOURCE.values():
        for col in source_cols:
            if col not in df.columns:
                raise SystemExit(f"Saknar relativ rankningsfeature: {col}")
            feature = f"rel_rank__{col}"
            train[feature] = pd.to_numeric(train[col], errors="coerce").groupby(
                train["race_id"]
            ).rank(method="average", pct=True)
            live[feature] = pd.to_numeric(live[col], errors="coerce").groupby(
                live["race_id"]
            ).rank(method="average", pct=True)
            rank_features.append(feature)

    categorical = [col for col in CONTEXT if col in df.columns]
    features = numeric + rank_features
    field_strength_cols = [
        "current_field_strength",
        "current_field_best_opponent",
        "current_field_opponent_count",
    ]
    for col in field_strength_cols:
        if col not in df.columns:
            raise SystemExit(f"Saknar fältstyrkefeature: {col}")
        train[col] = pd.to_numeric(train[col], errors="coerce")
        live[col] = pd.to_numeric(live[col], errors="coerce")
        if train[col].notna().sum() == 0 or live[col].notna().sum() == 0:
            raise SystemExit(f"Fältstyrkefeature saknar värden i träning eller live: {col}")
        if train[col].nunique(dropna=True) < 2:
            raise SystemExit(f"Fältstyrkefeature saknar variation i träningsdata: {col}")

    variants = {
        "trainer_driver_context_plus_10_relative_ranks": [],
        "opponent_full_prospective": [
            "opponent_strength_last3", "opponent_strength_last5",
            "opponent_strength_trend", "opponent_strength_best_last5",
            "opponent_history_races", "current_field_strength",
            "current_field_best_opponent", "current_field_opponent_count",
        ],
        "opponent_last3_5_trend_prospective": [
            "opponent_strength_last3", "opponent_strength_last5",
            "opponent_strength_trend", "opponent_history_races",
        ],
        "current_field_strength_prospective": field_strength_cols,
    }
    schedule = {item["race_id"]: item for item in races}
    outputs = []
    training_features = {}
    for version, opponent_cols in variants.items():
        selected_features = features + opponent_cols
        model = make_model(selected_features, categorical)
        model.fit(train[selected_features + categorical], train["target_top3"])
        scored = live.copy()
        scored["model_probability_top3"] = model.predict_proba(
            scored[selected_features + categorical]
        )[:, 1]
        scored["model_rank"] = scored.groupby("race_id")["model_probability_top3"].rank(
            method="first", ascending=False
        )
        scored["model_version"] = version
        scored["scheduled_start_utc"] = scored["race_id"].astype(str).map(
            lambda rid: schedule[rid]["scheduled_start_utc"]
        )
        scored["track"] = scored["race_id"].astype(str).map(
            lambda rid: schedule[rid]["track"]
        )
        scored["race_number"] = scored["race_id"].astype(str).map(
            lambda rid: schedule[rid]["race_number"]
        )
        scored["locked_at_utc"] = datetime.now(timezone.utc).isoformat()
        output_cols = [
            "locked_at_utc", "scheduled_start_utc", "race_date", "race_id",
            "track", "race_number", "start_number", "horse_name", "driver_name",
            "trainer_name", "model_probability_top3", "model_rank", "model_version",
        ]
        # Persist an auditable, leak-safe explanation snapshot with every
        # prediction. These features were built using strictly earlier dates.
        explanation_candidates = [
            "prior_starts", "prior_wins", "prior_top3", "prior_win_rate",
            "prior_top3_rate", "days_since_last_start", "last5_prior_places",
            "last3_avg_finish", "last5_avg_finish", "last3_top3_rate",
            "last5_top3_rate", "recent_form_trend", "last5_gallop_rate",
            "last10_gallop_rate", "prior_90d_starts", "prior_90d_win_rate",
            "prior_90d_top3_rate", "prior_365d_starts", "prior_365d_win_rate",
            "prior_365d_top3_rate",
            "driver_prior_starts", "driver_prior_win_rate", "driver_prior_top3_rate",
            "driver_prior_90d_starts", "driver_prior_90d_win_rate",
            "driver_prior_90d_top3_rate", "driver_prior_365d_starts",
            "driver_prior_365d_win_rate", "driver_prior_365d_top3_rate",
            "trainer_prior_starts", "trainer_prior_win_rate", "trainer_prior_top3_rate",
            "trainer_prior_90d_starts", "trainer_prior_90d_win_rate",
            "trainer_prior_90d_top3_rate", "trainer_prior_365d_starts",
            "trainer_prior_365d_win_rate", "trainer_prior_365d_top3_rate",
            "opponent_strength_last3", "opponent_strength_last5",
            "opponent_strength_trend", "opponent_strength_best_last5",
            "opponent_history_races",
        ]
        explanation_cols = [col for col in explanation_candidates if col in scored.columns]
        output_cols.extend(explanation_cols)
        for col in output_cols:
            if col not in scored.columns:
                scored[col] = ""
        outputs.append(scored[output_cols])
        training_features[version] = selected_features + categorical

    output = pd.concat(outputs, ignore_index=True).sort_values(
        ["scheduled_start_utc", "race_id", "model_version", "model_rank"]
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    csv_path = MODEL_DIR / f"prospective_predictions_{target.strftime('%Y%m%d')}_{stamp}.csv"
    json_path = MODEL_DIR / f"prospective_predictions_{target.strftime('%Y%m%d')}_{stamp}.json"
    output.to_csv(csv_path, index=False, encoding="utf-8-sig")

    # Freeze a separate consensus file before the races start. The consensus
    # uses the mean rank and mean top-3 probability across the three models.
    consensus_keys = ["race_id", "start_number"]
    consensus = output.groupby(consensus_keys, dropna=False).agg(
        locked_at_utc=("locked_at_utc", "first"),
        scheduled_start_utc=("scheduled_start_utc", "first"),
        race_date=("race_date", "first"),
        track=("track", "first"),
        race_number=("race_number", "first"),
        horse_name=("horse_name", "first"),
        driver_name=("driver_name", "first"),
        trainer_name=("trainer_name", "first"),
        model_probability_top3=("model_probability_top3", "mean"),
        model_rank=("model_rank", "mean"),
        model_count=("model_version", "nunique"),
    ).reset_index()
    consensus["model_version"] = "consensus_3_models"
    consensus = consensus.sort_values(["race_id", "model_rank", "start_number"])
    consensus["model_rank"] = consensus.groupby("race_id")["model_rank"].rank(
        method="first", ascending=True
    )
    consensus_path = MODEL_DIR / f"prospective_consensus_predictions_{target.strftime('%Y%m%d')}_{stamp}.csv"
    consensus.to_csv(consensus_path, index=False, encoding="utf-8-sig")

    metadata = {
        "target_date": target_date,
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_versions": list(variants.keys()),
        "training_start": train["race_date"].min().date().isoformat(),
        "training_end": train["race_date"].max().date().isoformat(),
        "training_rows": int(len(train)),
        "training_races": int(train["race_id"].nunique()),
        "prediction_races": int(output["race_id"].nunique()),
        "prediction_starts_per_model": int(len(output) // len(variants)),
        "features_by_model": training_features,
        "note": "Prospective research test; four models scored on identical race cards. The current-field-strength variant is experimental and separate from the existing models. No odds or current race outcomes used as model inputs.",
    }
    json_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Träningsperiod: {metadata['training_start']} till {metadata['training_end']}")
    print(f"Träningslopp: {metadata['training_races']} | Träningsstarter: {metadata['training_rows']}")
    print(f"Låsta lopp: {metadata['prediction_races']} | Prognosstarter per modell: {metadata['prediction_starts_per_model']}")
    print("Lopp som fick prognos:")
    for _, row in output.drop_duplicates("race_id").sort_values("scheduled_start_utc").iterrows():
        print(f"  {row['track']} lopp {row['race_number']} – {row['scheduled_start_utc']}")
    print(f"Prognoser: {csv_path}")
    print(f"Konsensusprognos: {consensus_path}")
    print(f"Metadata: {json_path}")
    print("Spara filerna. De skrivs inte över av senare körningar.")
    print("Detta är ett framåttest, inte ett bevis på lönsamhet.")


if __name__ == "__main__":
    main()
