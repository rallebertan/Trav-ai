"""Build a readable performance report from prospective race history.

Run after evaluate_prospective_predictions.py:
    python prospective_performance_report.py

Reads models/prospective_history.csv and writes:
    models/prospective_performance_report.md
    models/prospective_by_day.csv
    models/prospective_by_track.csv
    models/prospective_by_model.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

HISTORY = Path("models/prospective_history.csv")
OUT = Path("models")


def summarize(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    rows = []
    for group_key, group in frame.groupby(keys, dropna=False):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        known = group[group["winner_known"].eq(1)]
        picks = int(known["top3_picks"].sum())
        hits = int(known["top3_hits"].sum())
        rows.append({
            **dict(zip(keys, group_key)),
            "races_with_winner": int(len(known)),
            "settled_starters": int(group["settled_starters"].sum()),
            "top3_picks": picks,
            "top3_hits": hits,
            "top3_precision": hits / picks if picks else None,
            "winner_in_top3": known["winner_in_top3"].mean() if len(known) else None,
            "winner_top1": known["winner_top1"].mean() if len(known) else None,
        })
    return pd.DataFrame(rows)


def pct(value) -> str:
    return "—" if pd.isna(value) else f"{value:.1%}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Skapa prestationsrapport från TRAV-AI:s framåttest.")
    parser.add_argument("--history", default=str(HISTORY))
    args = parser.parse_args()
    path = Path(args.history)
    if not path.exists():
        raise SystemExit(f"Saknar historikfil: {path}. Kör först evaluate_prospective_predictions.py.")

    df = pd.read_csv(path)
    required = {"race_date", "race_id", "track", "model_version", "settled_starters",
                "top3_picks", "top3_hits", "winner_in_top3", "winner_top1", "winner_known"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"Historikfilen saknar kolumner: {', '.join(sorted(missing))}")

    for col in ["settled_starters", "top3_picks", "top3_hits", "winner_in_top3", "winner_top1", "winner_known"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    df["race_date"] = pd.to_datetime(df["race_date"], errors="coerce")
    df = df.dropna(subset=["race_date", "race_id"]).drop_duplicates(
        subset=["model_version", "source_file", "race_id"], keep="last"
    )
    if df.empty:
        raise SystemExit("Historikfilen innehåller inga giltiga lopp.")

    by_day = summarize(df, ["race_date"])
    by_track = summarize(df, ["track"])
    by_model = summarize(df, ["model_version"])
    by_day.to_csv(OUT / "prospective_by_day.csv", index=False, encoding="utf-8-sig")
    by_track.to_csv(OUT / "prospective_by_track.csv", index=False, encoding="utf-8-sig")
    by_model.to_csv(OUT / "prospective_by_model.csv", index=False, encoding="utf-8-sig")

    known = df[df["winner_known"].eq(1)]
    races = len(known)
    picks = int(known["top3_picks"].sum())
    hits = int(known["top3_hits"].sum())
    total_starters = int(df["settled_starters"].sum())
    lines = [
        "# TRAV-AI – prestationsrapport",
        "",
        f"Senast uppdaterad: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "## Sammanfattning",
        "",
        f"- Lopp med identifierad vinnare: **{races}**",
        f"- Rättade starter (exklusive strukna enligt loppstatistiken): **{total_starters}**",
        f"- Topp 3-träffar: **{hits}/{picks} ({pct(hits / picks if picks else None)})**",
        f"- Vinnaren i modellens topp 3: **{pct(known['winner_in_top3'].mean() if races else None)}**",
        f"- Vinnaren rankad etta: **{pct(known['winner_top1'].mean() if races else None)}**",
        "",
        "> Resultaten är prospektiva träffmått, inte lönsamhet. ROI beräknas inte eftersom verifierade odds före start saknas. Små urval ger mycket osäkra procentsatser.",
        "",
        "## Utveckling per tävlingsdag",
        "",
        "| Datum | Lopp | Starter | Topp 3-träff | Vinnare i topp 3 | Vinnare rankad etta |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _, row in by_day.sort_values("race_date").iterrows():
        lines.append(f"| {pd.Timestamp(row['race_date']).date()} | {int(row['races_with_winner'])} | {int(row['settled_starters'])} | {int(row['top3_hits'])}/{int(row['top3_picks'])} ({pct(row['top3_precision'])}) | {pct(row['winner_in_top3'])} | {pct(row['winner_top1'])} |")

    lines += [
        "",
        "## Resultat per bana",
        "",
        "| Bana | Lopp | Starter | Topp 3-träff | Vinnare i topp 3 | Vinnare rankad etta |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _, row in by_track.sort_values("track").iterrows():
        lines.append(f"| {row['track']} | {int(row['races_with_winner'])} | {int(row['settled_starters'])} | {int(row['top3_hits'])}/{int(row['top3_picks'])} ({pct(row['top3_precision'])}) | {pct(row['winner_in_top3'])} | {pct(row['winner_top1'])} |")

    lines += [
        "",
        "## Resultat per modellversion",
        "",
        "| Modellversion | Lopp | Starter | Topp 3-träff | Vinnare i topp 3 | Vinnare rankad etta |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _, row in by_model.sort_values("model_version").iterrows():
        lines.append(f"| {row['model_version']} | {int(row['races_with_winner'])} | {int(row['settled_starters'])} | {int(row['top3_hits'])}/{int(row['top3_picks'])} ({pct(row['top3_precision'])}) | {pct(row['winner_in_top3'])} | {pct(row['winner_top1'])} |")

    lines += [
        "",
        "## Tolkning",
        "",
        "- Jämför modellversioner på samma tävlingsdagar och lopp när det är möjligt.",
        "- Byt inte aktiv modell utifrån ett litet antal lopp; samla ett större prospektivt underlag.",
        "- Topp 3-sannolikheter ska inte tolkas som vinstsannolikheter.",
        "",
        "Rapporten bygger enbart på den lokala historikfilen. Kör rättningen igen efter att nya officiella resultat har importerats.",
    ]
    report_path = OUT / "prospective_performance_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("=== TRAV-AI: PRESTATIONSRAPPORT ===")
    print(f"Lopp med vinnare: {races}")
    print(f"Topp 3-träff: {hits}/{picks} = {pct(hits / picks if picks else None)}")
    print(f"Vinnaren i topp 3: {pct(known['winner_in_top3'].mean() if races else None)}")
    print(f"Vinnaren rankad etta: {pct(known['winner_top1'].mean() if races else None)}")
    print(f"Rapport: {report_path}")
    print("CSV: models/prospective_by_day.csv, models/prospective_by_track.csv, models/prospective_by_model.csv")


if __name__ == "__main__":
    main()
