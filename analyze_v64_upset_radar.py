"""Analyze the saved V64 upset-radar pilot without retraining models.

Run after test_v64_upset_radar.py:
    python analyze_v64_upset_radar.py

Reads models/v64_upset_radar_pilot.csv and reports settled-only hit rates
for candidate groups. This is retrospective selection analysis, not ROI.
"""
from pathlib import Path

import pandas as pd

SOURCE = Path("models/v64_upset_radar_pilot.csv")
OUT = Path("models/v64_upset_radar_breakdown.csv")


def summarize(df: pd.DataFrame, label: str) -> dict:
    settled = df[df["finish_position_num"].notna()].copy()
    n = len(settled)
    wins = int(settled["finish_position_num"].eq(1).sum())
    top3 = int(settled["finish_position_num"].between(1, 3).sum())
    return {
        "group": label,
        "starters_settled": n,
        "winners": wins,
        "top3": top3,
        "win_rate_pct": round(100 * wins / n, 2) if n else None,
        "top3_rate_pct": round(100 * top3 / n, 2) if n else None,
    }


def print_table(rows: list[dict], title: str) -> None:
    print(f"\n=== {title} ===")
    frame = pd.DataFrame(rows)
    if frame.empty:
        print("Inga rader.")
    else:
        print(frame.to_string(index=False))


def main() -> None:
    if not SOURCE.exists():
        raise SystemExit(f"Saknar {SOURCE}. Kör först python test_v64_upset_radar.py")

    df = pd.read_csv(SOURCE)
    required = {
        "upset_candidate", "finish_position", "ai_mean_rank",
        "ai_top3_votes", "v64_share_pct", "rank_advantage",
        "race_id", "horse_name", "start_number", "track", "race_date",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise SystemExit(f"CSV saknar kolumner: {', '.join(missing)}")

    df["finish_position_num"] = pd.to_numeric(df["finish_position"], errors="coerce")
    for col in ["ai_mean_rank", "ai_top3_votes", "v64_share_pct", "rank_advantage"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["upset_candidate"] = df["upset_candidate"].astype(str).str.lower().isin(
        {"true", "1", "yes"}
    )

    candidates = df[df["upset_candidate"]].copy()
    settled = df[df["finish_position_num"].notna()].copy()
    settled_candidates = candidates[candidates["finish_position_num"].notna()].copy()

    print("=== SKRÄLLRADAR – FÖRDJUPAD TRÄFFANALYS ===")
    print(f"Totalt antal starter: {len(df)}")
    print(f"Avgjorda starter: {len(settled)}")
    print(f"Kandidater totalt: {len(candidates)}")
    print(f"Avgjorda kandidater: {len(settled_candidates)}")
    print(f"Ej avgjorda kandidater exkluderade från träffprocent: {len(candidates) - len(settled_candidates)}")

    overall = [
        summarize(settled, "Alla avgjorda hästar"),
        summarize(settled[settled.v64_share_pct.le(10)], "Alla avgjorda med <=10% V64-andel"),
        summarize(settled_candidates, "Skrällradarns kandidater"),
    ]
    print_table(overall, "Jämförelse – avgjorda starter")

    breakdowns = []
    for votes in sorted(candidates.ai_top3_votes.dropna().unique()):
        group = settled_candidates[settled_candidates.ai_top3_votes.eq(votes)]
        breakdowns.append(summarize(group, f"{int(votes)} modellröster topp 3"))
    print_table(breakdowns, "Träff per antal modellröster")

    rank_rows = []
    bins = [(0, 2, "AI-medelrank <=2"), (2, 3, "AI-medelrank >2–3"),
            (3, 4, "AI-medelrank >3–4")]
    for low, high, label in bins:
        if low == 0:
            group = settled_candidates[settled_candidates.ai_mean_rank.le(high)]
        else:
            group = settled_candidates[
                settled_candidates.ai_mean_rank.gt(low)
                & settled_candidates.ai_mean_rank.le(high)
            ]
        rank_rows.append(summarize(group, label))
    print_table(rank_rows, "Träff per AI-rank")

    share_rows = []
    for low, high, label in [(0, 2, "V64-andel 0–2%"),
                             (2, 5, ">2–5%"),
                             (5, 10.000001, ">5–10%")]:
        group = settled_candidates[
            settled_candidates.v64_share_pct.gt(low)
            & settled_candidates.v64_share_pct.le(high)
        ]
        share_rows.append(summarize(group, label))
    print_table(share_rows, "Träff per marknadsandel")

    # Highest disagreement first, then strongest AI consensus.
    sort_cols = ["rank_advantage", "ai_top3_votes", "ai_mean_rank"]
    best = settled_candidates.sort_values(
        sort_cols, ascending=[False, False, True]
    ).head(20)
    display_cols = [
        "race_date", "track", "race_number", "start_number", "horse_name",
        "v64_share_pct", "market_rank", "ai_mean_rank", "ai_top3_votes",
        "rank_advantage", "finish_position_num",
    ]
    display_cols = [c for c in display_cols if c in best.columns]
    print("\n=== 20 starkaste marknad/AI-avvikelser bland kandidater ===")
    print(best[display_cols].to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    summary = []
    summary.extend(overall)
    summary.extend(breakdowns)
    summary.extend(rank_rows)
    summary.extend(share_rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary).to_csv(OUT, index=False)
    print(f"\nSammanställning sparad: {OUT}")
    print("OBS: Träffprocent är inte spelvinst eller ROI. Testet är retrospektivt.")


if __name__ == "__main__":
    main()
