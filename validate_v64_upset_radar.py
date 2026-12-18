"""Chronological holdout validation for the V64 upset-radar pilot.

The candidate rule is frozen to the existing pilot flag:
  V64 share <= 10%, AI mean rank <= 4, and at least one model top 3.

Dates are sorted and split chronologically (first 70% / final 30%).
Only settled starters are used for hit rates. No model is retrained here.
This validates the fixed historical selection rule; it does not calculate ROI.
"""
from pathlib import Path

import pandas as pd

SOURCE = Path("models/v64_upset_radar_pilot.csv")
OUT = Path("models/v64_upset_radar_chronological_validation.csv")
SETTLED_STATUSES = {"placerad", "opplacerad", "galopp", "diskvalificerad"}


def metrics(frame: pd.DataFrame, label: str, period: str) -> dict:
    settled = frame[frame["finish_position_num"].notna()].copy()
    n = len(settled)
    wins = int(settled["finish_position_num"].eq(1).sum())
    top3 = int(settled["finish_position_num"].between(1, 3).sum())
    return {
        "period": period,
        "group": label,
        "starters_total": len(frame),
        "starters_settled": n,
        "winners": wins,
        "top3": top3,
        "win_rate_pct": round(100 * wins / n, 2) if n else None,
        "top3_rate_pct": round(100 * top3 / n, 2) if n else None,
    }


def main() -> None:
    if not SOURCE.exists():
        raise SystemExit(f"Saknar {SOURCE}. Kör först python test_v64_upset_radar.py")

    df = pd.read_csv(SOURCE)
    required = {
        "race_date", "race_id", "finish_position", "v64_share_pct",
        "upset_candidate", "ai_mean_rank", "ai_top3_votes",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise SystemExit(f"CSV saknar kolumner: {', '.join(missing)}")

    df["race_date"] = pd.to_datetime(df["race_date"], errors="coerce")
    df["finish_position_num"] = pd.to_numeric(df["finish_position"], errors="coerce")
    df["v64_share_pct"] = pd.to_numeric(df["v64_share_pct"], errors="coerce")
    df["ai_mean_rank"] = pd.to_numeric(df["ai_mean_rank"], errors="coerce")
    df["ai_top3_votes"] = pd.to_numeric(df["ai_top3_votes"], errors="coerce")
    df["upset_candidate"] = df["upset_candidate"].astype(str).str.lower().isin(
        {"true", "1", "yes"}
    )

    # Keep only rows with a valid race date and verified market share.
    df = df[df["race_date"].notna() & df["v64_share_pct"].between(0, 100)].copy()
    dates = sorted(df["race_date"].dt.normalize().unique())
    if len(dates) < 5:
        raise SystemExit(f"För få tävlingsdagar för kronologisk delning: {len(dates)}")

    cut = int(len(dates) * 0.70)
    cut = min(max(cut, 1), len(dates) - 1)
    development_dates = set(dates[:cut])
    holdout_dates = set(dates[cut:])

    df["period"] = df["race_date"].dt.normalize().map(
        lambda d: "Utveckling 70%" if d in development_dates else "Test 30%"
    )

    print("=== SKRÄLLRADAR – KRONOLOGISKT BLINDTEST ===")
    print(f"Unika tävlingsdagar: {len(dates)}")
    print(f"Utvecklingsperiod: {len(development_dates)} dagar | {dates[0].date()} till {dates[cut-1].date()}")
    print(f"Blind testperiod: {len(holdout_dates)} dagar | {dates[cut].date()} till {dates[-1].date()}")
    print("Regeln är låst: marknadsandel <=10%, AI-medelrank <=4, minst en modell topp 3.")
    print("Endast avgjorda starter räknas i träffprocenten.")

    rows = []
    for period in ["Utveckling 70%", "Test 30%"]:
        part = df[df.period.eq(period)].copy()
        settled = part[part.finish_position_num.notna()]
        candidate = part[part.upset_candidate]
        low_share = part[part.v64_share_pct.le(10)]
        all_rows = [
            metrics(part, "Alla hästar", period),
            metrics(low_share, "Alla med <=10% marknadsandel", period),
            metrics(candidate, "Skrällradarns kandidater", period),
        ]
        rows.extend(all_rows)
        print(f"\n--- {period} ---")
        print(pd.DataFrame(all_rows).drop(columns="period").to_string(index=False))
        print(
            f"Avgjorda: {len(settled)}/{len(part)} | "
            f"Kandidater avgjorda: {candidate.finish_position_num.notna().sum()}/{len(candidate)}"
        )

    result = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT, index=False)
    print(f"\nResultat sparat: {OUT}")
    print("Tolkning: testperioden är den viktiga kontrollen. Träffprocent är inte ROI.")
    print("OBS: Detta är en kronologisk historikdelning av sparade retrospektiva rankningar, inte live-förhandsprognoser.")


if __name__ == "__main__":
    main()
