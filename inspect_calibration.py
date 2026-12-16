"""Print and summarize the baseline probability calibration table."""
from pathlib import Path
import pandas as pd

path = Path("models/baseline_calibration.csv")
if not path.exists():
    raise SystemExit("Saknar models/baseline_calibration.csv. Kör först python train_baseline_model.py")

df = pd.read_csv(path)
df = df[df["runners"] > 0].copy()
if df.empty:
    raise SystemExit("Kalibreringstabellen innehåller inga prognoser.")

df["gap"] = (df["mean_predicted"] - df["actual_top3_rate"]).abs()
total = int(df["runners"].sum())
ece = float((df["gap"] * df["runners"]).sum() / total)

print("=== TRAV-AI: KALIBRERING ===")
print(f"Antal teststarter: {total}")
print(f"Viktat genomsnittligt kalibreringsfel: {ece:.4f}")
print()
print("Intervall       Starter   Snittprognos   Faktisk topp-3")
for _, row in df.iterrows():
    interval = str(row["probability_bin"])
    print(f"{interval:14} {int(row['runners']):7d}   "
          f"{row['mean_predicted']:12.3f}   {row['actual_top3_rate']:14.3f}")
print()
print("Tolka varje rad som prognos jämfört med faktiskt utfall.")
print("Små grupper ger osäkrare jämförelser; detta är en kontroll, inte ett slutbetyg.")
