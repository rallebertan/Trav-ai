from datetime import date, datetime
from zoneinfo import ZoneInfo
from pathlib import Path
import subprocess
import sys
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="TRAV-AI",
    page_icon="🏇",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
.block-container {max-width: 1050px; padding-top: 1.4rem; padding-bottom: 3rem;}
div[data-testid="stMetric"] {background:var(--secondary-background-color); border:1px solid rgba(128,128,128,.18); border-radius:14px; padding:12px;}
[data-testid="stDataFrame"] {width:100%;}
@media(max-width:640px) {
 .block-container {padding-left:.7rem; padding-right:.7rem; padding-top:.7rem;}
 h1 {font-size:1.8rem !important;}
 [data-testid="stHorizontalBlock"] {gap:.5rem;}
}
.hero {padding:18px 20px; border-radius:16px; background:var(--secondary-background-color); border:1px solid rgba(128,128,128,.2); margin-bottom:18px;}
.muted {opacity:.68; font-size:.88rem;}
</style>
""", unsafe_allow_html=True)

st.title("🏇 TRAV-AI")
st.markdown('<div class="hero"><div style="font-size:1.15rem;font-weight:700">Dagens trav</div><div class="muted">En samlad prognos. Analysmotor och modellutvärdering arbetar separat i bakgrunden.</div></div>', unsafe_allow_html=True)

# Run the complete live workflow from the main app: fetch upcoming ATG
# cards, rebuild leak-safe historical features, train and freeze predictions.
swedish_today = datetime.now(ZoneInfo("Europe/Stockholm")).date()
analysis_date = st.date_input("Tävlingsdatum för liveanalys", value=swedish_today)
if st.button("🏇 Hämta och analysera dagens trav", type="primary", use_container_width=True):
    command = [
        sys.executable, "lock_live_predictions.py",
        "--date", analysis_date.isoformat(),
    ]
    with st.spinner("Hämtar ATG:s startlistor och bygger dagens AI-prognoser. Detta kan ta några minuter..."):
        try:
            completed = subprocess.run(
                command, capture_output=True, text=True, check=False
            )
            if completed.stdout:
                st.code(completed.stdout[-12000:], language="text")
            if completed.returncode == 0:
                st.success("Analysen är klar. Prognoserna har sparats.")
                st.rerun()
            else:
                st.error("Analysen kunde inte slutföras. Se felmeddelandet nedan.")
                if completed.stderr:
                    st.code(completed.stderr[-12000:], language="text")
        except Exception as exc:
            st.error(f"Kunde inte starta analysen: {type(exc).__name__}: {exc}")

model_files = sorted(
    Path("models").glob("prospective_predictions_*.csv"),
    key=lambda p: p.stat().st_mtime,
    reverse=True,
)
if not model_files:
    st.info("Inga låsta prognoser finns ännu. När analysmotorn har skapat en prognos visas den här.")
    st.caption("Avancerad analys och datakontroll finns i utvecklarvyn: python -m streamlit run admin_app.py")
    st.stop()

latest_by_date = {}
for path in model_files:
    try:
        data = pd.read_csv(path, dtype={"race_id":"string", "start_number":"string"})
        if data.empty or "race_date" not in data:
            continue
        dates = pd.to_datetime(data["race_date"], errors="coerce").dropna()
        if dates.empty:
            continue
        day = dates.dt.strftime("%Y-%m-%d").mode().iloc[0]
        if day not in latest_by_date:
            data["source_file"] = path.name
            latest_by_date[day] = data
    except Exception:
        continue

if not latest_by_date:
    st.warning("Prognosfiler hittades, men ingen kunde läsas.")
    st.stop()

all_predictions = pd.concat(latest_by_date.values(), ignore_index=True)
all_predictions["race_date"] = pd.to_datetime(all_predictions["race_date"], errors="coerce").dt.date
all_predictions["model_rank"] = pd.to_numeric(all_predictions["model_rank"], errors="coerce")
all_predictions["model_probability_top3"] = pd.to_numeric(all_predictions["model_probability_top3"], errors="coerce")

dates = sorted(all_predictions["race_date"].dropna().unique(), reverse=True)

# Overview of the latest prediction date across all tracks and races.
overview_date = dates[0]
overview_day = all_predictions[all_predictions["race_date"].eq(overview_date)].copy()
st.subheader("Dagens samlade tips")
st.caption("AI:ns tre högst rankade hästar i varje lopp. Välj ett lopp längre ned för full ranking och hästanalys.")

overview_rows = []
for (overview_track, overview_race_id), group in overview_day.groupby(["track", "race_id"], sort=False):
    overview_source = str(group["source_file"].iloc[0])
    consensus_name = overview_source.replace("prospective_predictions_", "prospective_consensus_predictions_", 1)
    consensus_path = Path("models") / consensus_name
    if not consensus_path.exists():
        continue
    try:
        consensus_rows = pd.read_csv(consensus_path, dtype={"race_id": "string", "start_number": "string"})
        consensus_rows = consensus_rows[consensus_rows["race_id"].astype(str).eq(str(overview_race_id))].copy()
        if consensus_rows.empty:
            continue
        consensus_rows["model_rank"] = pd.to_numeric(consensus_rows["model_rank"], errors="coerce")
        consensus_rows = consensus_rows.sort_values("model_rank").head(3)
        picks = []
        for _, pick in consensus_rows.iterrows():
            picks.append("{} (nr {})".format(pick.get("horse_name", "Okänd häst"), pick.get("start_number", "—")))
        overview_rows.append({
            "Bana": overview_track,
            "Lopp": "Lopp {}".format(group["race_number"].iloc[0]),
            "AI:ns topp 3": " · ".join(picks),
        })
    except Exception:
        continue

if overview_rows:
    overview_table = pd.DataFrame(overview_rows)
    overview_table["_race_order"] = pd.to_numeric(overview_table["Lopp"].str.replace("Lopp ", "", regex=False), errors="coerce")
    overview_table = overview_table.sort_values(["Bana", "_race_order"]).drop(columns=["_race_order"])
    st.dataframe(overview_table, use_container_width=True, hide_index=True)
else:
    st.info("Ingen separat konsensusöversikt hittades för prognosdatumet ännu.")

chosen_date = st.selectbox("Tävlingsdatum", dates, index=0, format_func=lambda d: d.strftime("%A %d %B %Y"))
day = all_predictions[all_predictions["race_date"].eq(chosen_date)].copy()
tracks = sorted(day["track"].dropna().astype(str).unique())
if not tracks:
    st.warning("Inga banor finns i prognosen för valt datum.")
    st.stop()
track = st.selectbox("Bana", tracks)
track_data = day[day["track"].astype(str).eq(track)].copy()
races = track_data[["race_id","race_number"]].drop_duplicates().sort_values("race_number")
race_ids = races["race_id"].astype(str).tolist()
race_labels = {str(row.race_id): f"Lopp {row.race_number}" for row in races.itertuples()}
selected_id = st.selectbox("Välj lopp", race_ids, format_func=lambda rid: race_labels.get(str(rid), str(rid)))
race = track_data[track_data["race_id"].astype(str).eq(str(selected_id))].copy()
source_file = str(race["source_file"].iloc[0])
frozen_name = source_file.replace("prospective_predictions_", "prospective_consensus_predictions_", 1)
frozen_path = Path("models") / frozen_name

frozen = pd.DataFrame()
if frozen_path.exists():
    try:
        frozen = pd.read_csv(frozen_path, dtype={"race_id":"string", "start_number":"string"})
        frozen = frozen[frozen["race_id"].astype(str).eq(str(selected_id))].copy()
    except Exception as exc:
        st.error(f"Kunde inte läsa den frysta prognosen: {exc}")

if frozen.empty:
    # Graceful fallback for older runs: calculate consensus from the three
    # individual model rankings without modifying the source prediction file.
    ranks = race.pivot_table(index=["start_number","horse_name"], columns="model_version", values="model_rank", aggfunc="min")
    frozen = ranks.mean(axis=1).rename("model_rank").reset_index()
    frozen["model_probability_top3"] = pd.NA
    frozen["model_count"] = ranks.notna().sum(axis=1).values
    frozen["locked_at_utc"] = race["locked_at_utc"].iloc[0] if "locked_at_utc" in race else ""
    frozen["fallback_consensus"] = True
else:
    frozen["fallback_consensus"] = False

frozen["model_rank"] = pd.to_numeric(frozen["model_rank"], errors="coerce")
frozen["model_probability_top3"] = pd.to_numeric(frozen.get("model_probability_top3"), errors="coerce")
if "model_count" not in frozen:
    frozen["model_count"] = 3
frozen["model_count"] = pd.to_numeric(frozen["model_count"], errors="coerce").fillna(3).astype(int)
frozen = frozen.sort_values(["model_rank","start_number"] if "start_number" in frozen else ["model_rank"]).reset_index(drop=True)
frozen["Rank"] = range(1, len(frozen)+1)

first_locked = frozen["locked_at_utc"].iloc[0] if "locked_at_utc" in frozen and not frozen.empty else "—"
m1,m2,m3 = st.columns(3)
m1.metric("Lopp", race_labels.get(str(selected_id), "Valt lopp"))
m2.metric("Analyserade hästar", len(frozen))
m3.metric("Modeller", int(frozen["model_count"].max()) if not frozen.empty else 0)

st.subheader("AI:ns ranking")
st.caption("Rangordning efter sammanvägd modellbedömning. Topp 3-sannolikheten avser placering bland de tre främsta – inte vinst.")
display = pd.DataFrame()
display["Rank"] = frozen["Rank"]
if "start_number" in frozen: display["Startnr"] = frozen["start_number"]
if "horse_name" in frozen: display["Häst"] = frozen["horse_name"]
if "driver_name" in frozen: display["Kusk"] = frozen["driver_name"]
if "model_probability_top3" in frozen:
    display["Topp 3"] = frozen["model_probability_top3"].map(lambda v: f"{v:.1%}" if pd.notna(v) else "—")
st.dataframe(display, use_container_width=True, hide_index=True)

st.subheader("Hästanalys")
horse_options = frozen["start_number"].astype(str).tolist() if "start_number" in frozen else []
horse_labels = {}
for _, horse_row in frozen.iterrows():
    horse_no = str(horse_row.get("start_number", ""))
    horse_name = str(horse_row.get("horse_name", "Okänd häst"))
    horse_labels[horse_no] = f"{horse_no} – {horse_name}"
if horse_options:
    selected_horse_no = st.selectbox(
        "Välj häst för fördjupad analys",
        horse_options,
        format_func=lambda value: horse_labels.get(str(value), str(value)),
        key=f"horse_detail_{selected_id}",
    )
    horse = frozen[frozen["start_number"].astype(str).eq(str(selected_horse_no))].iloc[0]
    horse_name = str(horse.get("horse_name", "Okänd häst"))
    horse_rank = int(horse["Rank"])
    probability = horse.get("model_probability_top3")
    detail_a, detail_b, detail_c = st.columns(3)
    detail_a.metric("Konsensusrank", horse_rank)
    detail_b.metric("Topp 3-sannolikhet", f"{probability:.1%}" if pd.notna(probability) else "—")
    detail_c.metric("Modeller", int(horse.get("model_count", 0)))
    st.markdown(f"**{horse_name}**")
    if pd.notna(horse.get("driver_name")):
        st.write(f"Kusk: {horse.get('driver_name')}")
    if pd.notna(horse.get("trainer_name")):
        st.write(f"Tränare: {horse.get('trainer_name')}")

    individual = race[race["start_number"].astype(str).eq(str(selected_horse_no))].copy()
    if not individual.empty:
        individual["model_rank"] = pd.to_numeric(individual["model_rank"], errors="coerce")
        individual["model_probability_top3"] = pd.to_numeric(individual["model_probability_top3"], errors="coerce")
        individual = individual.sort_values("model_rank")
        model_names = {
            "trainer_driver_context_plus_10_relative_ranks": "Kusk- och tränarmodellen",
            "opponent_full_prospective": "Motståndarmodellen",
            "opponent_last3_5_trend_prospective": "Form- och trendmodellen",
            "current_field_strength_prospective": "Fältstyrkemodellen",
        }
        individual["model_label"] = individual["model_version"].map(
            lambda value: model_names.get(str(value), str(value))
        )
        individual_display = individual[["model_label", "model_rank", "model_probability_top3"]].rename(
            columns={
                "model_label": "Analysmodell",
                "model_rank": "Modellrank",
                "model_probability_top3": "Topp 3-sannolikhet",
            }
        )
        individual_display["Topp 3-sannolikhet"] = individual_display["Topp 3-sannolikhet"].map(
            lambda value: f"{value:.1%}" if pd.notna(value) else "—"
        )
        individual_display["Modellrank"] = individual_display["Modellrank"].map(
            lambda value: f"{value:.1f}" if pd.notna(value) else "—"
        )
        st.caption("Så här bedömde de separata modellerna hästen:")
        st.dataframe(individual_display, use_container_width=True, hide_index=True)
        valid_ranks = individual["model_rank"].dropna()
        valid_probabilities = individual["model_probability_top3"].dropna()
        if len(valid_ranks) >= 2:
            spread = float(valid_ranks.max() - valid_ranks.min())
            if spread >= 4:
                st.warning(f"Modellerna är tydligt oense om hästen (rankningsspridning {spread:.1f}).")
            elif spread <= 1:
                st.success("Modellerna är relativt överens om hästens ranking.")
            else:
                st.info(f"Viss skillnad mellan modellerna (rankningsspridning {spread:.1f}).")

            best_rank = int(valid_ranks.min())
            worst_rank = int(valid_ranks.max())
            st.markdown("**Vad ligger bakom rankingen?**")
            if best_rank == worst_rank:
                st.write(f"Alla tillgängliga modeller placerar hästen på rank {best_rank}. Det ger en samstämmig bedömning.")
            else:
                st.write(f"Modellerna placerar hästen mellan rank {best_rank} och {worst_rank}. Konsensusrankingen sammanväger dessa placeringar.")
            if len(valid_probabilities) >= 2:
                low_probability = float(valid_probabilities.min())
                high_probability = float(valid_probabilities.max())
                st.write(
                    f"Modellernas topp 3-bedömningar ligger mellan {low_probability:.1%} och {high_probability:.1%}. "
                    "Detta är modellernas uppskattningar av topp 3-placering, inte vinstchans."
                )
            if spread >= 4:
                st.write("Osäkerhetssignal: den stora skillnaden mellan modellernas ranking gör hästen mer svårbedömd.")
            else:
                st.write("Samstämmighetssignal: modellernas ranking ligger relativt nära varandra.")
        # Explain only from feature values saved in the immutable prediction
        # file. Missing values are omitted; no narrative is inferred from rank.
        feature_row = individual.iloc[0]
        st.markdown("**Historiska faktorer bakom bedömningen**")
        evidence = []

        def number_value(column):
            value = pd.to_numeric(pd.Series([feature_row.get(column)]), errors="coerce").iloc[0]
            return float(value) if pd.notna(value) else None

        def pct_text(column):
            value = number_value(column)
            return f"{value:.0%}" if value is not None else None

        starts = number_value("prior_starts")
        if starts is not None:
            wins = number_value("prior_wins")
            top3_rate = pct_text("prior_top3_rate")
            evidence.append(
                f"Hästens historik: {int(starts)} tidigare starter"
                + (f", {int(wins)} segrar" if wins is not None else "")
                + (f", {top3_rate} topp 3" if top3_rate is not None else "")
                + "."
            )
        last5 = feature_row.get("last5_prior_places")
        if isinstance(last5, str) and last5.strip():
            evidence.append(f"Senaste upp till fem registrerade placeringar: {last5.replace('|', ', ')}.")
        avg3 = number_value("last3_avg_finish")
        avg5 = number_value("last5_avg_finish")
        if avg3 is not None or avg5 is not None:
            parts = []
            if avg3 is not None: parts.append(f"snittplacering senaste 3: {avg3:.1f}")
            if avg5 is not None: parts.append(f"senaste 5: {avg5:.1f}")
            evidence.append("Form: " + "; ".join(parts) + " (lägre placeringstal är bättre).")
        trend = number_value("recent_form_trend")
        if trend is not None:
            if trend > 0:
                evidence.append(f"Formtrend: positiv ({trend:.1f} placeringars förbättring enligt jämförelsen mellan föregående och senaste starter).")
            elif trend < 0:
                evidence.append(f"Formtrend: negativ ({abs(trend):.1f} placeringars försämring enligt samma jämförelse).")
            else:
                evidence.append("Formtrend: oförändrad enligt jämförelsen mellan tidigare och senaste starter.")
        days_rest = number_value("days_since_last_start")
        if days_rest is not None:
            evidence.append(f"Vila sedan senaste start: {int(days_rest)} dagar.")

        def sample_quality(count):
            if count is None or count < 10:
                return "⚪ För litet underlag"
            if count < 30:
                return "🟡 Begränsat underlag"
            if count < 100:
                return "🟠 Måttligt underlag"
            return "🟢 Större underlag"

        if starts is not None:
            evidence.append(
                f"**Hästens statistikunderlag:** {sample_quality(starts)} "
                f"({int(starts)} starter). Procentsatserna för hästen ska tolkas försiktigt."
            )

        for prefix, label in (("driver_prior", "Kusk"), ("trainer_prior", "Tränare")):
            count = number_value(f"{prefix}_starts")
            win_rate = pct_text(f"{prefix}_win_rate")
            top_rate = pct_text(f"{prefix}_top3_rate")
            if count is not None:
                evidence.append(
                    f"**{label}:** {int(count)} tidigare starter"
                    + (f", segerandel {win_rate}" if win_rate is not None else "")
                    + (f", topp 3-andel {top_rate}" if top_rate is not None else "")
                    + f". {sample_quality(count)}."
                )
        opponent = number_value("opponent_strength_last5")
        if opponent is not None:
            evidence.append(f"Motstånd i hästens fem senaste lopp: styrkeindex {opponent:.3f} (modellens historiska mått).")
        if evidence:
            for item in evidence:
                st.write(f"- {item}")
        else:
            st.info(
                "Den här prognosfilen saknar sparade historiska förklaringsfaktorer. "
                "Nya prognoskörningar sparar dessa från och med nästa låsning."
            )
        st.caption(
            "Underlagsnivåerna är enkla riktmärken baserade på antal tidigare starter: "
            "under 10 = för litet, 10–29 = begränsat, 30–99 = måttligt, 100 eller fler = större. "
            "Detta mäter datamängd, inte statistisk säkerhet eller garanti för framtida resultat. "
            "Faktorerna är historiska och beräknade före tävlingsdagen."
        )
    else:
        st.info("Individuella modellrader saknas för den här hästen i prognosfilen.")
    st.caption("Analysen visar modellernas ranking och topp 3-bedömning. Den är inte en garanti eller spelrekommendation.")

top = frozen.head(3)
st.subheader("Gemensam topp 3")
for row in top.itertuples():
    probability = getattr(row, "model_probability_top3", None)
    probability_text = f" · topp 3: {probability:.1%}" if pd.notna(probability) else ""
    st.markdown(f"**{int(row.Rank)}. {getattr(row, 'horse_name', 'Okänd häst')}**{probability_text}")

# Attach results only from the exact frozen prediction file and race.
results_path = Path("models/prospective_runner_results.csv")
if results_path.exists() and "start_number" in frozen:
    try:
        results = pd.read_csv(results_path, dtype={"race_id":"string","start_number":"string","source_file":"string"})
        if {"race_id","start_number","source_file"}.issubset(results.columns):
            results = results[
                results["race_id"].astype(str).eq(str(selected_id))
                & results["source_file"].astype(str).eq(frozen_name)
            ].copy()
            if not results.empty:
                results = results.drop_duplicates(["race_id","start_number"])
                frozen = frozen.merge(results, on=["race_id","start_number"], how="left", suffixes=("","_result"))
                if "finish_position" in frozen:
                    frozen["Utfall"] = frozen.apply(
                        lambda r: "Vinnare" if bool(r.get("is_winner", False)) else
                        "Topp 3" if bool(r.get("is_top3", False)) else
                        (f"Plats {int(r['finish_position'])}" if pd.notna(r.get("finish_position")) else "Ej rättat"),
                        axis=1,
                    )
                    outcome = frozen[["Rank","horse_name","finish_position","Utfall"]].rename(
                        columns={"horse_name":"Häst","finish_position":"Placering"}
                    )
                    st.subheader("Resultat")
                    st.dataframe(outcome, use_container_width=True, hide_index=True)
    except Exception as exc:
        st.caption(f"Resultatet kunde inte läsas ännu: {exc}")

if frozen.get("fallback_consensus", pd.Series([False])).any():
    st.info("Visar beräknad konsensus eftersom separat fryst konsensusfil saknas för den här körningen.")

st.caption(f"Prognos låst: {first_locked} · Källa: {frozen_name if frozen_path.exists() else source_file}")
st.divider()
with st.expander("Om TRAV-AI"):
    st.write("TRAV-AI visar låsta förhandsprognoser. Datainsamling, modelljämförelser, kvalitetskontroll och historisk utvärdering finns i utvecklarvyn.")
    st.code("python -m streamlit run admin_app.py", language="bash")
    st.caption("Forskningsverktyg – inte säkra spelrekommendationer. Kontrollera alltid aktuell startlista och strykningar.")
