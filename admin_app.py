from datetime import date, datetime
from zoneinfo import ZoneInfo
from pathlib import Path
import pandas as pd
import streamlit as st
import altair as alt
from trav_ai.atg import AtgClient, find_games, find_race_ids
from trav_ai.storage import connect, save_snapshot, save_meeting, save_race

st.set_page_config(
    page_title="Trav-AI",
    page_icon="🏇",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Mobile-first presentation: compact spacing, readable cards, horizontally
# scrollable navigation tabs, and controls that fit narrow screens.
st.markdown("""
<style>
    .block-container {
        max-width: 1180px;
        padding-top: 1.1rem;
        padding-bottom: 4rem;
        padding-left: clamp(0.8rem, 3vw, 2rem);
        padding-right: clamp(0.8rem, 3vw, 2rem);
    }
    [data-testid="stMetric"] {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, .18);
        border-radius: 12px;
        padding: .8rem;
    }
    [data-testid="stTabs"] [role="tablist"] {
        gap: .35rem;
        overflow-x: auto;
        flex-wrap: nowrap;
        scrollbar-width: thin;
    }
    [data-testid="stTabs"] button[role="tab"] {
        white-space: nowrap;
        min-width: max-content;
        padding-left: .85rem;
        padding-right: .85rem;
    }
    [data-testid="stDataFrame"], [data-testid="stTable"] {
        max-width: 100%;
        overflow-x: auto;
    }
    @media (max-width: 640px) {
        .block-container {
            padding-top: .6rem;
            padding-left: .65rem;
            padding-right: .65rem;
        }
        h1 { font-size: 1.65rem !important; }
        h2 { font-size: 1.3rem !important; }
        [data-testid="stMetric"] { padding: .55rem; }
        [data-testid="stMetricValue"] { font-size: 1.35rem; }
        [data-testid="stHorizontalBlock"] {
            gap: .45rem;
            flex-wrap: wrap;
        }
        [data-testid="stHorizontalBlock"] > [data-testid="column"] {
            flex: 1 1 calc(50% - .45rem) !important;
            min-width: calc(50% - .45rem) !important;
        }
        [data-testid="stSidebar"] {
            min-width: min(86vw, 340px);
        }
        .stButton button, .stDownloadButton button {
            min-height: 2.8rem;
        }
    }
</style>
""", unsafe_allow_html=True)

st.title("🏇 Trav-AI")
st.caption("Din personliga travanalys – samma verktyg på dator, surfplatta och mobil.")
st.markdown(
    '<div style="border:1px solid rgba(128,128,128,.22);border-radius:14px;padding:16px 18px;margin:8px 0 18px 0;background:var(--secondary-background-color)"><div style="font-size:1.05rem;font-weight:650">Din travcentral</div><div style="opacity:.78;font-size:.92rem;margin-top:4px">Samla startlistor, följ modellernas prognoser och mät resultaten över tid.</div></div>',
    unsafe_allow_html=True,
)
conn = connect(); client = AtgClient()
with st.sidebar:
    st.header("Datainsamling")
    game_type = st.selectbox("Spelform", ["V75", "V85"])
    stockholm_today = datetime.now(ZoneInfo("Europe/Stockholm")).date()
    selected_date = st.date_input("Tävlingsdatum", value=stockholm_today)

    # Live import: calendar/day contains all meetings, including ordinary
    # races that are not part of V75/V85. Import every Swedish trotting race.
    if st.button("Hämta dagens alla svenska lopp", type="primary", use_container_width=True):
        imported = 0
        skipped = 0
        try:
            day_key = selected_date.isoformat()
            live_calendar = client.get_json(f"calendar/day/{day_key}")
            save_snapshot(conn, f"calendar/day/{day_key}", day_key, live_calendar)
            tracks = live_calendar.get("tracks", []) if isinstance(live_calendar, dict) else []
            seen_races = set()
            for track_info in tracks if isinstance(tracks, list) else []:
                if not isinstance(track_info, dict):
                    continue
                if str(track_info.get("countryCode") or "").upper() != "SE":
                    continue
                if str(track_info.get("sport") or "").lower() != "trot":
                    continue
                for race_info in track_info.get("races", []) or []:
                    if not isinstance(race_info, dict):
                        continue
                    race_id = race_info.get("id") or race_info.get("raceId")
                    if not race_id:
                        continue
                    race_id = str(race_id)
                    if race_id in seen_races:
                        continue
                    seen_races.add(race_id)
                    race_payload = client.get_json(f"races/{race_id}")
                    save_snapshot(conn, f"races/{race_id}", race_id, race_payload)
                    save_race(conn, race_id, None, race_payload,
                              race_info.get("number") or race_info.get("raceNumber"))
                    imported += 1

            # Also save today's pool games and their relationship to races.
            for game_info in find_games(live_calendar, game_type):
                game_id = game_info.get("id")
                if not game_id:
                    continue
                game_payload = client.get_json(f"games/{game_id}")
                save_snapshot(conn, f"games/{game_id}", game_id, game_payload)
                save_meeting(conn, game_id, game_type, day_key, game_payload)
                game_race_ids = find_race_ids(game_payload)
                for race_id in game_race_ids:
                    if race_id in seen_races:
                        continue
                    race_payload = client.get_json(f"races/{race_id}")
                    save_snapshot(conn, f"races/{race_id}", race_id, race_payload)
                    save_race(conn, race_id, game_id, race_payload)
                    imported += 1
                    seen_races.add(race_id)
            conn.commit()
            st.session_state.calendar = live_calendar
            st.session_state.calendar_error = None
            st.success(f"Klart: {imported} lopp hämtades och sparades för {day_key}.")
            if imported == 0:
                st.warning("ATG-kalendern innehöll inga svenska travlopp för valt datum.")
        except Exception as exc:
            conn.rollback()
            st.error(f"Dagens import misslyckades: {type(exc).__name__}: {exc}")

    if st.button("Hämta tävlingskalender", type="primary", use_container_width=True):
        try:
            cal = client.get_json(f"calendar/day/{selected_date.isoformat()}")
            save_snapshot(conn, "calendar", selected_date.isoformat(), cal); conn.commit()
            st.session_state.calendar = cal; st.session_state.calendar_error = None
        except Exception as exc: st.session_state.calendar_error = str(exc)
    if st.session_state.get("calendar_error"): st.error(st.session_state.calendar_error)
    calendar = st.session_state.get("calendar")
    game_options = find_games(calendar, game_type) if calendar else []
    selected_game = None
    if game_options:
        gid = st.selectbox("Tillgänglig omgång", [g["id"] for g in game_options])
        selected_game = next(g for g in game_options if g["id"] == gid)
    elif calendar: st.info(f"Ingen {game_type}-omgång hittades för valt datum.")
    if st.button("Spara omgång + loppdata", use_container_width=True, disabled=selected_game is None):
        try:
            gid = selected_game["id"]; game = client.get_json(f"games/{gid}")
            save_snapshot(conn, "game", gid, game); save_meeting(conn, gid, game_type, selected_date.isoformat(), game)
            race_ids = find_race_ids(game)
            for race_id in race_ids:
                race = client.get_json(f"races/{race_id}"); save_snapshot(conn, "race", race_id, race); save_race(conn, race_id, gid, race)
            conn.commit(); st.success(f"Sparade omgång {gid} och {len(race_ids)} lopp i lokal databas.")
        except Exception as exc: conn.rollback(); st.error(f"Insamlingen avbröts: {exc}")

st.subheader("Databasstatus")
a,b,c,d = st.columns(4)
a.metric("Omgångar", conn.execute("SELECT COUNT(*) FROM meetings").fetchone()[0])
b.metric("Lopp", conn.execute("SELECT COUNT(*) FROM races").fetchone()[0])
c.metric("Hästrader", conn.execute("SELECT COUNT(*) FROM horses").fetchone()[0])
d.metric("Rådatabilder", conn.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0])
t0,t1,t2,t3,t4 = st.tabs(["🏇 Dagens trav", "Hästar & lopp", "Historiska omgångar", "Datakvalitet", "Framåttest"])
with t0:
    st.subheader("Dagens trav – låsta AI-prognoser")
    st.caption("Visar sparade förhandsprognoser. Topp 3-sannolikhet betyder uppskattad chans att nå topp tre – inte vinstsannolikhet.")
    prediction_files = sorted(
        Path("models").glob("prospective_predictions_*.csv"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not prediction_files:
        st.info("Inga låsta prognoser hittades ännu. Kör exempelvis i terminalen: python lock_live_predictions.py --date YYYY-MM-DD")
    else:
        # Keep only the newest prediction file for each target date. Older
        # immutable runs remain on disk for research, but must not be merged
        # into the current-day view because that duplicates every runner.
        latest_by_date = {}
        for prediction_file in prediction_files:
            try:
                part = pd.read_csv(prediction_file)
                if part.empty or "race_date" not in part.columns:
                    continue
                file_dates = pd.to_datetime(part["race_date"], errors="coerce").dropna()
                if file_dates.empty:
                    continue
                target_key = file_dates.dt.strftime("%Y-%m-%d").mode().iloc[0]
                if target_key not in latest_by_date:
                    part["source_file"] = prediction_file.name
                    latest_by_date[target_key] = part
            except Exception:
                continue
        frames = list(latest_by_date.values())
        if not frames:
            st.warning("Det finns prognosfiler, men ingen kunde läsas.")
        else:
            predictions = pd.concat(frames, ignore_index=True)
            required_prediction_cols = {"race_id", "track", "race_number", "horse_name", "model_rank", "model_probability_top3", "model_version"}
            missing_prediction_cols = required_prediction_cols - set(predictions.columns)
            if missing_prediction_cols:
                st.error("Prognosfilen saknar kolumner: " + ", ".join(sorted(missing_prediction_cols)))
            else:
                predictions["race_date"] = pd.to_datetime(predictions.get("race_date"), errors="coerce").dt.date
                predictions["model_rank"] = pd.to_numeric(predictions["model_rank"], errors="coerce")
                predictions["model_probability_top3"] = pd.to_numeric(predictions["model_probability_top3"], errors="coerce")
                available_dates = sorted(predictions["race_date"].dropna().unique(), reverse=True)
                if not available_dates:
                    st.warning("Prognosfilerna saknar giltiga tävlingsdatum.")
                else:
                    chosen_date = st.selectbox("Tävlingsdatum", available_dates, format_func=lambda value: value.strftime("%Y-%m-%d"))
                    day_predictions = predictions[predictions["race_date"].eq(chosen_date)].copy()
                    tracks = sorted(day_predictions["track"].dropna().astype(str).unique())
                    chosen_track = st.selectbox("Bana", tracks) if tracks else None
                    track_predictions = day_predictions[day_predictions["track"].astype(str).eq(str(chosen_track))] if chosen_track else day_predictions.iloc[0:0]
                    race_labels = track_predictions[["race_id", "race_number"]].drop_duplicates().sort_values("race_number").apply(
                        lambda row: f"Lopp {row['race_number']} – {row['race_id']}", axis=1
                    ).tolist()
                    if not race_labels:
                        st.info("Inga lopp finns för valt datum och bana.")
                    else:
                        selected_race_label = st.selectbox("Lopp", race_labels)
                        selected_race_id = selected_race_label.split(" – ", 1)[1]
                        race_predictions = track_predictions[track_predictions["race_id"].astype(str).eq(selected_race_id)].copy()
                        model_versions = sorted(race_predictions["model_version"].dropna().astype(str).unique())
                        model_labels = {
                            "trainer_driver_context_plus_10_relative_ranks": "Basmodell",
                            "opponent_full_prospective": "Motståndare – full",
                            "opponent_last3_5_trend_prospective": "Motståndare – 3/5 + trend",
                        }
                        selected_model = st.selectbox(
                            "AI-modell",
                            model_versions,
                            format_func=lambda value: model_labels.get(value, value),
                        )
                        model_view = race_predictions[race_predictions["model_version"].astype(str).eq(selected_model)].sort_values(["model_rank", "start_number"] if "start_number" in race_predictions else ["model_rank"]).copy()
                        model_view["Rank"] = model_view["model_rank"].astype("Int64")
                        model_view["Topp 3-sannolikhet"] = model_view["model_probability_top3"].map(lambda value: f"{value:.1%}" if pd.notna(value) else "—")
                        display_cols = ["Rank"]
                        for col in ["start_number", "horse_name", "driver_name", "trainer_name", "Topp 3-sannolikhet"]:
                            if col in model_view:
                                display_cols.append(col)
                        display = model_view[display_cols].rename(columns={
                            "start_number": "Startnr", "horse_name": "Häst",
                            "driver_name": "Kusk", "trainer_name": "Tränare",
                        })
                        st.dataframe(display, use_container_width=True, hide_index=True)

                        st.markdown("### Jämför modellerna på samma lopp")
                        st.caption("Rankningarna visar modellernas inbördes bedömning av samma hästar. Topp 3-sannolikheten avser placering bland de tre främsta.")
                        comparison = race_predictions.copy()
                        comparison["model_rank"] = pd.to_numeric(comparison["model_rank"], errors="coerce")
                        comparison["model_probability_top3"] = pd.to_numeric(comparison["model_probability_top3"], errors="coerce")
                        horse_keys = ["start_number", "horse_name"] if "start_number" in comparison else ["horse_name"]
                        rank_wide = comparison.pivot_table(
                            index=horse_keys, columns="model_version", values="model_rank", aggfunc="min"
                        )
                        prob_wide = comparison.pivot_table(
                            index=horse_keys, columns="model_version", values="model_probability_top3", aggfunc="mean"
                        )
                        compare_table = pd.DataFrame(index=rank_wide.index)
                        compare_table["Medelrank"] = rank_wide.mean(axis=1)
                        for version in model_versions:
                            short_label = {
                                "trainer_driver_context_plus_10_relative_ranks": "Bas",
                                "opponent_full_prospective": "Full",
                                "opponent_last3_5_trend_prospective": "Trend",
                            }.get(version, model_labels.get(version, version))
                            if version in rank_wide.columns:
                                compare_table[f"{short_label} rank"] = rank_wide[version]
                            if version in prob_wide.columns:
                                compare_table[f"{short_label} topp 3"] = prob_wide[version].map(
                                    lambda value: f"{value:.1%}" if pd.notna(value) else "—"
                                )
                        compare_table = compare_table.reset_index()
                        compare_table = compare_table.rename(columns={"start_number": "Startnr", "horse_name": "Häst"})
                        compare_table = compare_table.sort_values("Medelrank", na_position="last").drop(columns=["Medelrank"])
                        st.dataframe(compare_table, use_container_width=True, hide_index=True)

                        st.markdown("### Konsensusranking")
                        st.caption("Sammanvägning av modellernas rankingar. Konsensus är ett analysmått, inte en separat tränad modell.")
                        consensus = pd.DataFrame(index=rank_wide.index)
                        consensus["Genomsnittsrank"] = rank_wide.mean(axis=1)
                        consensus["Modeller med i topp 3"] = rank_wide.le(3).sum(axis=1)
                        consensus["Modeller med i topp 5"] = rank_wide.le(5).sum(axis=1)
                        consensus["Modeller med ranking"] = rank_wide.notna().sum(axis=1)
                        consensus = consensus.reset_index()
                        consensus = consensus.sort_values(
                            ["Genomsnittsrank", "Modeller med i topp 3", "Modeller med i topp 5"],
                            ascending=[True, False, False],
                            na_position="last",
                        )
                        consensus["Konsensusrank"] = range(1, len(consensus) + 1)
                        consensus["Topp 3-konsensus"] = consensus["Modeller med i topp 3"].astype(str) + "/" + consensus["Modeller med ranking"].astype(str)
                        consensus["Topp 5-konsensus"] = consensus["Modeller med i topp 5"].astype(str) + "/" + consensus["Modeller med ranking"].astype(str)
                        consensus["Genomsnittsrank"] = consensus["Genomsnittsrank"].map(lambda value: f"{value:.2f}" if pd.notna(value) else "—")
                        consensus_display = consensus.rename(columns={
                            "start_number": "Startnr",
                            "horse_name": "Häst",
                            "Genomsnittsrank": "Snittrank",
                        })
                        st.dataframe(
                            consensus_display[["Konsensusrank", "Startnr", "Häst", "Snittrank", "Topp 3-konsensus", "Topp 5-konsensus"]],
                            use_container_width=True,
                            hide_index=True,
                        )

                        st.markdown("#### Gemensam topp 3")
                        st.caption("De tre hästar som har bäst genomsnittlig ranking mellan de tillgängliga modellerna.")
                        top_consensus = consensus.head(3).copy()
                        top_consensus_display = top_consensus.rename(columns={
                            "start_number": "Startnr",
                            "horse_name": "Häst",
                            "Genomsnittsrank": "Snittrank",
                        })
                        st.dataframe(
                            top_consensus_display[["Konsensusrank", "Startnr", "Häst", "Snittrank", "Topp 3-konsensus"]],
                            use_container_width=True,
                            hide_index=True,
                        )

                        st.markdown("#### Modellerna är oense")
                        disagreement = consensus.copy()
                        disagreement["Rankspridning"] = rank_wide.max(axis=1).values - rank_wide.min(axis=1).values
                        disagreement = disagreement.sort_values(
                            ["Rankspridning", "Genomsnittsrank"],
                            ascending=[False, True],
                        ).head(5)
                        disagreement_display = disagreement.rename(columns={
                            "start_number": "Startnr",
                            "horse_name": "Häst",
                            "Genomsnittsrank": "Snittrank",
                        })
                        st.dataframe(
                            disagreement_display[["Startnr", "Häst", "Rankspridning", "Topp 3-konsensus", "Topp 5-konsensus"]],
                            use_container_width=True,
                            hide_index=True,
                        )
                        st.caption("Stor rankspridning visar oenighet mellan modellerna och är en signal att granska hästen närmare – inte automatiskt en skräll eller spelrekommendation.")

                        # Load the immutable consensus file created in the same
                        # locking run as the individual model predictions.
                        st.markdown("### Fryst konsensus – sparad vid prognoslåsning")
                        source_name = str(model_view["source_file"].iloc[0]) if "source_file" in model_view and not model_view.empty else ""
                        consensus_name = source_name.replace("prospective_predictions_", "prospective_consensus_predictions_", 1)
                        consensus_path = Path("models") / consensus_name if consensus_name != source_name else None
                        if consensus_path is not None and consensus_path.exists():
                            try:
                                frozen = pd.read_csv(consensus_path, dtype={"race_id": "string", "start_number": "string"})
                                frozen_race = frozen[frozen["race_id"].astype(str).eq(str(selected_race_id))].copy()
                                if frozen_race.empty:
                                    st.warning("Den frysta konsensusfilen finns, men innehåller inte det valda loppet.")
                                else:
                                    frozen_race["model_rank"] = pd.to_numeric(frozen_race["model_rank"], errors="coerce")
                                    frozen_race["model_probability_top3"] = pd.to_numeric(frozen_race["model_probability_top3"], errors="coerce")
                                    frozen_race = frozen_race.sort_values(["model_rank", "start_number"])
                                    frozen_race["Konsensusrank"] = frozen_race["model_rank"].round().astype("Int64")
                                    frozen_race["Topp 3-sannolikhet"] = frozen_race["model_probability_top3"].map(
                                        lambda value: f"{value:.1%}" if pd.notna(value) else "—"
                                    )
                                    # Derive the model count from the three-model
                                    # lock contract if older CSVs lack the field.
                                    if "model_count" not in frozen_race.columns:
                                        frozen_race["model_count"] = 3
                                    frozen_race["Antal modeller"] = pd.to_numeric(
                                        frozen_race["model_count"], errors="coerce"
                                    ).fillna(3).astype(int).astype(str)
                                    # Attach settled results only from the exact
                                    # matching frozen consensus source file.
                                    runner_results_path = Path("models/prospective_runner_results.csv")
                                    if runner_results_path.exists():
                                        result_rows = pd.read_csv(
                                            runner_results_path,
                                            dtype={"race_id": "string", "start_number": "string", "source_file": "string"},
                                        )
                                        if {"race_id", "start_number", "source_file"}.issubset(result_rows.columns):
                                            result_rows = result_rows[
                                                result_rows["race_id"].astype(str).eq(str(selected_race_id))
                                                & result_rows["start_number"].astype(str).isin(frozen_race["start_number"].astype(str))
                                                & result_rows["source_file"].astype(str).eq(consensus_name)
                                            ].copy()
                                            if not result_rows.empty:
                                                result_rows = result_rows.drop_duplicates(["race_id", "start_number"])
                                                result_cols = [c for c in ["race_id", "start_number", "finish_position", "result_status", "is_top3", "is_winner", "settled"] if c in result_rows.columns]
                                                frozen_race = frozen_race.merge(
                                                    result_rows[result_cols],
                                                    on=["race_id", "start_number"],
                                                    how="left",
                                                )
                                    if "finish_position" in frozen_race.columns:
                                        frozen_race["Utfall"] = frozen_race.apply(
                                            lambda row: (
                                                "Vinnare" if bool(row.get("is_winner", False)) else
                                                "Topp 3" if bool(row.get("is_top3", False)) else
                                                f"Plats {int(row['finish_position'])}" if pd.notna(row.get("finish_position")) else
                                                "Ej rättat" if not bool(row.get("settled", False)) else
                                                str(row.get("result_status", "Okänt"))
                                            ),
                                            axis=1,
                                        )
                                    frozen_cols = [c for c in ["Konsensusrank", "start_number", "horse_name", "driver_name", "trainer_name", "Topp 3-sannolikhet", "Antal modeller", "finish_position", "Utfall"] if c in frozen_race]
                                    frozen_display = frozen_race[frozen_cols].rename(columns={
                                        "start_number": "Startnr", "horse_name": "Häst",
                                        "driver_name": "Kusk", "trainer_name": "Tränare",
                                        "finish_position": "Placering",
                                    })
                                    st.dataframe(frozen_display, use_container_width=True, hide_index=True)
                                    st.caption(f"Fryst fil: {consensus_name} · Låst: {frozen_race['locked_at_utc'].iloc[0] if 'locked_at_utc' in frozen_race else 'okänd tid'}")
                                    if "Utfall" not in frozen_display.columns:
                                        st.info("Faktiskt utfall visas här när resultaten har importerats och rättats mot den frysta prognosfilen. Kör import_all_races.py --refresh-existing och därefter evaluate_prospective_predictions.py --date YYYY-MM-DD.")
                                    derived_top = set(consensus.head(3)["start_number"].astype(str)) if "start_number" in consensus else set()
                                    frozen_top = set(frozen_race.head(3)["start_number"].astype(str))
                                    if derived_top == frozen_top:
                                        st.success("Kontroll: appens konsensus och den frysta filens topp 3 överensstämmer.")
                                    else:
                                        st.info("Skillnad upptäckt mellan appens beräknade topp 3 och den frysta filens topp 3. Båda visas separat; den frysta filen ändras inte.")
                            except Exception as exc:
                                st.error(f"Kunde inte läsa den frysta konsensusfilen: {exc}")
                        else:
                            st.warning("Ingen matchande fryst konsensusfil hittades för denna prognoskörning.")

                        st.caption("En låg ranksiffra är bättre. Modellerna är ännu under prospektiv utvärdering och ska inte tolkas som säkra spelrekommendationer.")
                        locked_at = model_view["locked_at_utc"].iloc[0] if "locked_at_utc" in model_view and not model_view.empty else None
                        if locked_at:
                            st.caption(f"Prognosen låstes: {locked_at} · Källa: {model_view['source_file'].iloc[0]}")
                        st.caption("Modellerna är forskningsmodeller. Kontrollera alltid aktuell startlista och strykningar.")
with t1:
    rows = conn.execute("SELECT h.horse_name,h.start_number,h.driver,h.trainer,h.post_position,h.finish_position,h.odds,h.race_id,r.game_id FROM horses h LEFT JOIN races r ON r.race_id=h.race_id ORDER BY r.game_id DESC,h.start_number").fetchall()
    if rows: st.dataframe(pd.DataFrame([dict(x) for x in rows]), use_container_width=True, hide_index=True)
    else: st.info("Databasen är tom. Hämta kalender och spara en omgång för att börja samla data.")
with t2:
    meetings = conn.execute("SELECT game_id,game_type,race_date,updated_at FROM meetings ORDER BY race_date DESC").fetchall()
    if meetings: st.dataframe(pd.DataFrame([dict(x) for x in meetings]), use_container_width=True, hide_index=True)
    else: st.info("Inga historiska omgångar sparade ännu.")
with t3:
    st.markdown("- Hästfält mappas från vanliga API-fältnamn; okända fält bevaras i rå JSON.\n- Resultatfält kan saknas före loppet.\n- API:t är odokumenterat och kan ändras. Kontrollera mot officiell startlista.\n- Historisk utvärdering kräver kompletta resultat och separat testperiod.")
    st.caption("Databasen ligger i data/trav_ai.sqlite3. Säkerhetskopiera regelbundet.")

with t4:
    st.subheader("📈 Prospektiv prestationsdashboard")
    st.caption("Visar hur låsta förhandsprognoser har klarat sig mot importerade resultat. Statistiken är träffmått – inte avkastning eller spelråd.")
    history_path = Path("models/prospective_history.csv")
    if not history_path.exists():
        st.info("Ingen framåttesthistorik hittades ännu. Kör först rättningen: python evaluate_prospective_predictions.py")
    else:
        try:
            history = pd.read_csv(history_path)
            required = {
                "race_date", "race_id", "track", "model_version", "source_file",
                "settled_starters", "top3_picks", "top3_hits", "winner_in_top3",
                "winner_top1", "winner_known",
            }
            missing = required - set(history.columns)
            if missing:
                st.error("Historikfilen saknar kolumner: " + ", ".join(sorted(missing)))
            else:
                history["race_date"] = pd.to_datetime(history["race_date"], errors="coerce")
                numeric_cols = ["settled_starters", "top3_picks", "top3_hits",
                                "winner_in_top3", "winner_top1", "winner_known"]
                for col in numeric_cols:
                    history[col] = pd.to_numeric(history[col], errors="coerce").fillna(0)
                history = history.dropna(subset=["race_date", "race_id"]).drop_duplicates(
                    subset=["model_version", "source_file", "race_id"], keep="last"
                )
                if history.empty:
                    st.info("Historikfilen innehåller inga giltiga lopp ännu.")
                else:
                    versions = sorted(history["model_version"].fillna("unknown").astype(str).unique())
                    performance_labels = {
                        "trainer_driver_context_plus_10_relative_ranks": "Basmodell",
                        "opponent_full_prospective": "Motståndare – full",
                        "opponent_last3_5_trend_prospective": "Motståndare – 3/5 + trend",
                        "consensus_3_models": "Konsensus – tre modeller",
                    }
                    selected_version = st.selectbox(
                        "Modellversion",
                        ["Alla"] + versions,
                        format_func=lambda value: "Alla modeller" if value == "Alla" else performance_labels.get(value, value),
                        key="prospective_model_filter",
                    )
                    view = history.copy()
                    if selected_version != "Alla":
                        view = view[view["model_version"].astype(str).eq(selected_version)]
                    settled = view[view["winner_known"].eq(1)]
                    total_picks = int(settled["top3_picks"].sum())
                    total_hits = int(settled["top3_hits"].sum())
                    race_count = int(len(settled))
                    starter_count = int(view["settled_starters"].sum())
                    winner_top3_rate = settled["winner_in_top3"].mean() if race_count else 0
                    winner_top1_rate = settled["winner_top1"].mean() if race_count else 0
                    m1, m2, m3, m4, m5 = st.columns(5)
                    m1.metric("Lopp med vinnare", race_count)
                    m2.metric("Rättade starter", starter_count)
                    m3.metric("Topp 3-träff", f"{total_hits}/{total_picks}", f"{total_hits / total_picks:.1%}" if total_picks else "—")
                    m4.metric("Vinnaren i topp 3", f"{winner_top3_rate:.1%}" if race_count else "—")
                    m5.metric("Vinnaren rankad etta", f"{winner_top1_rate:.1%}" if race_count else "—")
                    st.warning("Litet urval ger osäkra procentsatser. Topp 3-sannolikheter är inte vinstsannolikheter. ROI visas inte eftersom verifierade förhandsodds saknas.")

                    st.markdown("### Modelljämförelse – historiskt test")
                    comparison_path = Path("models/opponent_quality_summary.csv")
                    paired_path = Path("models/opponent_quality_bootstrap.csv")
                    race_compare_path = Path("models/opponent_quality_race_comparison.csv")
                    runner_compare_path = Path("models/opponent_quality_runner_predictions.csv")
                    if not comparison_path.exists():
                        st.info("Jämförelsedata saknas ännu. Kör i terminalen: python evaluate_opponent_quality.py")
                    else:
                        comparison = pd.read_csv(comparison_path)
                        if not comparison.empty and {"variant", "top3_precision", "winner_in_top3", "winner_top1"}.issubset(comparison.columns):
                            labels = {
                                "baseline": "Basmodell",
                                "opponent_last3_only": "Motståndare – senaste 3",
                                "opponent_last5_only": "Motståndare – senaste 5",
                                "opponent_trend_only": "Motståndare – trend",
                                "opponent_best_only": "Motståndare – bästa motstånd",
                                "opponent_history_only": "Motståndare – historikmängd",
                                "opponent_last3_5": "Motståndare – senaste 3/5",
                                "opponent_last3_5_trend": "Motståndare – 3/5 + trend",
                                "opponent_last3_5_best": "Motståndare – 3/5 + bästa",
                                "opponent_full": "Motståndare – full",
                            }
                            comparison["Modell"] = comparison["variant"].map(labels).fillna(comparison["variant"])
                            metric_cols = [c for c in ["top3_precision", "winner_in_top3", "winner_top1"] if c in comparison]
                            display_comparison = comparison[["Modell", "test_races", "test_rows"] + metric_cols].copy()
                            display_comparison = display_comparison.rename(columns={
                                "test_races": "Testlopp", "test_rows": "Teststarter",
                                "top3_precision": "Topp 3-träff", "winner_in_top3": "Vinnare i topp 3",
                                "winner_top1": "Vinnare rankad etta",
                            })
                            metric_display_cols = ["Topp 3-träff", "Vinnare i topp 3", "Vinnare rankad etta"]
                            for col in metric_display_cols:
                                if col in display_comparison:
                                    display_comparison[col] = pd.to_numeric(display_comparison[col], errors="coerce")
                            st.dataframe(display_comparison.style.format({
                                c: "{:.1%}" for c in metric_display_cols if c in display_comparison
                            }), use_container_width=True, hide_index=True)

                            st.markdown("#### Jämförelse per mätvärde")
                            chart_data = comparison[["Modell"] + metric_cols].melt(
                                id_vars="Modell", var_name="Mätvärde", value_name="Andel"
                            )
                            chart_data["Mätvärde"] = chart_data["Mätvärde"].map({
                                "top3_precision": "Topp 3-träff",
                                "winner_in_top3": "Vinnare i topp 3",
                                "winner_top1": "Vinnare rankad etta",
                            }).fillna(chart_data["Mätvärde"])
                            chart_data["Andel (%)"] = pd.to_numeric(chart_data["Andel"], errors="coerce") * 100
                            chart = alt.Chart(chart_data).mark_bar().encode(
                                x=alt.X("Modell:N", title=None, sort=display_comparison["Modell"].tolist()),
                                xOffset=alt.XOffset("Mätvärde:N", sort=["Topp 3-träff", "Vinnare i topp 3", "Vinnare rankad etta"]),
                                y=alt.Y("Andel (%):Q", title="Andel (%)", scale=alt.Scale(domain=[0, 100]), axis=alt.Axis(values=[0, 20, 40, 60, 80, 100])),
                                color=alt.Color("Mätvärde:N", title="Mätvärde", sort=["Topp 3-träff", "Vinnare i topp 3", "Vinnare rankad etta"]),
                                tooltip=["Modell:N", "Mätvärde:N", alt.Tooltip("Andel (%):Q", format=".1f")],
                            ).properties(height=360)
                            st.altair_chart(chart, use_container_width=True)

                            st.markdown("#### Bästa modell per mätvärde")
                            best_rows = []
                            for metric, label in [
                                ("top3_precision", "Topp 3-träff"),
                                ("winner_in_top3", "Vinnare i topp 3"),
                                ("winner_top1", "Vinnare rankad etta"),
                            ]:
                                if metric in comparison and comparison[metric].notna().any():
                                    best_idx = comparison[metric].astype(float).idxmax()
                                    best_rows.append({"Mätvärde": label, "Bästa modell": comparison.loc[best_idx, "Modell"], "Resultat": f"{comparison.loc[best_idx, metric]:.1%}"})
                            if best_rows:
                                st.dataframe(pd.DataFrame(best_rows), use_container_width=True, hide_index=True)
                        if paired_path.exists():
                            paired = pd.read_csv(paired_path)
                            if not paired.empty:
                                st.markdown("#### Skillnad mot basmodellen – parat 95 % konfidensintervall")
                                metric_labels = {
                                    "top3_precision": "Topp 3-träff",
                                    "winner_in_top3": "Vinnare i topp 3",
                                    "winner_top1": "Vinnare rankad etta",
                                }
                                paired_display = paired.copy()
                                paired_display["Modell"] = paired_display["variant"].map(labels).fillna(paired_display["variant"])
                                paired_display["Mätvärde"] = paired_display["metric"].map(metric_labels).fillna(paired_display["metric"])
                                for col in ["mean_delta", "ci_2_5", "ci_97_5"]:
                                    paired_display[col] = pd.to_numeric(paired_display[col], errors="coerce") * 100
                                paired_display["Statistiskt stöd"] = paired_display.apply(
                                    lambda row: "Ja – positiv förbättring" if row["ci_2_5"] > 0 else ("Ja – negativ förändring" if row["ci_97_5"] < 0 else "Inte säkerställd"),
                                    axis=1,
                                )
                                paired_display = paired_display.rename(columns={
                                    "mean_delta": "Förändring (procentenheter)",
                                    "ci_2_5": "95 % KI nedre",
                                    "ci_97_5": "95 % KI övre",
                                })
                                st.dataframe(
                                    paired_display[["Modell", "Mätvärde", "Förändring (procentenheter)", "95 % KI nedre", "95 % KI övre", "Statistiskt stöd"]].style.format({
                                        "Förändring (procentenheter)": "{:+.2f}",
                                        "95 % KI nedre": "{:+.2f}",
                                        "95 % KI övre": "{:+.2f}",
                                    }),
                                    use_container_width=True, hide_index=True
                                )
                                st.caption("Intervall som inte omfattar noll ger statistiskt stöd för en förändring. Resultaten gäller det historiska testurvalet.")
                        if race_compare_path.exists():
                            race_comp = pd.read_csv(race_compare_path)
                            if not race_comp.empty:
                                st.markdown("#### Jämförelse på samma historiska lopp")
                                race_keys = sorted(race_comp["race_key"].dropna().astype(str).unique())
                                chosen_key = st.selectbox("Välj historiskt lopp", race_keys, key="opponent_race_key")
                                one_race = race_comp[race_comp["race_key"].astype(str).eq(chosen_key)].copy()
                                st.dataframe(one_race[["model_variant", "field_size", "top3_hits", "winner_model_rank", "winner_in_top3", "winner_top1"]], use_container_width=True, hide_index=True)
                        if runner_compare_path.exists():
                            runner_comp = pd.read_csv(runner_compare_path)
                            if not runner_comp.empty:
                                st.markdown("#### Hästarnas ranking i valt historiskt lopp")
                                chosen_runner_key = st.selectbox("Lopp för hästanalys", sorted(runner_comp["race_key"].dropna().astype(str).unique()), key="opponent_runner_race_key")
                                one_runner_race = runner_comp[runner_comp["race_key"].astype(str).eq(chosen_runner_key)].copy()
                                variant_order = ["baseline", "opponent_last3_5", "opponent_full"]
                                one_runner_race["model_variant"] = pd.Categorical(one_runner_race["model_variant"], categories=variant_order, ordered=True)
                                one_runner_race["model_rank"] = pd.to_numeric(one_runner_race["model_rank"], errors="coerce")
                                horse_key = "start_number" if "start_number" in one_runner_race else "horse_name"
                                rank_wide = one_runner_race.pivot_table(
                                    index=[horse_key, "horse_name", "current_finish_position"],
                                    columns="model_variant", values="model_rank", aggfunc="first"
                                ).reset_index()
                                rank_wide.columns.name = None
                                rank_names = {
                                    "baseline": "Rank basmodell",
                                    "opponent_last3_5": "Rank motst 3/5",
                                    "opponent_full": "Rank motst full",
                                }
                                rank_wide = rank_wide.rename(columns=rank_names)
                                rank_cols = [c for c in rank_names.values() if c in rank_wide]
                                if "Rank basmodell" in rank_wide and "Rank motst full" in rank_wide:
                                    rank_wide["Förändring full mot bas"] = rank_wide["Rank basmodell"] - rank_wide["Rank motst full"]
                                    rank_wide["Förändring full mot bas"] = rank_wide["Förändring full mot bas"].apply(
                                        lambda x: f"+{int(x)} placeringar" if pd.notna(x) and x > 0 else (f"{int(x)} placeringar" if pd.notna(x) else "—")
                                    )
                                    improved = int((rank_wide["Rank motst full"] < rank_wide["Rank basmodell"]).sum())
                                    worsened = int((rank_wide["Rank motst full"] > rank_wide["Rank basmodell"]).sum())
                                    unchanged = int((rank_wide["Rank motst full"] == rank_wide["Rank basmodell"]).sum())
                                    x1, x2, x3 = st.columns(3)
                                    x1.metric("Hästar förbättrade", improved)
                                    x2.metric("Hästar försämrade", worsened)
                                    x3.metric("Oförändrade", unchanged)
                                finish = pd.to_numeric(rank_wide["current_finish_position"], errors="coerce")
                                rank_wide["Resultat"] = finish.map(
                                    lambda x: f"🥇 Vinnare ({int(x)})" if x == 1 else (f"Topp 3 ({int(x)})" if x in (2, 3) else (f"{int(x)}" if pd.notna(x) else "Ej placerad"))
                                )
                                ordered_cols = [horse_key, "horse_name", "Resultat"] + rank_cols + (["Förändring full mot bas"] if "Förändring full mot bas" in rank_wide else [])
                                st.dataframe(rank_wide[ordered_cols].sort_values("Rank motst full" if "Rank motst full" in rank_wide else rank_cols[0]), use_container_width=True, hide_index=True)
                                st.caption("Lägre ranknummer är bättre. Positiv förändring betyder att motståndarmodellen flyttade upp hästen.")

                                st.markdown("#### Överensstämmelse över hela testperioden")
                                global_rows = []
                                for left, right in [("baseline", "opponent_last3_5"), ("baseline", "opponent_full"), ("opponent_last3_5", "opponent_full")]:
                                    left_set = runner_comp[runner_comp["model_variant"].eq(left) & runner_comp["top3_pick"].astype(bool)]
                                    right_set = runner_comp[runner_comp["model_variant"].eq(right) & runner_comp["top3_pick"].astype(bool)]
                                    joined = left_set[["race_key", horse_key]].merge(
                                        right_set[["race_key", horse_key]], on=["race_key", horse_key], how="inner"
                                    )
                                    race_total = runner_comp["race_key"].nunique()
                                    global_rows.append({
                                        "Modellpar": f"{left} ↔ {right}",
                                        "Genomsnittliga gemensamma topp 3": joined.groupby("race_key").size().mean() if not joined.empty else 0,
                                        "Lopp med exakt samma topp 3": int(joined.groupby("race_key").size().eq(3).sum()),
                                        "Testlopp": race_total,
                                    })
                                st.dataframe(pd.DataFrame(global_rows).round(2), use_container_width=True, hide_index=True)
                                if race_compare_path.exists():
                                    race_all = pd.read_csv(race_compare_path)
                                    wide_hits = race_all.pivot_table(index="race_key", columns="model_variant", values="top3_hits", aggfunc="first")
                                    if {"baseline", "opponent_full"}.issubset(wide_hits.columns):
                                        delta_hits = wide_hits["opponent_full"] - wide_hits["baseline"]
                                        r1, r2, r3 = st.columns(3)
                                        r1.metric("Lopp med fler topp 3-träffar", int((delta_hits > 0).sum()))
                                        r2.metric("Lopp med samma antal", int((delta_hits == 0).sum()))
                                        r3.metric("Lopp med färre träffar", int((delta_hits < 0).sum()))
                                        st.caption("Jämförelsen gäller samma historiska lopp för båda modellerna.")
                                top3_sets = {}
                                for variant in variant_order:
                                    subset = one_runner_race[one_runner_race["model_variant"].astype(str).eq(variant)]
                                    top3_sets[variant] = set(subset.loc[subset["top3_pick"].astype(bool), horse_key].astype(str))
                                agreement_rows = []
                                for left, right in [("baseline", "opponent_last3_5"), ("baseline", "opponent_full"), ("opponent_last3_5", "opponent_full")]:
                                    common = len(top3_sets[left] & top3_sets[right])
                                    agreement_rows.append({
                                        "Modellpar": f"{left} ↔ {right}",
                                        "Gemensamma topp 3": f"{common}/3",
                                        "Överlapp": common / 3,
                                    })
                                st.markdown("#### Hur överens är modellerna?")
                                st.dataframe(pd.DataFrame(agreement_rows).style.format({"Överlapp": "{:.0%}"}), use_container_width=True, hide_index=True)

                                st.markdown("#### Automatisk analys: vilka hästar flyttas?")
                                base_ranks = runner_comp[runner_comp["model_variant"].eq("baseline")][
                                    ["race_key", horse_key, "horse_name", "current_finish_position", "model_rank", "is_winner", "is_actual_top3"]
                                ].rename(columns={"model_rank": "rank_baseline"})
                                full_ranks = runner_comp[runner_comp["model_variant"].eq("opponent_full")][
                                    ["race_key", horse_key, "model_rank", "prediction"]
                                ].rename(columns={"model_rank": "rank_full", "prediction": "score_full"})
                                shifts = base_ranks.merge(full_ranks, on=["race_key", horse_key], how="inner")
                                shifts["rank_change"] = shifts["rank_baseline"] - shifts["rank_full"]
                                shifts["horse_result"] = pd.to_numeric(shifts["current_finish_position"], errors="coerce")
                                if not shifts.empty:
                                    up = int((shifts["rank_change"] > 0).sum())
                                    down = int((shifts["rank_change"] < 0).sum())
                                    same = int((shifts["rank_change"] == 0).sum())
                                    h1, h2, h3 = st.columns(3)
                                    h1.metric("Hästar flyttade upp", up)
                                    h2.metric("Hästar flyttade ned", down)
                                    h3.metric("Oförändrad ranking", same)
                                    st.caption("Rankförändring = basmodellens placering minus motståndarmodellens placering. Positivt värde betyder att motståndarmodellen rankar hästen högre.")
                                    focus = shifts[
                                        (shifts["rank_change"] != 0) &
                                        (shifts["is_winner"].astype(bool) | shifts["is_actual_top3"].astype(bool))
                                    ].copy()
                                    focus["Utfall"] = focus["horse_result"].map(
                                        lambda x: "Vinnare" if x == 1 else ("Topp 3" if x in (2, 3) else "Övrig")
                                    )
                                    focus["Rankförändring"] = focus["rank_change"].map(
                                        lambda x: f"+{int(x)}" if x > 0 else str(int(x))
                                    )
                                    st.markdown("**Rankningsändringar för hästar som faktiskt nådde topp 3**")
                                    st.dataframe(
                                        focus.sort_values(["horse_result", "rank_change"], ascending=[True, False])[
                                            ["race_key", "horse_name", "Utfall", "rank_baseline", "rank_full", "Rankförändring"]
                                        ].head(100),
                                        use_container_width=True, hide_index=True
                                    )
                                    st.markdown("**Största positiva och negativa rankningsändringar**")
                                    extremes = pd.concat([shifts.nlargest(15, "rank_change"), shifts.nsmallest(15, "rank_change")]).drop_duplicates(
                                        subset=["race_key", horse_key]
                                    )
                                    extremes["Utfall"] = extremes["horse_result"].map(
                                        lambda x: "Vinnare" if x == 1 else ("Topp 3" if x in (2, 3) else (f"{int(x)}" if pd.notna(x) else "Okänt"))
                                    )
                                    st.dataframe(
                                        extremes[["race_key", "horse_name", "Utfall", "rank_baseline", "rank_full", "rank_change"]].rename(
                                            columns={"rank_baseline": "Rank basmodell", "rank_full": "Rank motståndare", "rank_change": "Flytt upp (+) / ned (-)"}
                                        ),
                                        use_container_width=True, hide_index=True
                                    )

                                st.markdown("#### I vilka lopp förbättras träffarna?")
                                if race_compare_path.exists():
                                    race_all = pd.read_csv(race_compare_path)
                                    race_wide = race_all.pivot_table(
                                        index="race_key", columns="model_variant",
                                        values=["top3_hits", "winner_model_rank"], aggfunc="first"
                                    )
                                    if ("top3_hits", "baseline") in race_wide.columns and ("top3_hits", "opponent_full") in race_wide.columns:
                                        race_delta = pd.DataFrame(index=race_wide.index)
                                        race_delta["Förändring topp 3-träffar"] = race_wide[("top3_hits", "opponent_full")] - race_wide[("top3_hits", "baseline")]
                                        race_delta["Vinnarens rank bas"] = race_wide[("winner_model_rank", "baseline")]
                                        race_delta["Vinnarens rank motståndare"] = race_wide[("winner_model_rank", "opponent_full")]
                                        race_delta["Vinnarens rankförändring"] = race_delta["Vinnarens rank bas"] - race_delta["Vinnarens rank motståndare"]
                                        race_delta["Utveckling"] = race_delta["Förändring topp 3-träffar"].map(
                                            lambda x: "Förbättrat" if x > 0 else ("Försämrat" if x < 0 else "Oförändrat")
                                        )
                                        c1, c2, c3 = st.columns(3)
                                        c1.metric("Lopp förbättrade", int((race_delta["Förändring topp 3-träffar"] > 0).sum()))
                                        c2.metric("Lopp oförändrade", int((race_delta["Förändring topp 3-träffar"] == 0).sum()))
                                        c3.metric("Lopp försämrade", int((race_delta["Förändring topp 3-träffar"] < 0).sum()))
                                        race_view = race_delta.reset_index().sort_values(
                                            ["Förändring topp 3-träffar", "Vinnarens rankförändring"],
                                            ascending=[False, False]
                                        )
                                        st.dataframe(race_view.head(30), use_container_width=True, hide_index=True)

                                    context_cols = [c for c in ["distance", "start_method", "race_type", "track"] if c in race_all.columns]
                                    if context_cols:
                                        st.markdown("#### Mönster per distans, startmetod och bana")
                                        full_context = race_all[race_all["model_variant"].eq("opponent_full")]
                                        base_context = race_all[race_all["model_variant"].eq("baseline")]
                                        context = full_context.merge(
                                            base_context[["race_key", "top3_hits", "winner_in_top3", "winner_top1"]],
                                            on="race_key", suffixes=("_full", "_base")
                                        )
                                        context["Förändring topp 3-träffar"] = context["top3_hits_full"] - context["top3_hits_base"]
                                        for col in context_cols:
                                            if context[col].notna().sum() > 0 and context[col].nunique(dropna=True) > 1:
                                                grouped = context.groupby(col, dropna=False).agg(
                                                    Lopp=("race_key", "count"),
                                                    Basmodellens_topp3=("top3_hits_base", "mean"),
                                                    Motståndarmodellens_topp3=("top3_hits_full", "mean"),
                                                    Förändrade_träffar=("Förändring topp 3-träffar", "sum"),
                                                    Vinnare_i_topp3=("winner_in_top3_full", "mean"),
                                                ).reset_index()
                                                grouped = grouped.rename(columns={
                                                    col: "Kategori",
                                                    "Basmodellens_topp3": "Basmodell snittträffar",
                                                    "Motståndarmodellens_topp3": "Motståndarmodell snittträffar",
                                                    "Förändrade_träffar": "Nettoförändring träffar",
                                                    "Vinnare_i_topp3": "Vinnare i topp 3 (%)",
                                                })
                                                grouped["Vinnare i topp 3 (%)"] *= 100
                                                st.markdown(f"**Efter {col.replace('_', ' ')}**")
                                                st.dataframe(grouped.round(2), use_container_width=True, hide_index=True)
                                    else:
                                        st.info("Kör om python evaluate_opponent_quality.py efter uppdateringen för att få distans- och startmetodsanalys.")
                    st.markdown("### Loppanalys – låsta förhandsprognoser")
                    runner_path = Path("models/prospective_runner_results.csv")
                    if runner_path.exists():
                        prospective_runners = pd.read_csv(runner_path)
                        if not prospective_runners.empty and {"race_id", "model_rank"}.issubset(prospective_runners.columns):
                            race_options = prospective_runners.groupby("race_id").first().reset_index()
                            race_options["race_label"] = race_options.apply(
                                lambda row: f"{row.get('race_date', '')} | {row.get('track', '')} lopp {row.get('race_number_prediction', row.get('race_number', ''))} | {row['race_id']}",
                                axis=1,
                            )
                            selected_race_label = st.selectbox("Välj rättat framåttestlopp", race_options["race_label"].tolist(), key="prospective_race_detail")
                            selected_race_id = race_options.loc[race_options["race_label"].eq(selected_race_label), "race_id"].iloc[0]
                            detail = prospective_runners[prospective_runners["race_id"].astype(str).eq(str(selected_race_id))].copy()
                            detail["model_rank"] = pd.to_numeric(detail["model_rank"], errors="coerce")
                            detail = detail.sort_values(["model_rank", "start_number"] if "start_number" in detail else ["model_rank"])
                            detail_cols = [c for c in ["model_rank", "horse_name_prediction", "horse_name", "start_number", "driver_prediction", "driver", "finish_position", "result_status", "model_probability_top3", "is_top3", "is_winner", "settled"] if c in detail]
                            st.dataframe(detail[detail_cols], use_container_width=True, hide_index=True)
                    else:
                        st.info("Loppdetaljer visas när rättningen har körts och models/prospective_runner_results.csv finns.")

                    daily = settled.groupby(settled["race_date"].dt.date).agg(
                        races=("race_id", "count"),
                        top3_hits=("top3_hits", "sum"),
                        top3_picks=("top3_picks", "sum"),
                        winner_in_top3=("winner_in_top3", "mean"),
                        winner_top1=("winner_top1", "mean"),
                    ).sort_index()
                    if not daily.empty:
                        daily["Topp 3-träff (%)"] = (daily["top3_hits"] / daily["top3_picks"].replace(0, pd.NA) * 100).fillna(0)
                        daily["Vinnare i topp 3 (%)"] = daily["winner_in_top3"] * 100
                        daily["Vinnare rankad etta (%)"] = daily["winner_top1"] * 100
                        st.markdown("#### Utveckling över tid")
                        st.line_chart(daily[["Topp 3-träff (%)", "Vinnare i topp 3 (%)", "Vinnare rankad etta (%)"]])
                        st.dataframe(
                            daily[["races", "top3_hits", "top3_picks", "Topp 3-träff (%)", "Vinnare i topp 3 (%)", "Vinnare rankad etta (%)"]].rename(
                                columns={"races": "Lopp", "top3_hits": "Topp 3-träffar", "top3_picks": "Topp 3-val"}
                            ).round(1),
                            use_container_width=True,
                        )

                    st.markdown("#### Resultat per bana")
                    track_rows = []
                    for track, group in settled.groupby("track", dropna=False):
                        picks = int(group["top3_picks"].sum())
                        hits = int(group["top3_hits"].sum())
                        track_rows.append({
                            "Bana": track, "Lopp": len(group), "Topp 3-träffar": f"{hits}/{picks}",
                            "Topp 3-träff (%)": hits / picks * 100 if picks else 0,
                            "Vinnare i topp 3 (%)": group["winner_in_top3"].mean() * 100,
                            "Vinnare rankad etta (%)": group["winner_top1"].mean() * 100,
                        })
                    if track_rows:
                        st.dataframe(pd.DataFrame(track_rows).round(1), use_container_width=True, hide_index=True)

                    st.markdown("#### Lopp för lopp")
                    display_cols = [c for c in [
                        "race_date", "track", "race_number", "race_id", "model_version",
                        "settled_starters", "top3_hits", "top3_picks", "top3_precision",
                        "winner_model_rank", "winner_in_top3", "winner_top1", "source_file",
                    ] if c in view.columns]
                    st.dataframe(view[display_cols].sort_values(["race_date", "track", "race_id"], ascending=[False, True, True]), use_container_width=True, hide_index=True)
                    st.download_button(
                        "Ladda ner historik-CSV",
                        data=view.to_csv(index=False).encode("utf-8-sig"),
                        file_name="trav_ai_prospective_history.csv",
                        mime="text/csv",
                    )
        except Exception as exc:
            st.error(f"Kunde inte läsa framåttesthistoriken: {exc}")
st.divider()
st.caption("Trav-AI används för forskning och historisk analys. Kontrollera ATG:s aktuella villkor före spelrelaterad användning.")
