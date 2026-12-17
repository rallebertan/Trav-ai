from datetime import date
from pathlib import Path
import pandas as pd
import streamlit as st
from trav_ai.atg import AtgClient, find_games, find_race_ids
from trav_ai.storage import connect, save_snapshot, save_meeting, save_race

st.set_page_config(page_title="Trav-AI | Research", page_icon="🏇", layout="wide")
st.title("🏇 Trav-AI — Research & historik")
st.caption("Automatiserad datainsamling och statistisk uppföljning. Ingen spelrad, kupong eller spelinlämning skapas.")
conn = connect(); client = AtgClient()
with st.sidebar:
    st.header("Datainsamling")
    game_type = st.selectbox("Spelform", ["V75", "V85"])
    selected_date = st.date_input("Tävlingsdatum", value=date.today())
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
t1,t2,t3,t4 = st.tabs(["Hästar & lopp", "Historiska omgångar", "Datakvalitet", "Framåttest"])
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
                    selected_version = st.selectbox("Modellversion", ["Alla"] + versions, key="prospective_model_filter")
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
                                "opponent_last3_5": "Motståndare – senaste 3/5",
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
                            st.dataframe(display_comparison.style.format({
                                c: "{:.1%}" for c in ["Topp 3-träff", "Vinnare i topp 3", "Vinnare rankad etta"] if c in display_comparison
                            }), use_container_width=True, hide_index=True)
                            chart_frame = comparison.set_index("Modell")[metric_cols].rename(columns={
                                "top3_precision": "Topp 3-träff", "winner_in_top3": "Vinnare i topp 3",
                                "winner_top1": "Vinnare rankad etta",
                            }) * 100
                            st.bar_chart(chart_frame)
                        if paired_path.exists():
                            paired = pd.read_csv(paired_path)
                            if not paired.empty:
                                st.markdown("#### Skillnad mot basmodellen – parat 95 % konfidensintervall")
                                st.dataframe(paired, use_container_width=True, hide_index=True)
                                st.caption("Ett intervall som omfattar noll ger inget tydligt stöd för att varianten är bättre eller sämre.")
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
