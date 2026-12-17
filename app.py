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
