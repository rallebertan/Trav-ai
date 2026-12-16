from datetime import date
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
t1,t2,t3 = st.tabs(["Hästar & lopp", "Historiska omgångar", "Datakvalitet"])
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
st.divider()
st.caption("Trav-AI används för forskning och historisk analys. Kontrollera ATG:s aktuella villkor före spelrelaterad användning.")
