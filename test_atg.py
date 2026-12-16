"""Live connectivity check for Trav-AI's ATG racinginfo source."""
from datetime import date
import json
import sys
import requests

BASE = "https://www.atg.se/services/racinginfo/v1/api"
URL = f"{BASE}/calendar/day/{date.today().isoformat()}"
HEADERS = {"User-Agent": "TravAI-ResearchDashboard/0.3 (personal research; low request rate)", "Accept": "application/json"}
print("Trav-AI / ATG connection test")
print("URL:", URL)
try:
    response = requests.get(URL, headers=HEADERS, timeout=(10, 25))
    print("HTTP:", response.status_code)
    response.raise_for_status()
    payload = response.json()
except requests.exceptions.Timeout as exc:
    print("RESULT: TIMEOUT - ATG svarade inte inom tidsgränsen."); print("DETAIL:", exc); sys.exit(2)
except requests.exceptions.ConnectionError as exc:
    print("RESULT: CONNECTION ERROR - kontrollera internet, DNS eller brandvägg."); print("DETAIL:", exc); sys.exit(2)
except requests.exceptions.HTTPError as exc:
    print("RESULT: HTTP ERROR - endpointen svarade med ett fel."); print("DETAIL:", exc); print("BODY:", response.text[:1000]); sys.exit(3)
except (requests.exceptions.RequestException, json.JSONDecodeError) as exc:
    print("RESULT: REQUEST/JSON ERROR - svaret kunde inte läsas."); print("DETAIL:", exc); sys.exit(4)
print("CONTENT-TYPE:", response.headers.get("content-type", "unknown"))
print("JSON ROOT:", type(payload).__name__)
def walk(obj):
    if isinstance(obj, dict):
        yield obj
        for value in obj.values(): yield from walk(value)
    elif isinstance(obj, list):
        for value in obj: yield from walk(value)
found = {"V75": [], "V85": []}
for obj in walk(payload):
    games = obj.get("games") if isinstance(obj, dict) else None
    if isinstance(games, dict):
        for game_type in found:
            items = games.get(game_type, [])
            if isinstance(items, dict): items = [items]
            if isinstance(items, list): found[game_type].extend(items)
for game_type, items in found.items():
    ids = [str(item.get("id") or item.get("gameId")) for item in items if isinstance(item, dict) and (item.get("id") or item.get("gameId"))]
    print(f"{game_type}: {len(ids)} omgång(ar) hittades" + (f" - {', '.join(ids[:5])}" if ids else ""))
print("RESULT: OK - ATG:s kalenderendpoint gick att nå och returnerade giltig JSON.")
print("OBS: Om V75/V85 visar 0 betyder det bara att ingen sådan omgång hittades i dagens kalender.")
