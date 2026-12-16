import time
import requests
BASE = "https://www.atg.se/services/racinginfo/v1/api"
HEADERS = {"User-Agent": "TravAI-ResearchDashboard/0.2 (personal research; low request rate)"}
class AtgClient:
    def __init__(self,min_interval=1.0):
        self.session=requests.Session(); self.last_request=0.0; self.min_interval=min_interval
    def get_json(self,path):
        wait=self.min_interval-(time.monotonic()-self.last_request)
        if wait>0: time.sleep(wait)
        response=self.session.get(f"{BASE}/{path.lstrip('/')}",headers=HEADERS,timeout=30)
        self.last_request=time.monotonic(); response.raise_for_status(); return response.json()
def walk_dicts(obj):
    if isinstance(obj,dict):
        yield obj
        for value in obj.values(): yield from walk_dicts(value)
    elif isinstance(obj,list):
        for value in obj: yield from walk_dicts(value)
def find_games(calendar,game_type):
    matches,seen=[],set()
    for obj in walk_dicts(calendar):
        for key,value in obj.items():
            if key.lower()=="games":
                entries=[]
                if isinstance(value,dict):
                    for typ,items in value.items():
                        if typ.upper()==game_type: entries.extend(items if isinstance(items,list) else [items])
                elif isinstance(value,list): entries.extend(value)
                for entry in entries:
                    if isinstance(entry,dict):
                        typ=str(entry.get("type") or game_type).upper(); gid=entry.get("id") or entry.get("gameId")
                        if typ==game_type and gid and str(gid) not in seen:
                            seen.add(str(gid)); matches.append({"id":str(gid),**entry})
    return matches
def find_race_ids(obj):
    ids,seen=[],set()
    for item in walk_dicts(obj):
        for value in item.values():
            if isinstance(value,str) and len(value)>=12 and value.count("_")>=2 and value[:4].isdigit() and value not in seen:
                seen.add(value); ids.append(value)
    return ids
