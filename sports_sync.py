"""
sports_sync.py - live scores + keeping sportsref_matchdata.csv up to date from API-Football (api-sports.io).

One run does three things:
  1. LIVE SCORES  - one API call returns every Premier League fixture from a few days back to ~10 days ahead with its
     status (not started / 1H / HT / 2H / FT ...), minute and score. Written to sports_live.json and (with --push) to
     Firestore  sports/premier_league_live,  which the Sports page listens to.
  2. FULL TIME    - for each game that has just finished and is still "unplayed" in the CSV, the match statistics are
     fetched (shots, shots on target, possession, fouls, cards, offsides, corners, saves) and the game's EXISTING
     upcoming row is filled in (score, referee, stats). A game with no row yet is appended. Nothing is ever
     appended above older rows: new rows only go to the end, or into the row they belong to.
  3. FIXTURES     - upcoming games missing from the CSV are added; kick-off date / time, venue and referee of existing
     upcoming rows are refreshed (reschedules, referee appointments).

Needs  API_FOOTBALL_KEY  (api-sports.io key).  Optional: SPORTS_SEASON (default: the season that is running now,
named by its start year, e.g. 2026 for 2026-27), SPORTS_MAX_STATS_CALLS (default 12 per run).
Usage:  python sports_sync.py [csv] [--push] [--live-only]
"""
import json
import os
import re
import sys
import time
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import requests

from sports_data import HEADER, canon, match_id, parsed_rows, read_raw, realign, write_raw

API = "https://v3.football.api-sports.io"
LEAGUE = 39                                      # Premier League
LOOK_BACK_DAYS, LOOK_AHEAD_DAYS = 3, 10
FINISHED = {"FT", "AET", "PEN"}
LIVE = {"1H", "HT", "2H", "ET", "BT", "P", "LIVE", "INT", "SUSP"}
UK = ZoneInfo("Europe/London")
SAST = timezone(timedelta(hours=2))

argv = [a for a in sys.argv[1:] if not a.startswith("--")]
CSV_PATH = argv[0] if argv else "sportsref_matchdata.csv"
PUSH = "--push" in sys.argv
LIVE_ONLY = "--live-only" in sys.argv
MAX_STATS = int(os.environ.get("SPORTS_MAX_STATS_CALLS", "12"))
KEY = os.environ.get("API_FOOTBALL_KEY", "").strip()
if not KEY:
    raise SystemExit("API_FOOTBALL_KEY is not set (add it as a GitHub secret)")

_today = datetime.now(UK).date()
SEASON = int(os.environ.get("SPORTS_SEASON") or (_today.year if _today.month >= 7 else _today.year - 1))
_calls = {"n": 0, "remaining": None}


def api(path, **params):
    """GET one endpoint; stops with a readable message when the API reports an error (plan / season / quota)."""
    if _calls["n"]:
        time.sleep(6.5)                          # the free plan allows ~10 calls a minute
    r = requests.get(f"{API}{path}", params=params, headers={"x-apisports-key": KEY}, timeout=30)
    _calls["n"] += 1
    _calls["remaining"] = r.headers.get("x-ratelimit-requests-remaining", _calls["remaining"])
    r.raise_for_status()
    body = r.json()
    errors = body.get("errors")
    if errors:                                   # [] when fine, {"plan": "..."} / {"requests": "..."} when not
        raise SystemExit(f"API-Football refused {path}: {errors}")
    return body.get("response", [])


def round_number(text):
    m = re.search(r"(\d+)\s*$", text or "")
    return int(m.group(1)) if m else None


def kickoff_fields(ts):
    """epoch seconds -> (iso date in UK, weekday, 'HH:MM (HH:MM)' UK time + SAST, as the CSV writes it)."""
    uk = datetime.fromtimestamp(ts, tz=UK)
    sa = datetime.fromtimestamp(ts, tz=SAST)
    return uk.strftime("%Y-%m-%d"), uk.strftime("%a"), f"{uk:%H:%M} ({sa:%H:%M})"


def referee_name(text):
    return (text or "").split(",")[0].strip()    # "Michael Oliver, England" -> "Michael Oliver"


# ------------------------------------------------------------------ 1. fixtures + live scores
start, end = _today - timedelta(days=LOOK_BACK_DAYS), _today + timedelta(days=LOOK_AHEAD_DAYS)
fixtures = api("/fixtures", league=LEAGUE, season=SEASON, **{"from": start.isoformat(), "to": end.isoformat()})
print(f"{len(fixtures)} fixtures {start} -> {end} (season {SEASON})")

header, rows, meta = read_raw(CSV_PATH)
parsed = parsed_rows(header, rows)               # [(raw index, realigned row)]
iH, iA, iD, iS = (header.index(c) for c in ("Home", "Away", "Date", "Score"))


def find_row(home, away, iso_date):
    """The CSV row for this pairing nearest to the date (a pairing is played once a season)."""
    best, gap = None, None
    for idx, r in parsed:
        if canon(r[iH]) != home or canon(r[iA]) != away:
            continue
        try:
            g = abs((date.fromisoformat(r[iD]) - date.fromisoformat(iso_date)).days)
        except ValueError:
            continue
        if g <= 45 and (gap is None or g < gap):
            best, gap = idx, g
    return best


live_out, work = [], []
for fx in fixtures:
    f, t, g = fx["fixture"], fx["teams"], fx["goals"]
    home, away = canon(t["home"]["name"]), canon(t["away"]["name"])
    d_iso, day, time_s = kickoff_fields(f["timestamp"])
    idx = find_row(home, away, d_iso)
    row_date = rows[idx][header.index("Date")] if idx is not None and len(rows[idx]) > iD else d_iso
    status = f["status"]["short"]
    live_out.append({
        "id": match_id(row_date or d_iso, home, away), "status": status, "elapsed": f["status"].get("elapsed"),
        "home_goals": g.get("home"), "away_goals": g.get("away"),
        "kickoff_utc": datetime.fromtimestamp(f["timestamp"], tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    })
    work.append({"fx": fx, "home": home, "away": away, "date": d_iso, "day": day, "time": time_s, "idx": idx,
                 "status": status})

with open("sports_live.json", "w", encoding="utf-8") as fh:
    json.dump({"updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "season": SEASON,
               "fixtures": live_out}, fh, indent=1)
n_live = sum(1 for x in live_out if x["status"] in LIVE)
print(f"live now: {n_live} | finished in window: {sum(1 for x in live_out if x['status'] in FINISHED)}")

if PUSH:
    import firebase_admin
    from firebase_admin import credentials, firestore
    firebase_admin.initialize_app(credentials.Certificate(json.loads(os.environ["FIREBASE_SERVICE_ACCOUNT"])))
    firestore.client().collection("sports").document("premier_league_live").set(
        {"updated_at": firestore.SERVER_TIMESTAMP, "season": SEASON, "fixtures": live_out})
    print("[ok] sports/premier_league_live updated")

if LIVE_ONLY:
    print(f"API calls: {_calls['n']} (remaining today: {_calls['remaining']})")
    sys.exit(0)


# ------------------------------------------------------------------ 2 + 3. keep the CSV current
STAT_KEYS = [  # CSV column pair <- API statistic name
    ("Shots on Goal", "Shots_on_Target"), ("Total Shots", "Shots"), ("Ball Possession", "Possession"),
    ("Fouls", "Fouls"), ("Yellow Cards", "Yellow_Cards"), ("Red Cards", "Red_Cards"), ("Offsides", "Offsides"),
    ("Corner Kicks", "Corners"), ("Goalkeeper Saves", "Saves"),
]


def stat_value(v):
    if v is None:
        return 0
    if isinstance(v, str):
        v = v.replace("%", "").strip()
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return 0


def fetch_stats(fx):
    """{'Home_Shots': 12, 'Away_Shots': 7, ...} or None when the API has no statistics for the game yet."""
    resp = api("/fixtures/statistics", fixture=fx["fixture"]["id"])
    if len(resp) < 2:
        return None
    by_team = {e["team"]["id"]: {s["type"]: s["value"] for s in e.get("statistics", [])} for e in resp}
    out = {}
    for side in ("home", "away"):
        stats = by_team.get(fx["teams"][side]["id"])
        if not stats or all(v in (None, 0, "0%") for v in stats.values()):
            return None
        for api_name, col in STAT_KEYS:
            out[f"{side.capitalize()}_{col}"] = stat_value(stats.get(api_name))
    return out


def build_row(week, w, score="", stats=None, attendance=""):
    row = [""] * len(header)
    put = lambda col, v: row.__setitem__(header.index(col), "" if v is None else str(v))
    put("Wk", week); put("Day", w["day"]); put("Date", w["date"]); put("Time", w["time"])
    put("Home", w["home"]); put("Away", w["away"]); put("Score", score); put("Attendance", attendance)
    put("Venue", (w["fx"]["fixture"].get("venue") or {}).get("name"))
    put("Referee", referee_name(w["fx"]["fixture"].get("referee")))
    for col, v in (stats or {}).items():
        put(col, v)
    if stats:
        put("Match Report", "Match Report")
    return row


changed, stats_calls, notes = False, 0, []
last_week = None
for idx, r in reversed(parsed):
    if r[header.index("Wk")]:
        last_week = r[header.index("Wk")]
        break

for w in sorted(work, key=lambda x: x["fx"]["fixture"]["timestamp"]):
    fx, idx = w["fx"], w["idx"]
    week = round_number(fx["league"].get("round")) or last_week
    cur = realign(header, rows[idx]) if idx is not None else None
    played_in_csv = bool(cur and re.search(r"\d\s*[–-]\s*\d", cur[iS]))

    if w["status"] in FINISHED:
        if played_in_csv:
            continue
        if stats_calls >= MAX_STATS:
            notes.append(f"stats quota for this run reached - {w['home']} v {w['away']} left for the next run")
            continue
        stats_calls += 1
        stats = fetch_stats(fx)
        if stats is None:
            notes.append(f"{w['home']} v {w['away']} finished but the API has no statistics yet - will retry")
            continue
        score = f"{fx['goals']['home']}–{fx['goals']['away']}"
        new = build_row(week, w, score, stats)
        if cur:                                   # keep the row's own week / day / date / time; fill in the result
            for col in ("Wk", "Day", "Date", "Time"):
                new[header.index(col)] = cur[header.index(col)] or new[header.index(col)]
            new[header.index("Venue")] = cur[header.index("Venue")] or new[header.index("Venue")]
            rows[idx] = new
            notes.append(f"filled in {w['home']} {score} {w['away']}")
        else:
            rows.append(new); notes.append(f"appended {w['home']} {score} {w['away']}")
        changed = True

    elif w["status"] in ("NS", "TBD", "PST"):
        venue = (fx["fixture"].get("venue") or {}).get("name") or ""
        ref = referee_name(fx["fixture"].get("referee"))
        if cur:
            # refresh kick-off, venue, referee of an upcoming row (never touches a played row)
            if not played_in_csv and w["status"] != "PST":
                new = list(cur)
                new[iD], new[header.index("Day")], new[header.index("Time")] = w["date"], w["day"], w["time"]
                if venue:
                    new[header.index("Venue")] = venue
                if ref:
                    new[header.index("Referee")] = ref
                if new != cur:
                    rows[idx] = new; changed = True
                    notes.append(f"updated {w['home']} v {w['away']} ({w['date']} {w['time']})")
        elif w["status"] != "PST":
            if rows and any(c.strip() for c in rows[-1]) and week and str(week) != str(last_week):
                rows.append([""] * 12)            # the file keeps a blank separator row between match weeks
            rows.append(build_row(week, w))
            last_week = str(week) if week else last_week
            changed = True
            notes.append(f"added upcoming {w['home']} v {w['away']} ({w['date']} {w['time']})")

for n in notes:
    print(" -", n)
if changed:
    write_raw(CSV_PATH, header, rows, meta)
    print(f"{CSV_PATH} updated")
else:
    print("CSV already up to date")
print(f"API calls: {_calls['n']} (remaining today: {_calls['remaining']})")