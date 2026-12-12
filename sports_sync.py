"""
sports_sync.py - keeps sportsref_matchdata.csv current from Football API (footballapi.org, complimentary key).

  1. RESULTS (every run, 1 API call): the newest settled Premier League matches. Each one that is still "unplayed" in
     the CSV gets its existing upcoming row filled in - score, referee, attendance and the match stats the API
     provides (shots, shots on target, possession, fouls, yellow / red cards, corners). A finished game that has no
     row yet is appended at the end. Rows are never inserted above older ones.
  2. FIXTURES (only with --fixtures, 1 API call): blank kick-off / ground / referee cells of upcoming rows are filled in
     (values already in the CSV are kept; only a kick-off the API flags as rescheduled replaces them), and upcoming
     games the CSV does not have yet are added.

The API gives no offsides or goalkeeper saves; those two columns are left empty (the model does not use them).
Needs the  FOOTBALLAPI_KEY  environment variable. Complimentary key: 50 calls a day, so a run costs 1 call (2 with
--fixtures). Usage:  python sports_sync.py [csv] [--fixtures]
"""
import os
import re
import sys
from datetime import date, datetime, timedelta, timezone

import requests

from sports_data import canon, parsed_rows, read_raw, realign, write_raw

API = "https://api.footballapi.org/v1"
COMPETITION = "premier-league"
SAST = timezone(timedelta(hours=2))

argv = [a for a in sys.argv[1:] if not a.startswith("--")]
CSV_PATH = argv[0] if argv else "sportsref_matchdata.csv"
DO_FIXTURES = "--fixtures" in sys.argv
KEY = os.environ.get("FOOTBALLAPI_KEY", "").strip()
if not KEY:
    raise SystemExit("FOOTBALLAPI_KEY is not set (add it as a GitHub secret)")

_calls = 0


def get(path, **params):
    """GET one endpoint -> (rows, meta). Stops with the API's own error code / message when it refuses."""
    global _calls
    r = requests.get(f"{API}{path}", params=params, headers={"X-API-Key": KEY}, timeout=30)
    _calls += 1
    if r.status_code != 200:
        raise RuntimeError(f"{path} -> HTTP {r.status_code}: {r.text[:300]}")
    body = r.json()
    return body.get("data") or [], body.get("meta") or {}


def kick_fields(m):
    """(date, weekday, 'HH:MM (HH:MM)') exactly as the CSV writes them: UK local time, then South African time."""
    d = m.get("kickoff_local_date") or (m.get("kickoff_utc") or "")[:10]
    local = m.get("kickoff_local_time") or ""
    try:
        sa = datetime.fromisoformat(m["kickoff_utc"].replace("Z", "+00:00")).astimezone(SAST).strftime("%H:%M")
    except (KeyError, ValueError, AttributeError):
        sa = local
    day = datetime.strptime(d, "%Y-%m-%d").strftime("%a") if d else ""
    return d, day, f"{local} ({sa})" if local else ""


header, rows, meta = read_raw(CSV_PATH)
parsed = parsed_rows(header, rows)
col = {c: header.index(c) for c in header}
iH, iA, iD, iS = col["Home"], col["Away"], col["Date"], col["Score"]
PLAYED = re.compile(r"\d\s*[–-]\s*\d")


def find_row(home, away, iso_date):
    """Raw index of the CSV row for this pairing nearest to the date (a pairing is played once a season)."""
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


def week_for(iso_date):
    """Matchweek of the rows closest to this date (used only when a game has no row of its own)."""
    best, gap = None, None
    for _, r in parsed:
        try:
            g = abs((date.fromisoformat(r[iD]) - date.fromisoformat(iso_date)).days)
        except ValueError:
            continue
        if r[col["Wk"]] and (gap is None or g < gap):
            best, gap = r[col["Wk"]], g
    return best or ""


def put(row, name, value):
    row[col[name]] = "" if value is None else str(value)


def new_row(m, week):
    d, day, t = kick_fields(m)
    row = [""] * len(header)
    for name, v in (("Wk", week), ("Day", day), ("Date", d), ("Time", t), ("Home", canon(m["home_club_name"])),
                    ("Away", canon(m["away_club_name"])), ("Venue", m.get("ground_name")),
                    ("Referee", m.get("referee_name")), ("Attendance", m.get("attendance"))):
        put(row, name, v)
    return row


changed, notes = False, []
score_only = {}                                          # finished games whose stats are not out yet: score only

# ------------------------------------------------------------------ 1. results
results, rmeta = get("/results", competition=COMPETITION, per_page=40)
print(f"results: {len(results)} newest settled matches (request {rmeta.get('request_id')})")
for m in sorted(results, key=lambda x: x.get("kickoff_utc") or ""):
    if m.get("match_status") != "finished" or m.get("home_goals") is None or m.get("away_goals") is None:
        continue
    home, away = canon(m["home_club_name"]), canon(m["away_club_name"])
    d, _, _ = kick_fields(m)
    idx = find_row(home, away, d)
    cur = realign(header, rows[idx]) if idx is not None else None
    if cur and PLAYED.search(cur[iS]):
        continue                                          # already in the CSV with its result
    fig = m.get("club_figures") or {}
    h, a = fig.get("home") or {}, fig.get("away") or {}
    if h.get("shots") is None or a.get("shots") is None:
        notes.append(f"{home} v {away} is finished but the API has no match stats yet - score shown on the page, stats left for the next run")
        score_only[f"{d}|{home}|{away}"] = [m["home_goals"], m["away_goals"]]
        continue
    row = list(cur) if cur else new_row(m, week_for(d))
    put(row, "Score", f"{m['home_goals']}–{m['away_goals']}")
    for name, v in (("Venue", m.get("ground_name")), ("Referee", m.get("referee_name")),
                    ("Attendance", m.get("attendance"))):
        if v and not row[col[name]]:
            put(row, name, v)
    for side, f in (("Home", h), ("Away", a)):
        put(row, f"{side}_Shots_on_Target", f.get("shots_on_target"))
        put(row, f"{side}_Shots", f.get("shots"))
        put(row, f"{side}_Possession", f.get("possession_pct"))
        put(row, f"{side}_Fouls", f.get("fouls"))
        put(row, f"{side}_Yellow_Cards", f.get("yellow_cards"))
        put(row, f"{side}_Red_Cards", f.get("red_cards"))
        put(row, f"{side}_Corners", f.get("corners"))
    put(row, "Match Report", "Match Report")
    if cur:
        rows[idx] = row
        notes.append(f"filled in {home} {m['home_goals']}–{m['away_goals']} {away}")
    else:
        if rows and any(c.strip() for c in rows[-1]) and row[col["Wk"]] != next(
                (r[col["Wk"]] for _, r in reversed(parsed) if r[col["Wk"]]), row[col["Wk"]]):
            rows.append([""] * 12)                        # the file keeps a blank row between match weeks
        rows.append(row)
        notes.append(f"appended {home} {m['home_goals']}–{m['away_goals']} {away}")
    changed = True

# ------------------------------------------------------------------ 2. fixtures (optional)
if DO_FIXTURES:
    try:
        fixtures, fmeta = get("/fixtures", competition=COMPETITION, per_page=50)
        print(f"fixtures: {len(fixtures)} upcoming matches")
        for m in fixtures:
            if not (m.get("home_club_name") and m.get("away_club_name") and m.get("kickoff_utc")):
                continue
            home, away = canon(m["home_club_name"]), canon(m["away_club_name"])
            d, day, t = kick_fields(m)
            idx = find_row(home, away, d)
            if idx is None:
                week = week_for(d)
                rows.append(new_row(m, week))
                changed = True
                notes.append(f"added upcoming {home} v {away} ({d} {t})")
                continue
            cur = realign(header, rows[idx])
            if PLAYED.search(cur[iS]):
                continue
            row = list(cur)
            # The CSV is the source of truth for kick-off times: existing values are NEVER overwritten, only blanks are
            # filled - except when the API itself flags the kick-off as moved (a real reschedule).
            moved = bool(m.get("is_kickoff_rescheduled"))
            for name, v in (("Date", d), ("Day", day), ("Time", t)):
                if v and (moved or not row[col[name]]):
                    put(row, name, v)
            for name, v in (("Venue", m.get("ground_name")), ("Referee", m.get("referee_name"))):
                if v and not row[col[name]]:
                    put(row, name, v)
            if row != cur:
                rows[idx] = row
                changed = True
                notes.append(f"updated {home} v {away} ({d} {t})")
    except Exception as e:                               # the fixtures step is a refresh only; never fail the run for it
        print(f"::warning::fixtures refresh skipped: {e}")

import json
SCORES_PATH = os.path.join(os.path.dirname(os.path.abspath(CSV_PATH)), "sports_scores.json")
old_scores = None
try:
    old_scores = json.load(open(SCORES_PATH))
except (OSError, ValueError):
    pass
if old_scores != score_only:                              # the page shows these scores straight away; the CSV waits for full stats
    json.dump(score_only, open(SCORES_PATH, "w"), indent=1, sort_keys=True)
print(f"sports_scores.json: {len(score_only)} score(s) waiting for stats")

for n in notes:
    print(" -", n)
if changed:
    write_raw(CSV_PATH, header, rows, meta)
    print(f"{CSV_PATH} updated")
else:
    print("CSV already up to date")
print(f"API calls this run: {_calls}")