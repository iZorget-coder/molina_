"""
Shared by sports_model.py and sports_sync.py: reading sportsref_matchdata.csv safely, team names, match ids.

The CSV is not perfectly regular, so it is read with the csv module and every row is lined up with the header first:
  * some played rows have no Referee cell at all (every stat then sits one column to the left) - the missing
    cell is put back, otherwise shots become "referee", possession becomes "shots" and so on;
  * upcoming rows are short and carry the text "Head-to-Head" where the stats go - that is blanked;
  * blank separator rows between match weeks are ignored.
"""
import csv
import io
import re

import pandas as pd

HEADER = ["Wk", "Day", "Date", "Time", "Home", "Score", "Away", "Attendance", "Venue", "Referee",
          "Home_Shots_on_Target", "Away_Shots_on_Target", "Home_Shots", "Away_Shots", "Home_Possession",
          "Away_Possession", "Home_Fouls", "Away_Fouls", "Home_Yellow_Cards", "Away_Yellow_Cards",
          "Home_Red_Cards", "Away_Red_Cards", "Home_Offsides", "Away_Offsides", "Home_Corners", "Away_Corners",
          "Home_Saves", "Away_Saves", "Match Report", "Notes"]
STAT_COLUMNS = HEADER[10:28]

_ALIASES = {
    "manchester united": "Manchester Utd", "man utd": "Manchester Utd", "manchester utd": "Manchester Utd",
    "manchester city": "Manchester City", "man city": "Manchester City",
    "tottenham hotspur": "Tottenham", "spurs": "Tottenham", "tottenham": "Tottenham",
    "newcastle united": "Newcastle", "newcastle": "Newcastle",
    "nottingham forest": "Nottingham", "nottm forest": "Nottingham", "nottingham": "Nottingham",
    "wolverhampton wanderers": "Wolves", "wolverhampton": "Wolves", "wolves": "Wolves",
    "brighton & hove albion": "Brighton", "brighton and hove albion": "Brighton", "brighton": "Brighton",
    "west ham united": "West Ham", "west ham": "West Ham",
    "afc bournemouth": "Bournemouth", "bournemouth": "Bournemouth",
    "leeds": "Leeds United", "leeds united": "Leeds United",
    "coventry": "Coventry City", "coventry city": "Coventry City",
    "hull": "Hull City", "hull city": "Hull City",
    "ipswich": "Ipswich Town", "ipswich town": "Ipswich Town",
}


def canon(team):
    """One spelling per club, whichever source (CSV, API) it came from."""
    t = re.sub(r"\s+", " ", str(team).strip())
    return _ALIASES.get(t.lower(), t)


def match_id(date, home, away):
    """Id shared by the forecast JSON and the live-score document, so the page can pair them."""
    return f"{date}-{canon(home)}-{canon(away)}".lower().replace(" ", "-")


def read_raw(path):
    """(header, rows, meta) with the rows exactly as they are in the file."""
    with open(path, "rb") as f:
        data = f.read()
    bom = data.startswith(b"\xef\xbb\xbf")
    text = data.decode("utf-8-sig")
    newline = "\r\n" if "\r\n" in text else "\n"
    rows = list(csv.reader(io.StringIO(text, newline="")))
    header = rows[0] if rows else list(HEADER)
    return header, rows[1:], {"bom": bom, "newline": newline}


def write_raw(path, header, rows, meta):
    buf = io.StringIO(newline="")
    w = csv.writer(buf, lineterminator=meta.get("newline", "\n"))
    w.writerow(header)
    w.writerows(rows)
    with open(path, "wb") as f:
        f.write((b"\xef\xbb\xbf" if meta.get("bom") else b"") + buf.getvalue().encode("utf-8"))


def realign(header, row):
    """One raw row -> a list exactly as long as the header with every value under its own column."""
    n = len(header)
    iref = header.index("Referee") if "Referee" in header else 9
    row = [c.strip() for c in row]
    if len(row) > iref and re.fullmatch(r"\d+", row[iref] or ""):
        row.insert(iref, "")                      # played row whose Referee cell is missing
    row = (row + [""] * n)[:n]
    score = row[header.index("Score")]
    if not score or any(c == "Head-to-Head" for c in row):
        for i in range(iref + 1, n):               # upcoming game: nothing after the referee is data yet
            row[i] = ""
        row[header.index("Score")] = ""
    return row


def parsed_rows(header, rows):
    """[(raw_index, realigned_row)] for every real match row (blank separator rows are skipped)."""
    out = []
    ih, ia = header.index("Home"), header.index("Away")
    for i, raw in enumerate(rows):
        if not any(c.strip() for c in raw):
            continue
        r = realign(header, raw)
        if r[ih] and r[ia]:
            out.append((i, r))
    return out


def load_frame(path):
    header, rows, _ = read_raw(path)
    recs = [r for _, r in parsed_rows(header, rows)]
    df = pd.DataFrame(recs, columns=header)
    df = df.replace({"": pd.NA})
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    return df