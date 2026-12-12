"""
Premier League match predictor -> sports_predictions.json  (the Molina "Sports" page reads this, via push_sports.py)

Same model as before (rolling form features, six classifiers, best one on the hold-out split predicts), but:
  * no plots / notebook output - the page draws the charts itself from the numbers in the JSON;
  * the fixtures come from the CSV: every row with no score yet (blank Score, or "Head-to-Head") is an upcoming game,
    so date, kick-off time, venue and referee are taken from the same file instead of a hand-typed list.
"""
import json
import math
import re
import sys
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from sports_data import STAT_COLUMNS, canon, load_frame, match_id

warnings.filterwarnings("ignore")

CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "sportsref_matchdata.csv"
OUT_PATH = sys.argv[2] if len(sys.argv) > 2 else "sports_predictions.json"
SEASON = "2026-27"
FORM_N = 5                                   # last 5 home + last 5 away matches, as before
PUBLISH_NEXT = 10                            # how many upcoming games go into the published forecast (the page shows 5)
STALE_DAYS = 3                               # an unplayed row older than this is a leftover (postponed / not updated yet)

DAY_ORDER = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def num(v, nd=3):
    """float for JSON (None for NaN / inf)."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if (math.isnan(v) or math.isinf(v)) else round(v, nd)


def clean_text(v):
    return None if pd.isna(v) or str(v).strip() == "" else str(v).strip()


def split_time(raw):
    """'20:00 (21:00)' -> ('20:00', '21:00'): UK kick-off, then the time in the CSV's own zone (SAST)."""
    raw = clean_text(raw)
    if not raw:
        return None, None
    m = re.match(r"^\s*(\d{1,2}:\d{2})\s*(?:\((\d{1,2}:\d{2})\))?", raw)
    if not m:
        return None, None
    return m.group(1), m.group(2) or m.group(1)


# ------------------------------------------------------------------ load
df = load_frame(CSV_PATH)                       # rows lined up with the header (see sports_data.py)
df = df.dropna(subset=["Date"])
score = df["Score"].astype("string").str.strip().fillna("")
played_mask = score.str.contains(r"\d\s*[–-]\s*\d", regex=True)
historical = df[played_mask].copy()
upcoming = df[~played_mask].copy()
print(f"Played matches: {len(historical)} | unplayed rows: {len(upcoming)}")
if len(historical) < 50:
    raise SystemExit("Not enough played matches to train on")

historical = historical.drop(columns=["Match Report", "Notes", "Time"], errors="ignore")
goals = historical["Score"].astype(str).str.replace("-", "–", regex=False).str.split("–", expand=True)
historical["Home_Goals"] = pd.to_numeric(goals[0], errors="coerce")
historical["Away_Goals"] = pd.to_numeric(goals[1], errors="coerce")
historical = historical.dropna(subset=["Home_Goals", "Away_Goals"])
historical[["Home_Goals", "Away_Goals"]] = historical[["Home_Goals", "Away_Goals"]].astype(int)
historical["Result"] = np.where(historical.Home_Goals > historical.Away_Goals, "Home Win",
                         np.where(historical.Home_Goals < historical.Away_Goals, "Away Win", "Draw"))
historical["Home"] = historical["Home"].map(canon)
historical["Away"] = historical["Away"].map(canon)
historical["Wk"] = pd.to_numeric(historical["Wk"], errors="coerce")
historical = historical.dropna(subset=["Wk"])
for col in STAT_COLUMNS:
    historical[col] = pd.to_numeric(historical[col], errors="coerce").fillna(0)
# Oldest first by DATE (the file spans several seasons, so "Wk" alone would mix them up)
historical = historical.sort_values(["Date", "Wk"], kind="stable").reset_index(drop=True)
print("Result distribution:", historical["Result"].value_counts().to_dict())


# ------------------------------------------------------------------ form features (only games BEFORE the fixture date)
def team_matches(data, team, before, n=FORM_N):
    home = data[(data["Home"] == team) & (data["Date"] < before)].tail(n)
    away = data[(data["Away"] == team) & (data["Date"] < before)].tail(n)
    return pd.concat([home, away]).sort_values("Date", kind="stable")


def team_form(data, team, before):
    m = team_matches(data, team, before)
    empty = {"avg_sot": 0, "avg_shots": 0, "avg_possession": 0, "avg_goals_for": 0, "avg_goals_against": 0,
             "form_points": 0, "played": 0, "recent": []}
    if m.empty:
        return empty
    gf, ga, pts, recent = [], [], 0, []
    for _, r in m.iterrows():
        is_home = r["Home"] == team
        f, a = (r["Home_Goals"], r["Away_Goals"]) if is_home else (r["Away_Goals"], r["Home_Goals"])
        gf.append(f); ga.append(a)
        res = "W" if f > a else "D" if f == a else "L"
        pts += 3 if res == "W" else 1 if res == "D" else 0
        recent.append(res)
    return {
        "avg_sot": m[["Home_Shots_on_Target", "Away_Shots_on_Target"]].values.mean(),
        "avg_shots": m[["Home_Shots", "Away_Shots"]].values.mean(),
        "avg_possession": m[["Home_Possession", "Away_Possession"]].values.mean(),
        "avg_goals_for": float(np.mean(gf)), "avg_goals_against": float(np.mean(ga)),
        "form_points": pts, "played": len(m), "recent": recent[-5:],
    }


all_data = historical.copy()
hf = [team_form(all_data, r.Home, r.Date) for r in historical.itertuples()]
af = [team_form(all_data, r.Away, r.Date) for r in historical.itertuples()]
for side, forms in (("Home", hf), ("Away", af)):
    historical[f"{side}_Avg_SOT"] = [f["avg_sot"] for f in forms]
    historical[f"{side}_Avg_Shots"] = [f["avg_shots"] for f in forms]
    historical[f"{side}_Avg_Possession"] = [f["avg_possession"] for f in forms]
    historical[f"{side}_Avg_Goals_For"] = [f["avg_goals_for"] for f in forms]
    historical[f"{side}_Avg_Goals_Against"] = [f["avg_goals_against"] for f in forms]
    historical[f"{side}_Form_Points"] = [f["form_points"] for f in forms]
historical["Form_Diff"] = historical.Home_Form_Points - historical.Away_Form_Points
historical["SOT_Diff"] = historical.Home_Avg_SOT - historical.Away_Avg_SOT
historical["Goals_For_Diff"] = historical.Home_Avg_Goals_For - historical.Away_Avg_Goals_For
historical["Goals_Against_Diff"] = historical.Home_Avg_Goals_Against - historical.Away_Avg_Goals_Against

home_enc, away_enc = LabelEncoder(), LabelEncoder()
all_teams = sorted(set(historical.Home) | set(historical.Away))
home_enc.fit(all_teams); away_enc.fit(all_teams)           # one shared team list, so a team never fails on its first away game
historical["Home_Encoded"] = home_enc.transform(historical.Home)
historical["Away_Encoded"] = away_enc.transform(historical.Away)
day_enc = OrdinalEncoder(categories=[DAY_ORDER])
historical["Day_Encoded"] = day_enc.fit_transform(historical[["Day"]])
res_enc = LabelEncoder()
historical["Result_Encoded"] = res_enc.fit_transform(historical.Result)

FEATURES = [
    "Home_Encoded", "Away_Encoded", "Day_Encoded", "Wk", "Home_Avg_SOT", "Away_Avg_SOT", "Home_Avg_Shots",
    "Away_Avg_Shots", "Home_Avg_Possession", "Away_Avg_Possession", "Home_Avg_Goals_For", "Away_Avg_Goals_For",
    "Home_Avg_Goals_Against", "Away_Avg_Goals_Against", "Home_Form_Points", "Away_Form_Points", "Form_Diff",
    "SOT_Diff", "Goals_For_Diff", "Goals_Against_Diff",
]
split = int(len(historical) * 0.8)
train, test = historical.iloc[:split], historical.iloc[split:]
scaler = StandardScaler()
Xtr, Xte = scaler.fit_transform(train[FEATURES]), scaler.transform(test[FEATURES])
ytr, yte = train.Result_Encoded, test.Result_Encoded

models = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "K-Neighbors": KNeighborsClassifier(n_neighbors=5),
    "Decision Tree": DecisionTreeClassifier(random_state=42, max_depth=10),
    "SVM": SVC(kernel="rbf", random_state=42, probability=True),
}
comparison = []
for name, mdl in models.items():
    mdl.fit(Xtr, ytr)
    acc = accuracy_score(yte, mdl.predict(Xte))
    comparison.append({"name": name, "accuracy": num(acc, 4)})
    print(f"  {name:22} {acc:.1%}")
comparison.sort(key=lambda c: c["accuracy"], reverse=True)
best_name = comparison[0]["name"]
# A single decision tree / nearest-neighbour vote gives hard 0% / 100% "probabilities", which make a poor chart. If one of
# those wins on accuracy, the probabilities shown come from the most accurate model that gives smooth ones.
HARD_PROBS = {"Decision Tree", "K-Neighbors"}
prob_name = next(c["name"] for c in comparison if c["name"] not in HARD_PROBS) if best_name in HARD_PROBS else best_name
best = models[prob_name]
print("Best model:", best_name, "| probabilities from:", prob_name)


# ------------------------------------------------------------------ predict the fixtures
def predict(home, away, day, wk, date):
    home, away = canon(home), canon(away)
    if home not in all_teams or away not in all_teams:
        raise ValueError(f"unknown team ({home} / {away}) - not in the played-match history yet")
    hs, as_ = team_form(all_data, home, date), team_form(all_data, away, date)
    vec = [[home_enc.transform([home])[0], away_enc.transform([away])[0], day_enc.transform([[day]])[0][0], wk,
            hs["avg_sot"], as_["avg_sot"], hs["avg_shots"], as_["avg_shots"], hs["avg_possession"],
            as_["avg_possession"], hs["avg_goals_for"], as_["avg_goals_for"], hs["avg_goals_against"],
            as_["avg_goals_against"], hs["form_points"], as_["form_points"], hs["form_points"] - as_["form_points"],
            hs["avg_sot"] - as_["avg_sot"], hs["avg_goals_for"] - as_["avg_goals_for"],
            hs["avg_goals_against"] - as_["avg_goals_against"]]]
    p = best.predict_proba(scaler.transform(vec))[0]
    probs = dict(zip(res_enc.classes_, p))
    return probs, hs, as_


def form_json(f):
    return {"shots_on_target": num(f["avg_sot"], 2), "shots": num(f["avg_shots"], 2),
            "possession": num(f["avg_possession"], 1), "goals_for": num(f["avg_goals_for"], 2),
            "goals_against": num(f["avg_goals_against"], 2), "points": int(f["form_points"]),
            "matches": int(f["played"]), "recent": f["recent"]}


matches, skipped = [], []
upcoming["Wk"] = pd.to_numeric(upcoming["Wk"], errors="coerce")
cutoff = pd.Timestamp.now().normalize() - pd.Timedelta(days=STALE_DAYS)
for r in upcoming.itertuples():
    if pd.isna(r.Wk) or r.Date < cutoff:
        continue
    day = clean_text(r.Day) or "Sat"
    if day not in DAY_ORDER:
        day = "Sat"
    try:
        probs, hs, as_ = predict(r.Home, r.Away, day, int(r.Wk), r.Date)
    except Exception as e:
        skipped.append(f"{r.Home} v {r.Away}: {e}")
        continue
    t_uk, t_local = split_time(getattr(r, "Time", None))
    top = max(probs, key=probs.get)
    draw = probs.get("Draw", 0.0)
    date = r.Date.strftime("%Y-%m-%d")
    matches.append({
        "id": match_id(date, r.Home, r.Away),
        "week": int(r.Wk), "date": date, "day": day, "time_uk": t_uk, "time_sast": t_local,
        "home": canon(r.Home), "away": canon(r.Away),
        "venue": clean_text(getattr(r, "Venue", None)), "referee": clean_text(getattr(r, "Referee", None)),
        "prediction": top,                                   # "Home Win" | "Draw" | "Away Win"
        "probabilities": {"home": num(probs.get("Home Win", 0)), "draw": num(draw), "away": num(probs.get("Away Win", 0))},
        "confidence": num(probs[top]),
        "draw_risk": "high" if draw > 0.30 else "moderate" if draw > 0.20 else "low",
        "form": {"home": form_json(hs), "away": form_json(as_)},
    })
matches.sort(key=lambda m: (m["date"] or "", m["time_uk"] or ""))
# Only the next few games are published: the page shows the next 5, the extra ones are a buffer so it never runs short
# while games kick off between two runs.
matches = matches[:PUBLISH_NEXT]
for s in skipped:
    print("  skipped:", s)

out = {
    "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "season": SEASON,
    "model": {"name": best_name, "probability_model": prob_name, "accuracy": comparison[0]["accuracy"], "train_matches": int(len(train)),
              "test_matches": int(len(test)), "comparison": comparison},
    "matches": matches,
    "skipped": skipped,
}
with open(OUT_PATH, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)
print(f"Wrote {OUT_PATH}: {len(matches)} fixtures")