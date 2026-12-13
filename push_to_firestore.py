# push_to_firestore.py
import firebase_admin
from firebase_admin import credentials, firestore
from google.cloud.firestore_v1.field_path import FieldPath
from google.cloud.firestore_v1.query import Query
import json
import os
import pandas as pd

# Load the service account from the environment variable
service_account_info = json.loads(os.environ["FIREBASE_SERVICE_ACCOUNT"])
cred = credentials.Certificate(service_account_info)
firebase_admin.initialize_app(cred)

db = firestore.client()

# Which run produced the file: "dawn" (the 03:17 SAST daily forecast, predictions.json) or an intraday
# update ("london" / "newyork" / "evening", predictions_<slot>.json).
SLOT = os.environ.get("RUN_SLOT", "dawn").strip().lower()
if SLOT not in ("dawn", "london", "fxny", "gold", "newyork", "evening"):
    raise SystemExit(f"[error] unknown RUN_SLOT '{SLOT}'")
PRED_FILE = "predictions.json" if SLOT == "dawn" else f"predictions_{SLOT}.json"

# Load the predictions produced by market data.py
with open(PRED_FILE, "r") as f:
    predictions = json.load(f)
print(f"[info] slot '{SLOT}' - read {PRED_FILE} ({len(predictions)} markets)")

DAILY_FILES = {
    "SPX":    "SP500_1d_data.csv",
    "NDX":    "NASDAQ_1d_data.csv",
    "DJI":    "DOW_1d_data.csv",
    "XAUUSD": "XAUUSD_1d_data.csv",
    "EURUSD": "EURUSD_1d_data.csv",
    "USDCAD": "USDCAD_1d_data.csv",
    "USDCHF": "USDCHF_1d_data.csv",
    "BTCUSD": "BTCUSD_1d_data.csv",
}

HOURLY_FILES = {
    "SPX":    "SP500_index_H1.csv",
    "NDX":    "NASDAQ100_index_H1.csv",
    "DJI":    "DOW_index_H1.csv",
    "XAUUSD": "XAUUSD_H1.csv",
    "EURUSD": "EURUSD_H1.csv",
    "USDCAD": "USDCAD_H1.csv",
    "USDCHF": "USDCHF_H1.csv",
    "BTCUSD": "BTCUSD_H1.csv",
}


def _load_sorted(path, time_col, n, max_gap_days):
    """Return the newest n rows of a CSV, ordered earliest -> latest.

    The row order inside a CSV is NOT trusted. Some files are stored
    newest-first (DOW, S&P 500) and have extra rows appended at the bottom,
    others are oldest-first (NASDAQ, Gold). Whatever the layout, this:
      1. parses the time column,
      2. drops rows with an unreadable time,
      3. removes duplicate timestamps (keeps the last copy in the file),
      4. sorts from earliest to latest,
      5. keeps the last n rows (= the n most recent candles).
    """
    df = pd.read_csv(path)
    df["_t"] = pd.to_datetime(df[time_col], errors="coerce", utc=True)
    df = (
        df.dropna(subset=["_t"])
          .drop_duplicates(subset="_t", keep="last")
          .sort_values("_t", kind="stable")
          .tail(n)
          .reset_index(drop=True)
    )

    # Sanity check: warn if the window is not one continuous recent run
    if len(df) > 1:
        biggest_gap = df["_t"].diff().dropna().max()
        if biggest_gap > pd.Timedelta(days=max_gap_days):
            print(
                f"[warn] {path}: gap of {biggest_gap} inside the last {n} rows "
                f"({df['_t'].iloc[0]} -> {df['_t'].iloc[-1]}). "
                "The CSV is probably missing recent data."
            )
    return df


def daily_candles(symbol, n=100):
    path = DAILY_FILES.get(symbol)
    if not path or not os.path.exists(path):
        print(f"[warn] No daily CSV for {symbol} ({path})")
        return []
    df = _load_sorted(path, "Date", n, max_gap_days=14)
    out = []
    for _, row in df.iterrows():
        try:
            out.append({
                "date":  row["_t"].strftime("%Y-%m-%d"),
                "open":  float(row["Open"]),
                "high":  float(row["High"]),
                "low":   float(row["Low"]),
                "close": float(row["Close"]),
            })
        except (KeyError, ValueError) as e:
            print(f"[warn] {path} bad row: {e}")
    return out


def hourly_candles(symbol, n=200):
    path = HOURLY_FILES.get(symbol)
    if not path or not os.path.exists(path):
        print(f"[warn] No hourly CSV for {symbol} ({path})")
        return []
    df = _load_sorted(path, "timestamp", n, max_gap_days=5)
    out = []
    for _, row in df.iterrows():
        try:
            out.append({
                "time":  str(row["timestamp"]),
                "open":  float(row["open"]),
                "high":  float(row["high"]),
                "low":   float(row["low"]),
                "close": float(row["close"]),
            })
        except (KeyError, ValueError) as e:
            print(f"[warn] {path} bad row: {e}")
    return out


def _check_order(symbol, name, candles, key):
    """Make sure a candle list really runs earliest -> latest."""
    if not candles:
        return
    stamps = [pd.Timestamp(c[key]) for c in candles]
    if stamps != sorted(stamps):
        raise SystemExit(f"[error] {symbol} {name} candles are not in ascending order")
    print(f"[ok] {symbol} {name}: {len(candles)} candles, {candles[0][key]} -> {candles[-1][key]}")


if SLOT == "dawn":
    for symbol in predictions:
        predictions[symbol]["candles"] = daily_candles(symbol, 100)
        predictions[symbol]["candlesH1"] = hourly_candles(symbol, 50)
        _check_order(symbol, "daily",  predictions[symbol]["candles"],   "date")
        _check_order(symbol, "hourly", predictions[symbol]["candlesH1"], "time")

if not predictions:
    if SLOT != "dawn":
        print(f"[info] the {SLOT} update has no fresh markets (weekend / stale data) - nothing to push")
        raise SystemExit(0)
    raise SystemExit("[error] predictions.json is empty - the model produced no markets, nothing to push")

# Bitcoin trades on weekends, so its latest daily date can be later than the other markets'.
# The document id follows the weekday markets so a weekend doesn't shift it.
_weekday_dates = [p["date"] for k, p in predictions.items() if k != "BTCUSD" and p.get("date")]
data_date = max(_weekday_dates) if _weekday_dates else next(iter(predictions.values()))["date"]

doc_ref = db.collection("daily_predictions").document(data_date)
if SLOT == "dawn":
    # merge=True: re-running the daily forecast must never wipe the intraday updates already stored on this day
    doc_ref.set({
        "predictions": predictions,
        "generated_at": firestore.SERVER_TIMESTAMP,
    }, merge=True)
else:
    # an intraday update lives next to the daily forecast: daily_predictions/<day>.updates.<slot>
    # (the daily "predictions" map and its generated_at are left exactly as the 03:17 run wrote them)
    if not doc_ref.get().exists:
        raise SystemExit(f"[error] daily_predictions/{data_date} does not exist yet - the daily run has to come first")
    doc_ref.set({
        "updates": {SLOT: {"predictions": predictions, "generated_at": firestore.SERVER_TIMESTAMP}},
    }, merge=True)

print(f"Wrote daily_predictions/{data_date}" + ("" if SLOT == "dawn" else f" (updates.{SLOT})"))

# ---- public landing-page summary: the PREVIOUS day's daily call for SPX / NDX / DJI (delayed on purpose) ----
# landing/summary is readable by anyone (see the Firestore rules); it holds only direction + confidence, never today's call.
if SLOT == "dawn":
    try:
        prev_docs = list(db.collection("daily_predictions")
                         .where(FieldPath.document_id(), "<", db.collection("daily_predictions").document(data_date))   # a document-id filter needs a reference, not a string
                         .order_by(FieldPath.document_id(), direction=Query.DESCENDING)
                         .limit(1).stream())
        if prev_docs:
            prev_preds = (prev_docs[0].to_dict() or {}).get("predictions") or {}
            picks = {}
            for key in ("SPX", "NDX", "DJI"):
                p = prev_preds.get(key) or {}
                bias = str(p.get("bias") or "").upper()
                if bias in ("UP", "DOWN", "CONSOLIDATION") and isinstance(p.get("confidence"), (int, float)):
                    picks[key] = {"bias": bias, "confidence": round(float(p["confidence"]), 2)}
            if picks:
                db.collection("landing").document("summary").set({
                    "date": prev_docs[0].id,
                    "markets": picks,
                    "updated_at": firestore.SERVER_TIMESTAMP,
                })
                print(f"Wrote landing/summary from {prev_docs[0].id}: {picks}")
    except Exception as e:                       # cosmetic; never fail the forecast push for it
        print(f"[warn] landing summary skipped: {e}")
print(f"Daily candles: {[len(v.get('candles', [])) for v in predictions.values()]}")
print(f"Hourly candles: {[len(v.get('candlesH1', [])) for v in predictions.values()]}")