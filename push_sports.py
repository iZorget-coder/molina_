# push_sports.py - publishes sports_predictions.json to Firestore: sports/premier_league
import json
import os
import sys

import firebase_admin
from firebase_admin import credentials, firestore

path = sys.argv[1] if len(sys.argv) > 1 else "sports_predictions.json"
with open(path, encoding="utf-8") as f:
    data = json.load(f)

firebase_admin.initialize_app(credentials.Certificate(json.loads(os.environ["FIREBASE_SERVICE_ACCOUNT"])))
db = firestore.client()

data["generated_at_iso"] = data.get("generated_at")
data["generated_at"] = firestore.SERVER_TIMESTAMP      # the page reads this as a Timestamp
db.collection("sports").document("premier_league").set(data)      # whole document replaced: old fixtures never linger
print(f"[ok] sports/premier_league <- {len(data.get('matches', []))} fixtures")