"""
train_digital_twins.py
───────────────────────
Trains one Isolation Forest Digital Twin per user.
Each twin learns that user's unique behavioral envelope.
"""
import pandas as pd
import joblib
import os
from sklearn.ensemble import IsolationForest

# ── Load processed features ───────────────────────────────────────────────────
df = pd.read_csv("processed_features.csv")

feature_cols = [c for c in df.columns if c not in ("user_id", "fraud")]

os.makedirs("digital_twins", exist_ok=True)

users = sorted(df["user_id"].unique())
print(f"Training Digital Twins for {len(users)} users...")

for i, user_id in enumerate(users):

    user_data = df[df["user_id"] == user_id]

    # Train ONLY on normal transactions for that user
    # (so the twin truly learns what "normal" looks like for this person)
    normal_data = user_data[user_data["fraud"] == 0][feature_cols]

    if len(normal_data) < 10:
        print(f"  ⚠️  User {user_id}: insufficient normal data ({len(normal_data)} rows), skipping")
        continue

    # contamination = expected fraction of anomalies the forest should tolerate
    # Set to 0.05 matching our 5% fraud rate in the dataset
    model = IsolationForest(
        n_estimators=150,
        contamination=0.05,
        max_samples="auto",
        random_state=42,
        n_jobs=-1,
    )

    model.fit(normal_data)

    joblib.dump(model, f"digital_twins/user_{user_id}.pkl")

    if (i + 1) % 20 == 0 or (i + 1) == len(users):
        print(f"  ✅ {i + 1}/{len(users)} twins trained")

print(f"\n✅ All Digital Twins saved to digital_twins/")
print(f"   Each twin is ~{os.path.getsize(f'digital_twins/user_0.pkl') // 1024} KB")