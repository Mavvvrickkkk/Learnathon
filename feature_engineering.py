"""
feature_engineering.py
───────────────────────
Preprocesses raw transactions and engineers additional features.
Saves the scaler and a global PCA for consistent visualization across users.
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import joblib

# ── Load raw data ─────────────────────────────────────────────────────────────
df = pd.read_csv("industrial_transactions.csv")

print(f"Loaded {len(df):,} transactions for {df['user_id'].nunique()} users")

# ── Feature engineering — add derived features ────────────────────────────────
# 1. Is it a night-time transaction? (midnight to 5 AM = suspicious)
df["is_night"] = ((df["hour"] >= 0) & (df["hour"] <= 5)).astype(int)

# 2. Amount log-transform (reduces skew from large fraud amounts)
df["log_amount"] = np.log1p(df["amount"])

# 3. Distance from India center (lat=20.5, lon=78.9) — rough geographic anomaly
df["geo_distance"] = np.sqrt(
    (df["lat"] - 20.5) ** 2 + (df["lon"] - 78.9) ** 2
)

# ── Select features for model ─────────────────────────────────────────────────
feature_cols = ["amount", "hour", "lat", "lon", "device", "is_night", "log_amount", "geo_distance"]

features = df[feature_cols]

# ── Scale features ────────────────────────────────────────────────────────────
scaler = StandardScaler()
scaled = scaler.fit_transform(features)

joblib.dump(scaler, "scaler.pkl")
print(f"✅ Scaler saved → scaler.pkl  (features: {feature_cols})")

# ── Save processed dataset ────────────────────────────────────────────────────
scaled_df = pd.DataFrame(scaled, columns=feature_cols)
scaled_df["user_id"] = df["user_id"].values
scaled_df["fraud"]   = df["fraud"].values

scaled_df.to_csv("processed_features.csv", index=False)
print("✅ Processed features saved → processed_features.csv")

# ── Fit a GLOBAL PCA for consistent visualization across all users ─────────────
# This ensures the behavior space is comparable between users in the dashboard
pca = PCA(n_components=2, random_state=42)
pca.fit(scaled)

joblib.dump(pca, "global_pca.pkl")
print(f"✅ Global PCA saved → global_pca.pkl")
print(f"   Explained variance ratio: {pca.explained_variance_ratio_}")