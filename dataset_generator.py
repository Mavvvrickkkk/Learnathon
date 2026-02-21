"""
dataset_generator.py
─────────────────────
Generates synthetic industrial transaction data with realistic fraud patterns.

Key fix: Removed device=2 as a fraud-exclusive signal. The model should learn
fraud from COMBINATIONS of anomalies (amount + location + time), not a single
trivially detectable feature.
"""
import pandas as pd
import numpy as np
import random
from faker import Faker

fake = Faker()
random.seed(42)
np.random.seed(42)

NUM_USERS     = 200
TXNS_PER_USER = 300
FRAUD_RATE    = 0.05   # 5% of transactions are fraudulent

data = []

for user_id in range(NUM_USERS):

    # Each user has a home location and typical spending profile
    home_lat    = random.uniform(12, 28)       # India latitude range
    home_lon    = random.uniform(68, 88)       # India longitude range
    avg_amount  = random.randint(200, 5000)    # typical transaction size
    pref_device = random.choice([0, 1])        # user's preferred device

    for i in range(TXNS_PER_USER):

        fraud = 0

        if random.random() < FRAUD_RATE:
            # ── Fraudulent transaction ──────────────────────────────────────
            # Fraud = unusual COMBINATION of signals, not a single magic value

            fraud_type = random.choice(["large_amount", "foreign_location", "odd_hours", "combined"])

            if fraud_type == "large_amount":
                amount = random.randint(int(avg_amount * 5), int(avg_amount * 20))
                hour   = random.randint(8, 22)                    # normal hours
                lat    = home_lat + random.uniform(-0.5, 0.5)     # near home
                lon    = home_lon + random.uniform(-0.5, 0.5)
                device = random.choice([0, 1])                    # normal device

            elif fraud_type == "foreign_location":
                amount = np.random.normal(avg_amount, avg_amount * 0.3)  # normal amount
                hour   = random.randint(8, 22)
                lat    = random.uniform(-60, 60)                  # anywhere in world
                lon    = random.uniform(-180, 180)
                device = random.choice([0, 1])

            elif fraud_type == "odd_hours":
                amount = random.randint(int(avg_amount * 2), int(avg_amount * 5))
                hour   = random.randint(0, 5)                     # late night
                lat    = home_lat + random.uniform(-0.2, 0.2)
                lon    = home_lon + random.uniform(-0.2, 0.2)
                device = 1 - pref_device                          # unusual device

            else:  # combined — all signals are suspicious
                amount = random.randint(int(avg_amount * 8), int(avg_amount * 25))
                hour   = random.randint(0, 4)
                lat    = random.uniform(-60, 60)
                lon    = random.uniform(-180, 180)
                device = 1 - pref_device

            fraud = 1

        else:
            # ── Normal transaction ──────────────────────────────────────────
            amount = max(10, np.random.normal(avg_amount, avg_amount * 0.25))
            hour   = int(np.clip(np.random.normal(14, 3), 7, 23))  # peak daytime
            lat    = home_lat + random.uniform(-0.15, 0.15)
            lon    = home_lon + random.uniform(-0.15, 0.15)

            # Occasionally use non-preferred device (perfectly normal)
            device = pref_device if random.random() > 0.15 else 1 - pref_device

        data.append([
            user_id,
            round(float(amount), 2),
            int(hour),
            round(float(lat), 6),
            round(float(lon), 6),
            int(device),
            fraud,
        ])

df = pd.DataFrame(data, columns=[
    "user_id", "amount", "hour", "lat", "lon", "device", "fraud"
])

df.to_csv("industrial_transactions.csv", index=False)

fraud_count = df["fraud"].sum()
print(f"✅ Dataset created: {len(df):,} transactions")
print(f"   Users: {NUM_USERS} | Normal: {len(df) - fraud_count:,} | Fraud: {fraud_count:,} ({fraud_count/len(df)*100:.1f}%)")