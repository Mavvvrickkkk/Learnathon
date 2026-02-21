"""
train_autoencoder.py
────────────────────
Trains the global autoencoder on NORMAL transactions only.
Saves the model and calibrates the MSE threshold dynamically.
"""
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping
import joblib

# ── Load preprocessed features ───────────────────────────────────────────────
df = pd.read_csv("processed_features.csv")

# ── CRITICAL FIX: train ONLY on normal (non-fraud) transactions ──────────────
# Training on fraud data corrupts the autoencoder's ability to detect anomalies.
normal_df = df[df["fraud"] == 0]
X = normal_df.iloc[:, :-2].values   # drop user_id and fraud columns

print(f"Training on {len(X):,} normal transactions "
      f"(excluded {len(df) - len(X):,} fraud rows)")

# ── Build autoencoder ─────────────────────────────────────────────────────────
input_dim = X.shape[1]

model = tf.keras.Sequential([
    layers.Input(shape=(input_dim,)),

    # Encoder
    layers.Dense(32, activation="relu"),
    layers.BatchNormalization(),
    layers.Dropout(0.1),
    layers.Dense(16, activation="relu"),
    layers.Dense(8,  activation="relu"),    # bottleneck

    # Decoder
    layers.Dense(16, activation="relu"),
    layers.Dense(32, activation="relu"),
    layers.BatchNormalization(),
    layers.Dense(input_dim, activation="linear"),  # reconstruct original
], name="autoencoder")

model.compile(optimizer="adam", loss="mse")
model.summary()

# ── Train with early stopping ─────────────────────────────────────────────────
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True,
    verbose=1,
)

history = model.fit(
    X, X,
    epochs=100,
    batch_size=64,
    validation_split=0.1,
    callbacks=[early_stop],
    verbose=1,
)

print(f"\nTraining stopped at epoch {len(history.history['loss'])}")

# ── Save model ────────────────────────────────────────────────────────────────
model.save("autoencoder.keras")
print("✅ Autoencoder saved → autoencoder.keras")

# ── Calibrate detection threshold dynamically ─────────────────────────────────
# Threshold = mean reconstruction error + 2 standard deviations on normal data
reconstructed = model.predict(X, verbose=0)
mse_scores = np.mean((X - reconstructed) ** 2, axis=1)

threshold = float(np.mean(mse_scores) + 2 * np.std(mse_scores))

# Save threshold so fraud_engine.py can load it at runtime
import json
with open("autoencoder_threshold.json", "w") as f:
    json.dump({"threshold": threshold}, f, indent=2)

print(f"✅ MSE threshold calibrated: {threshold:.6f} → saved to autoencoder_threshold.json")
print(f"   (Training MSE mean={np.mean(mse_scores):.6f}, std={np.std(mse_scores):.6f})")