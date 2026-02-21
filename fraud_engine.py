import joblib
import tensorflow as tf
import numpy as np
import os

# ── Load global models once at startup ──────────────────────────────────────
scaler = joblib.load("scaler.pkl")
autoencoder = tf.keras.models.load_model("autoencoder.keras")

# ── Cache per-user Digital Twin models (avoid reloading from disk each call) ─
twin_cache = {}

# ── Autoencoder threshold: set at 2-sigma above training reconstruction error ─
# Compute dynamically if you have access to training data, else use calibrated value
AUTOENCODER_THRESHOLD = 0.05   # Update this after running calibrate_threshold()

def calibrate_threshold(X_normal):
    """
    Call once after training to set the MSE threshold dynamically.
    Pass in the scaled normal-only training data (numpy array).
    """
    global AUTOENCODER_THRESHOLD
    reconstructed = autoencoder.predict(X_normal, verbose=0)
    mse_scores = np.mean((X_normal - reconstructed) ** 2, axis=1)
    AUTOENCODER_THRESHOLD = float(np.mean(mse_scores) + 2 * np.std(mse_scores))
    print(f"[Calibration] Autoencoder threshold set to {AUTOENCODER_THRESHOLD:.4f}")
    return AUTOENCODER_THRESHOLD


def _load_twin(user_id: int):
    """Load and cache a user's Digital Twin Isolation Forest model."""
    if user_id not in twin_cache:
        model_path = f"digital_twins/user_{user_id}.pkl"
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"No Digital Twin found for user {user_id}. "
                "Run train_digital_twins.py first."
            )
        twin_cache[user_id] = joblib.load(model_path)
    return twin_cache[user_id]


def detect_fraud(user_id, transaction):
    """
    Detect fraud for a given transaction.

    Parameters
    ----------
    user_id     : int   – The user's ID
    transaction : list  – [amount, hour, lat, lon, device]

    Returns
    -------
    result      : str   – "FRAUD" | "REVIEW" | "NORMAL"
    fraud_score : float – 0.0 to 1.0 (higher = more suspicious)
    reasons     : list  – Human-readable explanation strings
    """
    user_id = int(user_id)

    # ── Scale features ───────────────────────────────────────────────────────
    scaled = scaler.transform([transaction])

    # ── Layer 1: Behavioral Digital Twin (Isolation Forest) ──────────────────
    twin = _load_twin(user_id)
    iso_score = twin.predict(scaled)[0]          # 1 = normal, -1 = anomaly
    iso_decision = twin.decision_function(scaled)[0]   # raw distance score

    # ── Layer 2: Global Autoencoder reconstruction error ─────────────────────
    reconstructed = autoencoder.predict(scaled, verbose=0)
    mse = float(np.mean((scaled - reconstructed) ** 2))

    # ── Per-feature reconstruction error (for explanation) ───────────────────
    feature_names = ["amount", "hour", "latitude", "longitude", "device", "is_night", "log_amount", "geo_distance"]
    feature_errors = np.abs(scaled - reconstructed)[0]
    top_features = [
        feature_names[i]
        for i in np.argsort(feature_errors)[::-1][:2]
    ]

    # ── Combine scores with weighted ensemble ─────────────────────────────────
    fraud_score = 0.0
    reasons = []

    if iso_score == -1:
        # Normalise isolation score contribution (0.0–0.5)
        contribution = min(0.5, 0.5 * (1 - (iso_decision + 0.5)))
        fraud_score += contribution
        reasons.append(
            f"Behavior deviates significantly from your normal pattern "
            f"(Digital Twin confidence: {contribution:.0%})"
        )

    if mse > AUTOENCODER_THRESHOLD:
        # Normalise autoencoder contribution (0.0–0.5)
        contribution = min(0.5, 0.5 * (mse / (AUTOENCODER_THRESHOLD * 2)))
        fraud_score += contribution
        reasons.append(
            f"Deep learning model detected structural anomaly "
            f"(reconstruction error {mse:.4f} vs threshold {AUTOENCODER_THRESHOLD:.4f})"
        )
        reasons.append(
            f"Most anomalous features: {', '.join(top_features)}"
        )

    fraud_score = min(fraud_score, 1.0)

    # ── 3-tier decision ───────────────────────────────────────────────────────
    if fraud_score >= 0.7:
        result = "FRAUD"
    elif fraud_score >= 0.3:
        result = "REVIEW"           # Step-up authentication recommended
    else:
        result = "NORMAL"
        reasons = ["All behavioral signals within normal range for this user."]

    return result, round(fraud_score, 4), reasons