"""
digital_twin_visualization.py
──────────────────────────────
Visualizes each user's behavioral Digital Twin boundary in 2D PCA space.

Key fix: Uses a GLOBAL PCA (fit on all users' data) so the behavior space
is consistent and comparable across users — not re-fitted per user.
"""
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

st.set_page_config(page_title="Digital Twin Visualization", page_icon="🧬", layout="wide")

# ── Load global models ────────────────────────────────────────────────────────
@st.cache_resource
def load_globals():
    df     = pd.read_csv("processed_features.csv")
    scaler = joblib.load("scaler.pkl")
    pca    = joblib.load("global_pca.pkl")
    return df, scaler, pca

df, scaler, pca = load_globals()

feature_cols = ["amount", "hour", "lat", "lon", "device", "is_night", "log_amount", "geo_distance"]

st.title("🧬 Behavioral Digital Twin — Visualization")
st.caption("Each user's normal behavior envelope, visualized in 2D behavioral space using global PCA")

# ── Sidebar controls ──────────────────────────────────────────────────────────
st.sidebar.header("Controls")
user_id   = st.sidebar.selectbox("Select User", sorted(df["user_id"].unique()))
show_grid = st.sidebar.checkbox("Show decision grid", value=True)

# ── Load user data and Digital Twin ──────────────────────────────────────────
user_data    = df[df["user_id"] == user_id]
feature_cols_present = [c for c in feature_cols if c in user_data.columns]
X            = user_data[feature_cols_present].values
fraud_labels = user_data["fraud"].values

model_path = f"digital_twins/user_{user_id}.pkl"
if not os.path.exists(model_path):
    st.error(f"Digital Twin not found for user {user_id}. Run train_digital_twins.py first.")
    st.stop()

twin        = joblib.load(model_path)
predictions = twin.predict(X)          # 1 = normal, -1 = anomaly

# ── Project to 2D using GLOBAL PCA ───────────────────────────────────────────
X_pca = pca.transform(X)

normal_mask  = predictions == 1
anomaly_mask = predictions == -1

# ── Plot ──────────────────────────────────────────────────────────────────────
col1, col2 = st.columns([3, 1])

with col1:
    fig, ax = plt.subplots(figsize=(9, 6))

    # Decision boundary background
    if show_grid:
        x_min, x_max = X_pca[:, 0].min() - 1, X_pca[:, 0].max() + 1
        y_min, y_max = X_pca[:, 1].min() - 1, X_pca[:, 1].max() + 1
        xx, yy = np.meshgrid(
            np.linspace(x_min, x_max, 200),
            np.linspace(y_min, y_max, 200),
        )
        # Inverse PCA to get original feature space for isolation forest
        grid_original = pca.inverse_transform(np.c_[xx.ravel(), yy.ravel()])
        Z = twin.predict(grid_original).reshape(xx.shape)
        ax.contourf(xx, yy, Z, alpha=0.08, cmap="RdYlGn", levels=[-1.5, 0, 1.5])
        ax.contour(xx, yy, Z, levels=[0], colors="gray", linewidths=1.5, linestyles="--")

    # Normal transactions
    ax.scatter(
        X_pca[normal_mask, 0], X_pca[normal_mask, 1],
        c="steelblue", alpha=0.5, s=25, label="Normal (Digital Twin predicts OK)"
    )
    # Anomalies detected by Digital Twin
    ax.scatter(
        X_pca[anomaly_mask, 0], X_pca[anomaly_mask, 1],
        c="tomato", alpha=0.8, s=60, marker="X", label="Anomaly (Digital Twin flags)"
    )
    # Actual fraud labels (ground truth)
    actual_fraud = fraud_labels == 1
    ax.scatter(
        X_pca[actual_fraud, 0], X_pca[actual_fraud, 1],
        facecolors="none", edgecolors="darkred", s=100, linewidths=1.5,
        label="Actual Fraud (ground truth)"
    )
    # Digital twin behavioral center
    center = np.mean(X_pca, axis=0)
    ax.scatter(*center, color="gold", s=300, marker="*", zorder=5, label="Digital Twin Core")

    ax.set_title(f"Behavioral Space — User {user_id}", fontsize=14, fontweight="bold")
    ax.set_xlabel(f"Dimension 1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)")
    ax.set_ylabel(f"Dimension 2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)

with col2:
    st.subheader("📊 Twin Stats")
    st.metric("Total Transactions", len(user_data))
    st.metric("Normal (predicted)", int(normal_mask.sum()))
    st.metric("Anomalies (predicted)", int(anomaly_mask.sum()),
              delta=f"{anomaly_mask.mean()*100:.1f}% of total", delta_color="inverse")
    st.metric("Actual Frauds", int(actual_fraud.sum()))

    precision = (
        np.logical_and(anomaly_mask, actual_fraud).sum() / anomaly_mask.sum()
        if anomaly_mask.sum() > 0 else 0
    )
    recall = (
        np.logical_and(anomaly_mask, actual_fraud).sum() / actual_fraud.sum()
        if actual_fraud.sum() > 0 else 0
    )
    st.metric("Detection Precision", f"{precision:.0%}")
    st.metric("Detection Recall", f"{recall:.0%}")

    st.caption(f"Twin center: [{center[0]:.2f}, {center[1]:.2f}]")

# ── Test new transaction ──────────────────────────────────────────────────────
st.divider()
st.subheader("🧪 Plot a New Transaction")

col_a, col_b, col_c = st.columns(3)
with col_a:
    t_amount = st.number_input("Amount (₹)", value=500.0)
    t_hour   = st.number_input("Hour", min_value=0, max_value=23, value=14)
with col_b:
    t_lat    = st.number_input("Latitude",  value=15.0, format="%.4f")
    t_lon    = st.number_input("Longitude", value=80.0, format="%.4f")
with col_c:
    t_device = st.selectbox("Device", [0, 1], format_func=lambda x: "Mobile" if x == 0 else "Laptop")

if st.button("📍 Plot Transaction on Behavior Space"):
    # Engineer same features as training
    is_night   = 1 if t_hour <= 5 else 0
    log_amount = np.log1p(t_amount)
    geo_dist   = np.sqrt((t_lat - 20.5)**2 + (t_lon - 78.9)**2)

    raw = np.array([[t_amount, t_hour, t_lat, t_lon, t_device, is_night, log_amount, geo_dist]])
    scaled_new = scaler.transform(raw)
    pca_new    = pca.transform(scaled_new)
    prediction = twin.predict(scaled_new)[0]

    label = "🔴 ANOMALY" if prediction == -1 else "🟢 NORMAL"
    st.write(f"**Result:** {label}")

    fig2, ax2 = plt.subplots(figsize=(7, 5))
    ax2.scatter(X_pca[normal_mask, 0],  X_pca[normal_mask, 1],  c="steelblue", alpha=0.3, s=20)
    ax2.scatter(X_pca[anomaly_mask, 0], X_pca[anomaly_mask, 1], c="tomato",    alpha=0.5, s=40, marker="X")
    color = "red" if prediction == -1 else "lime"
    ax2.scatter(pca_new[0, 0], pca_new[0, 1], c=color, s=300, marker="*", zorder=10, label=f"New Transaction ({label})")
    ax2.legend()
    ax2.set_title(f"New Transaction in User {user_id}'s Behavior Space")
    ax2.grid(True, alpha=0.3)
    st.pyplot(fig2)