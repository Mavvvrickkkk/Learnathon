"""
user_patterns.py
─────────────────
User Behavioral Pattern Analysis dashboard.
Shows distribution of amount, time, location, device, and fraud breakdown per user.
"""
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

st.set_page_config(page_title="User Pattern Analysis", page_icon="📊", layout="wide")

# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    return pd.read_csv("industrial_transactions.csv")

df = load_data()

st.title("📊 User Behavioral Pattern Analysis")
st.caption("Explore individual user transaction profiles — the foundation of each Digital Twin")

# ── User selector ─────────────────────────────────────────────────────────────
user_id   = st.selectbox("Select User ID", sorted(df["user_id"].unique()))
user_data = df[df["user_id"] == user_id]

# ── Summary metrics ───────────────────────────────────────────────────────────
st.divider()
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Total Transactions", len(user_data))
col2.metric("Avg Amount (₹)", f"{user_data['amount'].mean():,.0f}")
col3.metric("Peak Hour", f"{user_data['hour'].mode()[0]:02d}:00")
col4.metric("Fraud Count", int(user_data['fraud'].sum()))
col5.metric("Fraud Rate", f"{user_data['fraud'].mean()*100:.1f}%")

st.divider()

# ── Plots ─────────────────────────────────────────────────────────────────────
col_a, col_b = st.columns(2)

with col_a:
    # Amount distribution
    st.subheader("💰 Transaction Amount Distribution")
    fig, ax = plt.subplots(figsize=(5, 3))
    normal_amounts = user_data[user_data["fraud"] == 0]["amount"]
    fraud_amounts  = user_data[user_data["fraud"] == 1]["amount"]
    ax.hist(normal_amounts, bins=30, alpha=0.7, color="steelblue", label="Normal")
    ax.hist(fraud_amounts,  bins=30, alpha=0.9, color="tomato",    label="Fraud")
    ax.set_xlabel("Amount (₹)")
    ax.set_ylabel("Frequency")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)

with col_b:
    # Time of day distribution
    st.subheader("🕐 Transaction Time Pattern")
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.hist(user_data[user_data["fraud"] == 0]["hour"], bins=24, range=(0,24),
            alpha=0.7, color="steelblue", label="Normal")
    ax.hist(user_data[user_data["fraud"] == 1]["hour"], bins=24, range=(0,24),
            alpha=0.9, color="tomato", label="Fraud")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Frequency")
    ax.set_xticks(range(0, 24, 2))
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)

col_c, col_d = st.columns(2)

with col_c:
    # Location scatter
    st.subheader("📍 Transaction Locations")
    fig, ax = plt.subplots(figsize=(5, 3))
    normal_locs = user_data[user_data["fraud"] == 0]
    fraud_locs  = user_data[user_data["fraud"] == 1]
    ax.scatter(normal_locs["lon"], normal_locs["lat"],
               alpha=0.4, s=15, c="steelblue", label="Normal")
    ax.scatter(fraud_locs["lon"],  fraud_locs["lat"],
               alpha=0.9, s=50, c="tomato", marker="X", label="Fraud")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)

with col_d:
    # Device usage
    st.subheader("📱 Device Usage")
    fig, ax = plt.subplots(figsize=(5, 3))
    device_labels = {0: "Mobile", 1: "Laptop"}
    for fraud_val, color, label in [(0, "steelblue", "Normal"), (1, "tomato", "Fraud")]:
        subset = user_data[user_data["fraud"] == fraud_val]
        counts = subset["device"].value_counts().reindex([0, 1], fill_value=0)
        x = np.arange(len(counts))
        ax.bar(x + (0.2 if fraud_val == 1 else -0.2), counts.values,
               width=0.35, alpha=0.8, color=color, label=label)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Mobile", "Laptop"])
    ax.set_ylabel("Count")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    st.pyplot(fig)

# ── Raw data table ────────────────────────────────────────────────────────────
with st.expander("📋 View Raw Transactions"):
    display_df = user_data.copy()
    display_df["device"] = display_df["device"].map({0: "Mobile", 1: "Laptop"})
    display_df["fraud"]  = display_df["fraud"].map({0: "✅ Normal", 1: "🚨 Fraud"})
    st.dataframe(display_df.reset_index(drop=True), use_container_width=True)