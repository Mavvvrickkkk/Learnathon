import streamlit as st
import numpy as np
from fraud_engine import detect_fraud

st.set_page_config(
    page_title="Fraud Detection — Behavioral Digital Twin",
    page_icon="🛡️",
    layout="centered",
)

st.title("🛡️ Behavioral Digital Twin Fraud Detection")
st.caption("Dual-layer anomaly detection: Isolation Forest + Autoencoder")

st.divider()

# ── Input form ───────────────────────────────────────────────────────────────
with st.form("transaction_form"):
    st.subheader("Transaction Details")

    col1, col2 = st.columns(2)
    with col1:
        user_id = st.number_input("User ID", min_value=0, step=1, format="%d")
        amount  = st.number_input("Amount (Rs)", min_value=0.0, step=100.0)
        hour    = st.number_input("Hour of Day (0-23)", min_value=0, max_value=23, step=1)
    with col2:
        lat    = st.number_input("Latitude",  value=15.0,  format="%.4f")
        lon    = st.number_input("Longitude", value=80.0,  format="%.4f")
        device = st.selectbox("Device", options=[0, 1], format_func=lambda x: "Mobile" if x == 0 else "Laptop")

    submitted = st.form_submit_button("Analyse Transaction", use_container_width=True)

# ── Results ──────────────────────────────────────────────────────────────────
if submitted:
    with st.spinner("Running dual-layer fraud analysis..."):
        try:
            # Engineer the same derived features used during training
            # Must match feature_engineering.py exactly:
            # features = [amount, hour, lat, lon, device, is_night, log_amount, geo_distance]
            is_night   = 1 if int(hour) <= 5 else 0
            log_amount = float(np.log1p(amount))
            geo_dist   = float(np.sqrt((lat - 20.5) ** 2 + (lon - 78.9) ** 2))

            transaction = [
                float(amount),
                float(hour),
                float(lat),
                float(lon),
                float(device),
                float(is_night),
                log_amount,
                geo_dist,
            ]

            result, score, reasons = detect_fraud(user_id, transaction)

        except FileNotFoundError as e:
            st.error(f"Error: {e}")
            st.stop()
        except Exception as e:
            st.error(f"Detection error: {e}")
            st.stop()

    st.divider()

    # Status banner
    if result == "FRAUD":
        st.error("FRAUD DETECTED - Transaction Blocked")
        action_msg = "Immediate action: Block transaction and notify customer"
    elif result == "REVIEW":
        st.warning("SUSPICIOUS - Step-up Authentication Required")
        action_msg = "Request OTP or biometric verification before proceeding"
    else:
        st.success("NORMAL - Transaction Approved")
        action_msg = "Transaction is within expected behavioral boundaries"

    # Risk score metrics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Risk Score", f"{score * 100:.1f}%")
    with col2:
        st.metric("Decision", result)
    with col3:
        st.metric("User ID", int(user_id))

    # Risk progress bar
    st.write("**Risk Level:**")
    st.progress(float(score))
    st.caption(f"0% = Completely normal  |  100% = Definite fraud  |  Current: {score * 100:.1f}%")

    st.info(action_msg)

    # Explanation
    st.divider()
    st.subheader("AI Explanation")
    for i, reason in enumerate(reasons, 1):
        st.write(f"**{i}.** {reason}")

    # Technical details for viva
    with st.expander("Technical Details"):
        st.json({
            "user_id":    int(user_id),
            "result":     result,
            "risk_score": score,
            "layer_1":    "Isolation Forest (Behavioral Digital Twin)",
            "layer_2":    "Autoencoder (Global Reconstruction Error)",
            "features_sent": {
                "amount":       float(amount),
                "hour":         int(hour),
                "lat":          float(lat),
                "lon":          float(lon),
                "device":       "Mobile" if device == 0 else "Laptop",
                "is_night":     bool(is_night),
                "log_amount":   round(log_amount, 4),
                "geo_distance": round(geo_dist, 4),
            }
        })