"""
main_dashboard.py  ——  Unified Fraud Detection Dashboard
Premium dark-glass UI with animated components, live risk gauge,
real-time transaction stream simulation, and full Digital Twin visualization.
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import joblib
import os
import time
import json

# ══════════════════════════════════════════════════════════════════
# PAGE CONFIG + GLOBAL CSS
# ══════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="FraudShield — Behavioral Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif;
}

/* ── Background ── */
.stApp {
    background: #080c14;
    background-image:
        radial-gradient(ellipse at 10% 20%, rgba(0,200,150,0.04) 0%, transparent 50%),
        radial-gradient(ellipse at 90% 80%, rgba(255,60,60,0.04) 0%, transparent 50%);
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: rgba(10,16,28,0.95) !important;
    border-right: 1px solid rgba(0,200,150,0.15) !important;
}
[data-testid="stSidebar"] * { color: #c8d8e8 !important; }

/* ── Metric cards ── */
[data-testid="stMetric"] {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 12px;
    padding: 16px 20px !important;
    backdrop-filter: blur(10px);
}
[data-testid="stMetricValue"] {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 1.8rem !important;
    color: #e8f4f0 !important;
}
[data-testid="stMetricLabel"] { color: #6a8a7a !important; font-size: 0.75rem !important; letter-spacing: 0.1em; text-transform: uppercase; }

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #00c896, #00a07a) !important;
    color: #080c14 !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    letter-spacing: 0.05em;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.6rem 1.5rem !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 20px rgba(0,200,150,0.3) !important;
}

/* ── Form ── */
[data-testid="stForm"] {
    background: rgba(255,255,255,0.02);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 16px;
    padding: 24px !important;
}

/* ── Inputs ── */
input, select, textarea {
    background: rgba(255,255,255,0.05) !important;
    color: #e0eee8 !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 8px !important;
    font-family: 'JetBrains Mono', monospace !important;
}

/* ── Alerts ── */
.stAlert {
    border-radius: 10px !important;
    border-left: 4px solid !important;
}

/* ── Expander ── */
[data-testid="stExpander"] {
    background: rgba(255,255,255,0.02) !important;
    border: 1px solid rgba(255,255,255,0.06) !important;
    border-radius: 10px !important;
}

/* ── Progress bar ── */
[data-testid="stProgressBar"] > div { border-radius: 99px; }
[data-testid="stProgressBar"] { border-radius: 99px; background: rgba(255,255,255,0.06) !important; }

/* ── Tabs ── */
[data-testid="stTabs"] button {
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 500;
    color: #6a8a7a !important;
}
[data-testid="stTabs"] button[aria-selected="true"] {
    color: #00c896 !important;
    border-bottom-color: #00c896 !important;
}

/* ── Divider ── */
hr { border-color: rgba(255,255,255,0.06) !important; }

/* ── Dataframe ── */
[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }

/* ── Selectbox ── */
[data-testid="stSelectbox"] > div > div {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 8px !important;
}

/* ── Custom cards ── */
.fraud-card {
    background: rgba(255,50,50,0.08);
    border: 1px solid rgba(255,50,50,0.3);
    border-radius: 14px;
    padding: 20px 24px;
    margin: 12px 0;
}
.review-card {
    background: rgba(255,180,0,0.07);
    border: 1px solid rgba(255,180,0,0.3);
    border-radius: 14px;
    padding: 20px 24px;
    margin: 12px 0;
}
.normal-card {
    background: rgba(0,200,150,0.07);
    border: 1px solid rgba(0,200,150,0.3);
    border-radius: 14px;
    padding: 20px 24px;
    margin: 12px 0;
}
.stat-pill {
    display: inline-block;
    background: rgba(0,200,150,0.1);
    border: 1px solid rgba(0,200,150,0.2);
    border-radius: 99px;
    padding: 4px 14px;
    font-size: 0.8rem;
    color: #00c896;
    font-family: 'JetBrains Mono', monospace;
    margin: 3px;
}
.page-title {
    font-size: 2rem;
    font-weight: 700;
    color: #e8f4f0;
    letter-spacing: -0.02em;
    margin-bottom: 4px;
}
.page-sub {
    color: #4a6a5a;
    font-size: 0.9rem;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-bottom: 24px;
}
.section-label {
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: #3a5a4a;
    margin-bottom: 8px;
}
.reason-item {
    background: rgba(255,255,255,0.03);
    border-left: 3px solid #00c896;
    border-radius: 0 8px 8px 0;
    padding: 10px 16px;
    margin: 6px 0;
    color: #b0c8bc;
    font-size: 0.9rem;
}
.reason-item-warn {
    border-left-color: #ffb400;
    color: #d4a840;
}
.reason-item-danger {
    border-left-color: #ff3232;
    color: #e06060;
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════
# CACHED LOADERS
# ══════════════════════════════════════════════════════════════════

@st.cache_data
def load_raw():
    return pd.read_csv("industrial_transactions.csv")

@st.cache_data
def load_processed():
    return pd.read_csv("processed_features.csv")

@st.cache_resource
def load_scaler():
    return joblib.load("scaler.pkl")

@st.cache_resource
def load_pca():
    return joblib.load("global_pca.pkl")

@st.cache_resource
def load_twin(uid):
    p = f"digital_twins/user_{uid}.pkl"
    return joblib.load(p) if os.path.exists(p) else None

def load_threshold():
    try:
        with open("autoencoder_threshold.json") as f:
            return json.load(f)["threshold"]
    except Exception:
        return 0.05

FEATURE_COLS = ["amount","hour","lat","lon","device","is_night","log_amount","geo_distance"]

def engineer(amount, hour, lat, lon, device):
    return [
        float(amount), float(hour), float(lat), float(lon), float(device),
        1.0 if int(hour) <= 5 else 0.0,
        float(np.log1p(amount)),
        float(np.sqrt((lat-20.5)**2 + (lon-78.9)**2)),
    ]

plt.style.use("dark_background")

def dark_fig(w=8, h=5):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor("#0d1520")
    ax.set_facecolor("#0d1520")
    ax.tick_params(colors="#4a6a5a", labelsize=9)
    ax.spines[:].set_color("#1a2a3a")
    ax.grid(True, alpha=0.12, color="#2a3a4a")
    return fig, ax


# ══════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("""
    <div style="padding:16px 0 8px 0">
        <div style="font-size:1.5rem;font-weight:700;color:#00c896;letter-spacing:-0.02em">
            🛡️ FraudShield
        </div>
        <div style="font-size:0.72rem;color:#2a5a4a;text-transform:uppercase;
                    letter-spacing:0.1em;margin-top:2px">
            Behavioral Intelligence Platform
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    page = st.radio(
        "Navigation",
        ["🛡️  Fraud Detection", "📊  User Patterns", "🧬  Digital Twin Viz", "📡  Live Stream"],
        label_visibility="collapsed",
    )

    st.divider()

    st.markdown("""
    <div class="section-label">System Architecture</div>
    <div style="font-size:0.8rem;color:#3a6a5a;line-height:1.8">
        <span class="stat-pill">Layer 1</span> Isolation Forest<br>
        <span class="stat-pill">Layer 2</span> Autoencoder<br>
        <span class="stat-pill">Output</span> Ensemble Score
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # Quick system stats
    try:
        df_s = load_raw()
        total_users  = df_s["user_id"].nunique()
        total_txns   = len(df_s)
        fraud_pct    = df_s["fraud"].mean() * 100
        twins_exist  = len([f for f in os.listdir("digital_twins") if f.endswith(".pkl")]) if os.path.isdir("digital_twins") else 0
        st.markdown(f"""
        <div class="section-label" style="margin-top:8px">Dataset Stats</div>
        <div style="font-size:0.82rem;color:#4a7a6a;line-height:2.2;
                    font-family:'JetBrains Mono',monospace">
            Users &nbsp;&nbsp;&nbsp;&nbsp;&nbsp; {total_users:,}<br>
            Transactions {total_txns:,}<br>
            Fraud Rate &nbsp; {fraud_pct:.1f}%<br>
            Twins Loaded {twins_exist:,}
        </div>
        """, unsafe_allow_html=True)
    except Exception:
        st.caption("Run dataset_generator.py to load stats")


# ══════════════════════════════════════════════════════════════════
# PAGE 1 — FRAUD DETECTION
# ══════════════════════════════════════════════════════════════════

if page == "🛡️  Fraud Detection":

    st.markdown('<div class="page-title">Fraud Detection</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Real-time dual-layer transaction analysis</div>', unsafe_allow_html=True)

    col_form, col_results = st.columns([1, 1], gap="large")

    with col_form:
        st.markdown('<div class="section-label">Transaction Input</div>', unsafe_allow_html=True)

        with st.form("txn_form"):
            uid    = st.number_input("User ID",          min_value=0,  max_value=199, step=1,   value=5,    format="%d")
            amount = st.number_input("Amount (₹)",       min_value=0.0, step=100.0,  value=500.0)
            hour   = st.number_input("Hour of Day",      min_value=0,  max_value=23, step=1,    value=14)
            lat    = st.number_input("Latitude",         value=15.0,   format="%.4f")
            lon    = st.number_input("Longitude",        value=80.0,   format="%.4f")
            device = st.selectbox("Device",              [0, 1], format_func=lambda x: "📱 Mobile" if x==0 else "💻 Laptop")

            go = st.form_submit_button("▶  Analyse Transaction", use_container_width=True)

        # Quick test presets
        st.markdown('<div class="section-label" style="margin-top:20px">Quick Test Presets</div>', unsafe_allow_html=True)
        pc1, pc2 = st.columns(2)
        preset_normal = pc1.button("✅ Normal Case", use_container_width=True)
        preset_fraud  = pc2.button("🚨 Fraud Case",  use_container_width=True)

        if preset_normal:
            st.session_state["preset"] = "normal"
        if preset_fraud:
            st.session_state["preset"] = "fraud"

        if preset_normal:
            st.info("Test: User 5 | ₹500 | 14:00 | India location | Mobile")
        if preset_fraud:
            st.warning("Test: User 5 | ₹50,000 | 02:00 | Foreign location | Laptop")

    with col_results:
        st.markdown('<div class="section-label">Analysis Result</div>', unsafe_allow_html=True)

        run_analysis = go
        if run_analysis or preset_normal or preset_fraud:

            # Apply preset values if buttons clicked
            if preset_fraud:
                uid, amount, hour, lat, lon, device = 5, 50000.0, 2, -33.9, 151.2, 1
            elif preset_normal:
                uid, amount, hour, lat, lon, device = 5, 500.0, 14, 15.0, 80.0, 0

            with st.spinner(""):
                try:
                    from fraud_engine import detect_fraud
                    txn = engineer(amount, hour, lat, lon, device)
                    result, score, reasons = detect_fraud(uid, txn)
                    analysis_done = True
                except Exception as e:
                    st.error(f"Detection error: {e}")
                    analysis_done = False

            if analysis_done:
                # ── Animated risk gauge using matplotlib ──────────────────────
                fig, ax = plt.subplots(figsize=(5, 2.8), subplot_kw=dict(aspect="equal"))
                fig.patch.set_facecolor("#0d1520")
                ax.set_facecolor("#0d1520")

                # Background arc
                theta = np.linspace(np.pi, 0, 200)
                ax.plot(np.cos(theta)*0.85, np.sin(theta)*0.85,
                        color="#1a2a3a", linewidth=18, solid_capstyle="round")

                # Color gradient arc
                if score < 0.4:
                    arc_color = "#00c896"
                elif score < 0.7:
                    arc_color = "#ffb400"
                else:
                    arc_color = "#ff3232"

                theta_score = np.linspace(np.pi, np.pi - score * np.pi, 200)
                ax.plot(np.cos(theta_score)*0.85, np.sin(theta_score)*0.85,
                        color=arc_color, linewidth=18, solid_capstyle="round")

                # Needle
                needle_angle = np.pi - score * np.pi
                ax.annotate("", xy=(np.cos(needle_angle)*0.65, np.sin(needle_angle)*0.65),
                            xytext=(0, 0),
                            arrowprops=dict(arrowstyle="-|>", color="white",
                                           lw=2, mutation_scale=15))
                ax.plot(0, 0, "o", color="white", markersize=8, zorder=10)

                # Labels
                ax.text(0, 0.25, f"{score*100:.1f}%",
                        ha="center", va="center",
                        fontsize=26, fontweight="bold", color="white",
                        fontfamily="monospace")
                ax.text(0, -0.02, result,
                        ha="center", va="center",
                        fontsize=13, fontweight="600", color=arc_color)
                ax.text(-0.9, -0.08, "SAFE", ha="center", fontsize=8, color="#00c896")
                ax.text(0.9,  -0.08, "RISK", ha="center", fontsize=8, color="#ff3232")

                ax.set_xlim(-1.1, 1.1)
                ax.set_ylim(-0.25, 1.1)
                ax.axis("off")
                plt.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close()

                # ── Status card ───────────────────────────────────────────────
                if result == "FRAUD":
                    card_class = "fraud-card"
                    icon  = "🚨"
                    title = "FRAUD DETECTED — Transaction Blocked"
                    action = "Block transaction immediately and alert customer via SMS/email"
                elif result == "REVIEW":
                    card_class = "review-card"
                    icon  = "⚠️"
                    title = "SUSPICIOUS — Step-up Auth Required"
                    action = "Request OTP or biometric verification before proceeding"
                else:
                    card_class = "normal-card"
                    icon  = "✅"
                    title = "NORMAL — Transaction Approved"
                    action = "Approve and process transaction immediately"

                st.markdown(f"""
                <div class="{card_class}">
                    <div style="font-size:1.1rem;font-weight:700;color:#e8f4f0;margin-bottom:6px">
                        {icon} {title}
                    </div>
                    <div style="font-size:0.85rem;color:#8aaa9a">{action}</div>
                </div>
                """, unsafe_allow_html=True)

                # ── Reasons ───────────────────────────────────────────────────
                st.markdown('<div class="section-label" style="margin-top:16px">AI Explanation</div>',
                            unsafe_allow_html=True)
                reason_class = "reason-item-danger" if result=="FRAUD" else ("reason-item-warn" if result=="REVIEW" else "reason-item")
                for r in reasons:
                    st.markdown(f'<div class="reason-item {reason_class}">{r}</div>',
                                unsafe_allow_html=True)

                # ── Feature breakdown ─────────────────────────────────────────
                with st.expander("🔬 Technical Details"):
                    feats = engineer(amount, hour, lat, lon, device)
                    names = FEATURE_COLS
                    scaler = load_scaler()
                    scaled = scaler.transform([feats])[0]

                    fig2, ax2 = dark_fig(6, 3)
                    colors = ["#ff3232" if abs(s)>1.5 else "#ffb400" if abs(s)>0.8 else "#00c896"
                              for s in scaled]
                    bars = ax2.barh(names, scaled, color=colors, alpha=0.85)
                    ax2.axvline(0, color="#4a6a5a", lw=1)
                    ax2.axvline(1.5,  color="#ff3232", lw=0.8, linestyle="--", alpha=0.5)
                    ax2.axvline(-1.5, color="#ff3232", lw=0.8, linestyle="--", alpha=0.5)
                    ax2.set_title("Scaled Feature Values  (|value| > 1.5 = anomalous)",
                                  color="#6a8a7a", fontsize=9)
                    ax2.set_xlabel("Standard deviations from mean", color="#4a6a5a", fontsize=8)
                    plt.tight_layout()
                    st.pyplot(fig2, use_container_width=True)
                    plt.close()

                    st.json({
                        "user_id": int(uid), "result": result, "risk_score": score,
                        "raw_features": dict(zip(FEATURE_COLS, [round(f,4) for f in feats])),
                        "scaled_features": dict(zip(FEATURE_COLS, [round(float(s),4) for s in scaled])),
                    })
        else:
            # Placeholder gauge
            st.markdown("""
            <div style="background:rgba(255,255,255,0.02);border:1px solid rgba(255,255,255,0.06);
                        border-radius:14px;padding:60px 20px;text-align:center;color:#2a4a3a">
                <div style="font-size:3rem;margin-bottom:12px">🛡️</div>
                <div style="font-size:0.85rem;letter-spacing:0.08em;text-transform:uppercase">
                    Enter transaction details and click Analyse
                </div>
            </div>
            """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════
# PAGE 2 — USER PATTERNS
# ══════════════════════════════════════════════════════════════════

elif page == "📊  User Patterns":

    st.markdown('<div class="page-title">User Behavioral Patterns</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Individual transaction profiles — the foundation of each Digital Twin</div>', unsafe_allow_html=True)

    try:
        df = load_raw()
    except FileNotFoundError:
        st.error("industrial_transactions.csv not found. Run dataset_generator.py first.")
        st.stop()

    col_sel, col_gap = st.columns([1, 3])
    with col_sel:
        uid = st.selectbox("Select User", sorted(df["user_id"].unique()))

    ud = df[df["user_id"] == uid]

    # Metrics row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Transactions",  f"{len(ud):,}")
    c2.metric("Avg Amount",    f"₹{ud['amount'].mean():,.0f}")
    c3.metric("Peak Hour",     f"{ud['hour'].mode()[0]:02d}:00")
    c4.metric("Fraud Count",   int(ud["fraud"].sum()))
    c5.metric("Fraud Rate",    f"{ud['fraud'].mean()*100:.1f}%")

    st.divider()

    ca, cb = st.columns(2)

    with ca:
        st.markdown('<div class="section-label">Amount Distribution</div>', unsafe_allow_html=True)
        fig, ax = dark_fig(5, 3.2)
        ax.hist(ud[ud["fraud"]==0]["amount"], bins=30, alpha=0.75,
                color="#00c896", label="Normal", edgecolor="none")
        ax.hist(ud[ud["fraud"]==1]["amount"], bins=20, alpha=0.85,
                color="#ff4444", label="Fraud",  edgecolor="none")
        ax.set_xlabel("Amount (₹)", color="#4a6a5a", fontsize=9)
        ax.legend(fontsize=8, framealpha=0.2)
        plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close()

    with cb:
        st.markdown('<div class="section-label">Time of Day Pattern</div>', unsafe_allow_html=True)
        fig, ax = dark_fig(5, 3.2)
        bins = np.arange(0, 25, 1)
        ax.hist(ud[ud["fraud"]==0]["hour"], bins=bins, alpha=0.75,
                color="#00c896", label="Normal", edgecolor="none")
        ax.hist(ud[ud["fraud"]==1]["hour"], bins=bins, alpha=0.9,
                color="#ff4444", label="Fraud",  edgecolor="none")
        ax.set_xlabel("Hour of Day", color="#4a6a5a", fontsize=9)
        ax.set_xticks(range(0, 24, 2))
        ax.axvspan(0, 6, alpha=0.05, color="#ff4444", label="Night risk zone")
        ax.legend(fontsize=8, framealpha=0.2)
        plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close()

    cc, cd = st.columns(2)

    with cc:
        st.markdown('<div class="section-label">Normal Locations (Home Cluster)</div>', unsafe_allow_html=True)
        fig, ax = dark_fig(5, 3.2)
        nl = ud[ud["fraud"]==0]
        fl = ud[ud["fraud"]==1]
        home_lat = nl["lat"].mean()
        home_lon = nl["lon"].mean()
        ax.scatter(nl["lon"], nl["lat"], alpha=0.45, s=20,
                   color="#00c896", label=f"Normal ({len(nl)})", zorder=2)
        fl_near = fl[
            (fl["lon"].between(home_lon-5, home_lon+5)) &
            (fl["lat"].between(home_lat-5, home_lat+5))
        ]
        if len(fl_near):
            ax.scatter(fl_near["lon"], fl_near["lat"], alpha=0.9, s=55,
                       color="#ff4444", marker="X", label="Fraud (nearby)", zorder=3)
        circle = plt.Circle((home_lon, home_lat), 0.5,
                             fill=False, color="#00c896", alpha=0.3, lw=1.5, linestyle="--")
        ax.add_patch(circle)
        ax.set_xlim(home_lon-3, home_lon+3)
        ax.set_ylim(home_lat-3, home_lat+3)
        ax.set_xlabel("Longitude", color="#4a6a5a", fontsize=9)
        ax.set_ylabel("Latitude",  color="#4a6a5a", fontsize=9)
        ax.set_title(f"Home cluster  ({home_lat:.1f}N, {home_lon:.1f}E)",
                     color="#3a6a5a", fontsize=8)
        ax.legend(fontsize=8, framealpha=0.2)
        plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close()

    with cd:
        st.markdown('<div class="section-label">Fraud Spread (Global View)</div>', unsafe_allow_html=True)
        fig, ax = dark_fig(5, 3.2)
        ax.scatter(nl["lon"], nl["lat"], alpha=0.2, s=10,
                   color="#00c896", label=f"Normal ({len(nl)})", zorder=2)
        ax.scatter(fl["lon"], fl["lat"], alpha=0.9, s=60,
                   color="#ff4444", marker="X", label=f"Fraud ({len(fl)})", zorder=3, linewidths=1.2)
        rect = plt.Rectangle((home_lon-3, home_lat-3), 6, 6,
                              fill=False, color="#00c896", alpha=0.3, lw=1, linestyle=":")
        ax.add_patch(rect)
        ax.annotate("Home", xy=(home_lon, home_lat+3.2),
                    color="#00c896", fontsize=7, ha="center", alpha=0.7)
        ax.set_xlabel("Longitude", color="#4a6a5a", fontsize=9)
        ax.set_ylabel("Latitude",  color="#4a6a5a", fontsize=9)
        ax.set_title("Global view — fraud spreads far from home", color="#3a6a5a", fontsize=8)
        ax.legend(fontsize=8, framealpha=0.2)
        plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close()

    # Device chart — full row below
    st.markdown('<div class="section-label" style="margin-top:8px">Device vs Fraud Breakdown</div>',
                unsafe_allow_html=True)
    ce, cf = st.columns(2)
    with ce:
        fig, ax = dark_fig(5, 2.8)
        x = np.arange(2)
        for fval, col, lbl, off in [(0,"#00c896","Normal",-0.2),(1,"#ff4444","Fraud",0.2)]:
            subset = ud[ud["fraud"]==fval]
            counts = subset["device"].value_counts().reindex([0,1], fill_value=0)
            ax.bar(x+off, counts.values, width=0.36, alpha=0.85,
                   color=col, label=lbl, edgecolor="none")
        ax.set_xticks([0,1]); ax.set_xticklabels(["Mobile","Laptop"], color="#4a6a5a")
        ax.set_ylabel("Count", color="#4a6a5a", fontsize=9)
        ax.legend(fontsize=8, framealpha=0.2)
        plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close()

    with cf:
        # Fraud by hour heatmap style
        fig, ax = dark_fig(5, 2.8)
        fraud_by_hour = ud[ud["fraud"]==1]["hour"].value_counts().reindex(range(24), fill_value=0)
        bars = ax.bar(range(24), fraud_by_hour.values,
                      color=["#ff3232" if h <= 5 else "#ffb400" if fraud_by_hour[h]>0 else "#1a3a2a"
                             for h in range(24)],
                      alpha=0.85, width=0.8, edgecolor="none")
        ax.set_xlabel("Hour of Day", color="#4a6a5a", fontsize=9)
        ax.set_ylabel("Fraud Count", color="#4a6a5a", fontsize=9)
        ax.set_title("Fraud by Hour  (red = night zone)", color="#3a6a5a", fontsize=8)
        ax.set_xticks(range(0, 24, 2))
        plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close()

    # Transaction Timeline
    st.markdown('<div class="section-label" style="margin-top:8px">Transaction Timeline</div>',
                unsafe_allow_html=True)
    fig, ax = dark_fig(12, 2.8)
    ud_sorted  = ud.reset_index(drop=True)
    fraud_mask = ud_sorted["fraud"] == 1
    ax.scatter(
        ud_sorted[~fraud_mask].index,
        ud_sorted[~fraud_mask]["amount"],
        color="#00c896", s=10, alpha=0.4, zorder=2, label="Normal"
    )
    ax.fill_between(ud_sorted[~fraud_mask].index,
                    ud_sorted[~fraud_mask]["amount"],
                    alpha=0.07, color="#00c896")
    ax.scatter(
        ud_sorted[fraud_mask].index,
        ud_sorted[fraud_mask]["amount"],
        color="#ff4444", s=70, zorder=5, marker="^",
        label=f"Fraud ({fraud_mask.sum()})", edgecolors="#ff8888", linewidths=0.5
    )
    avg_amt = ud["amount"].mean()
    ax.axhline(avg_amt * 3, color="#ffb400", lw=0.8,
               linestyle="--", alpha=0.5, label=f"3x avg = Rs{avg_amt*3:,.0f}")
    ax.set_xlabel("Transaction Index", color="#4a6a5a", fontsize=9)
    ax.set_ylabel("Amount (Rs)",       color="#4a6a5a", fontsize=9)
    ax.legend(fontsize=8, framealpha=0.15, facecolor="#0d1520", ncol=3)
    plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close()

# PAGE 3 — DIGITAL TWIN VISUALIZATION
# ══════════════════════════════════════════════════════════════════

elif page == "🧬  Digital Twin Viz":

    st.markdown('<div class="page-title">Digital Twin Visualization</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Per-user behavioral envelope in 2D PCA space</div>', unsafe_allow_html=True)

    try:
        df_p   = load_processed()
        scaler = load_scaler()
        pca    = load_pca()
    except FileNotFoundError as e:
        st.error(f"Missing model file: {e}. Run feature_engineering.py first.")
        st.stop()

    ctrl, main = st.columns([1, 3], gap="large")

    with ctrl:
        st.markdown('<div class="section-label">Controls</div>', unsafe_allow_html=True)
        uid       = st.selectbox("User ID", sorted(df_p["user_id"].unique()))
        show_grid = st.checkbox("Show decision boundary", value=True)
        show_gt   = st.checkbox("Show ground truth fraud", value=True)

        st.divider()
        ud_p   = df_p[df_p["user_id"]==uid]
        fc     = [c for c in FEATURE_COLS if c in ud_p.columns]
        X      = ud_p[fc].values
        labels = ud_p["fraud"].values
        twin   = load_twin(int(uid))

        if twin is None:
            st.error("Twin not found. Run train_digital_twins.py")
            st.stop()

        preds  = twin.predict(X)
        X_pca  = pca.transform(X)
        nm     = preds==1;  am = preds==-1;  af = labels==1
        center = np.mean(X_pca, axis=0)

        prec = np.logical_and(am,af).sum()/am.sum() if am.sum()>0 else 0
        rec  = np.logical_and(am,af).sum()/af.sum() if af.sum()>0 else 0
        f1   = 2*prec*rec/(prec+rec) if (prec+rec)>0 else 0

        st.markdown('<div class="section-label">Twin Performance</div>', unsafe_allow_html=True)
        st.metric("Transactions",  len(ud_p))
        st.metric("Flagged",       int(am.sum()), delta=f"{am.mean()*100:.1f}%", delta_color="inverse")
        st.metric("Precision",     f"{prec:.0%}")
        st.metric("Recall",        f"{rec:.0%}")
        st.metric("F1 Score",      f"{f1:.0%}")

    with main:
        fig, ax = dark_fig(10, 6.5)

        if show_grid and twin is not None:
            x0,x1 = X_pca[:,0].min()-1.5, X_pca[:,0].max()+1.5
            y0,y1 = X_pca[:,1].min()-1.5, X_pca[:,1].max()+1.5
            xx,yy = np.meshgrid(np.linspace(x0,x1,180), np.linspace(y0,y1,180))
            Z = twin.predict(pca.inverse_transform(np.c_[xx.ravel(),yy.ravel()])).reshape(xx.shape)
            ax.contourf(xx, yy, Z, alpha=0.06,
                        cmap=LinearSegmentedColormap.from_list("rg",["#ff3232","#080c14","#00c896"]),
                        levels=[-1.5,0,1.5])
            ax.contour(xx, yy, Z, levels=[0],
                       colors="#3a5a4a", linewidths=1.2, linestyles="--", alpha=0.6)

        ax.scatter(X_pca[nm,0], X_pca[nm,1],
                   c="#00c896", alpha=0.4, s=22, label="Normal", zorder=2)
        ax.scatter(X_pca[am,0], X_pca[am,1],
                   c="#ff4444", alpha=0.85, s=55, marker="X",
                   label="Anomaly (flagged)", zorder=4, linewidths=1)
        if show_gt:
            ax.scatter(X_pca[af,0], X_pca[af,1],
                       facecolors="none", edgecolors="#ffb400", s=110,
                       linewidths=1.5, label="Actual Fraud (GT)", zorder=5)
        ax.scatter(*center, color="#ffe066", s=280, marker="*",
                   zorder=6, label="Twin Core", edgecolors="#c0a000", linewidths=1)

        # Density ellipse around center
        cov    = np.cov(X_pca[nm].T) if nm.sum()>2 else np.eye(2)
        vals,vecs = np.linalg.eigh(cov)
        order  = vals.argsort()[::-1]
        vals,vecs = vals[order], vecs[:,order]
        theta_e = np.degrees(np.arctan2(*vecs[:,0][::-1]))
        for scale, alpha in [(1.5,0.2),(2.5,0.08)]:
            from matplotlib.patches import Ellipse
            ell = Ellipse(xy=center, width=2*scale*np.sqrt(vals[0]),
                          height=2*scale*np.sqrt(vals[1]), angle=theta_e,
                          linewidth=1, edgecolor="#00c896", facecolor="none", alpha=alpha)
            ax.add_patch(ell)

        ax.set_title(f"Behavioral Space — User {uid}",
                     color="#8aaa9a", fontsize=13, fontweight="600", pad=15)
        ax.set_xlabel(f"PC1  ({pca.explained_variance_ratio_[0]*100:.1f}% variance)",
                      color="#4a6a5a", fontsize=9)
        ax.set_ylabel(f"PC2  ({pca.explained_variance_ratio_[1]*100:.1f}% variance)",
                      color="#4a6a5a", fontsize=9)
        ax.legend(fontsize=8, framealpha=0.15, loc="upper right",
                  facecolor="#0d1520", edgecolor="#2a3a4a")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    # ── Plot new transaction ──────────────────────────────────────
    st.divider()
    st.markdown('<div class="section-label">Plot New Transaction in Behavior Space</div>',
                unsafe_allow_html=True)

    p1, p2, p3 = st.columns(3)
    with p1:
        t_amt = st.number_input("Amount (₹)", value=500.0,  key="vamt")
        t_hr  = st.number_input("Hour",  min_value=0, max_value=23, value=14, key="vhr")
    with p2:
        t_lat = st.number_input("Latitude",  value=15.0, format="%.4f", key="vlat")
        t_lon = st.number_input("Longitude", value=80.0, format="%.4f", key="vlon")
    with p3:
        t_dev = st.selectbox("Device", [0,1],
                             format_func=lambda x: "📱 Mobile" if x==0 else "💻 Laptop",
                             key="vdev")
        st.write("")
        plot_btn = st.button("📍 Plot on Behavior Space", use_container_width=True)

    if plot_btn:
        raw_new    = np.array([engineer(t_amt, t_hr, t_lat, t_lon, t_dev)])
        scaled_new = scaler.transform(raw_new)
        pca_new    = pca.transform(scaled_new)
        pred_new   = twin.predict(scaled_new)[0]
        lbl_new    = "ANOMALY" if pred_new==-1 else "NORMAL"

        if pred_new == -1:
            st.markdown(f'<div class="fraud-card">🔴 <strong>ANOMALY</strong> — This transaction falls OUTSIDE User {uid}\'s normal behavioral envelope</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="normal-card">🟢 <strong>NORMAL</strong> — This transaction is INSIDE User {uid}\'s normal behavioral envelope</div>', unsafe_allow_html=True)

        fig3, ax3 = dark_fig(10, 5.5)
        ax3.scatter(X_pca[nm,0], X_pca[nm,1], c="#00c896", alpha=0.3, s=18, label="Normal behavior")
        ax3.scatter(X_pca[am,0], X_pca[am,1], c="#ff4444", alpha=0.5, s=35, marker="X", label="Past anomalies")
        nc = "#ff3232" if pred_new==-1 else "#00ff99"
        ax3.scatter(pca_new[0,0], pca_new[0,1],
                    c=nc, s=450, marker="*", zorder=10,
                    edgecolors="white", linewidths=1.5, label=f"New Transaction ({lbl_new})")
        # Dotted line from center to new point
        ax3.plot([center[0], pca_new[0,0]], [center[1], pca_new[0,1]],
                 "--", color="#4a6a5a", lw=1, alpha=0.6)
        dist = np.linalg.norm(pca_new[0] - center)
        mid  = (center + pca_new[0]) / 2
        ax3.annotate(f"dist={dist:.2f}", xy=mid, color="#4a7a6a",
                     fontsize=8, ha="center", fontfamily="monospace")
        ax3.set_title(f"New Transaction vs User {uid}'s Behavior Space",
                      color="#8aaa9a", fontsize=12, fontweight="600")
        ax3.legend(fontsize=8, framealpha=0.15, facecolor="#0d1520", edgecolor="#2a3a4a")
        plt.tight_layout()
        st.pyplot(fig3, use_container_width=True)
        plt.close()


# ══════════════════════════════════════════════════════════════════
# PAGE 4 — LIVE STREAM SIMULATION
# ══════════════════════════════════════════════════════════════════

elif page == "📡  Live Stream":

    st.markdown('<div class="page-title">Live Transaction Stream</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Real-time fraud detection simulation across all users</div>',
                unsafe_allow_html=True)

    try:
        df_raw = load_raw()
    except FileNotFoundError:
        st.error("Run dataset_generator.py first.")
        st.stop()

    col_ctrl2, col_feed = st.columns([1, 2], gap="large")

    with col_ctrl2:
        st.markdown('<div class="section-label">Stream Controls</div>', unsafe_allow_html=True)
        speed     = st.slider("Speed (tx/sec)", 1, 10, 3)
        n_stream  = st.number_input("Transactions to process", 10, 200, 30, step=10)
        start_btn = st.button("▶  Start Stream", use_container_width=True)
        st.divider()
        st.markdown('<div class="section-label">Legend</div>', unsafe_allow_html=True)
        st.markdown("""
        <div style="font-size:0.82rem;line-height:2.2;color:#4a6a5a">
            🟢 &nbsp;NORMAL — approved<br>
            🟡 &nbsp;REVIEW — step-up auth<br>
            🔴 &nbsp;FRAUD &nbsp;— blocked
        </div>
        """, unsafe_allow_html=True)

    with col_feed:
        st.markdown('<div class="section-label">Transaction Feed</div>', unsafe_allow_html=True)
        feed_placeholder = st.empty()
        chart_placeholder = st.empty()
        summary_placeholder = st.empty()

        if start_btn:
            sample = df_raw.sample(min(int(n_stream), len(df_raw)), random_state=42)
            results_log = []
            feed_html   = ""
            scores_over_time = []

            try:
                from fraud_engine import detect_fraud
            except Exception as e:
                st.error(f"Cannot load fraud engine: {e}")
                st.stop()

            for idx, (_, row) in enumerate(sample.iterrows()):
                txn = engineer(row["amount"], row["hour"], row["lat"], row["lon"], row["device"])
                try:
                    res, sc, _ = detect_fraud(int(row["user_id"]), txn)
                except Exception:
                    res, sc = "NORMAL", 0.0

                icon  = "🟢" if res=="NORMAL" else ("🟡" if res=="REVIEW" else "🔴")
                color = "#00c896" if res=="NORMAL" else ("#ffb400" if res=="REVIEW" else "#ff3232")
                results_log.append({"result": res, "score": sc, "actual": int(row["fraud"])})
                scores_over_time.append(sc)

                feed_html = f"""
                <div style="background:rgba(255,255,255,0.02);border:1px solid {color}33;
                            border-left:3px solid {color};border-radius:8px;
                            padding:8px 14px;margin:4px 0;
                            font-family:'JetBrains Mono',monospace;font-size:0.8rem;
                            color:#8aaa9a;display:flex;justify-content:space-between">
                    <span>{icon} User {int(row['user_id']):03d} &nbsp;|&nbsp;
                          ₹{row['amount']:>9,.0f} &nbsp;|&nbsp;
                          {int(row['hour']):02d}:00</span>
                    <span style="color:{color};font-weight:600">
                          {res} &nbsp;{sc*100:.0f}%</span>
                </div>
                """ + feed_html   # prepend so newest is on top

                feed_placeholder.markdown(
                    f'<div style="max-height:380px;overflow-y:auto">{feed_html}</div>',
                    unsafe_allow_html=True
                )

                # Rolling score chart
                if len(scores_over_time) > 1:
                    fig_s, ax_s = dark_fig(7, 2.2)
                    x_s = range(len(scores_over_time))
                    ax_s.fill_between(x_s, scores_over_time, alpha=0.15, color="#00c896")
                    ax_s.plot(x_s, scores_over_time, color="#00c896", lw=1.2)
                    ax_s.axhline(0.7, color="#ff3232", lw=0.8, linestyle="--", alpha=0.6, label="Fraud threshold")
                    ax_s.axhline(0.4, color="#ffb400", lw=0.8, linestyle="--", alpha=0.6, label="Review threshold")
                    ax_s.set_ylim(0, 1); ax_s.set_ylabel("Risk Score", color="#4a6a5a", fontsize=8)
                    ax_s.set_xlabel("Transaction #", color="#4a6a5a", fontsize=8)
                    ax_s.legend(fontsize=7, framealpha=0.15, facecolor="#0d1520")
                    plt.tight_layout()
                    chart_placeholder.pyplot(fig_s, use_container_width=True)
                    plt.close()

                time.sleep(1 / speed)

            # Final summary
            n_fraud  = sum(1 for r in results_log if r["result"]=="FRAUD")
            n_review = sum(1 for r in results_log if r["result"]=="REVIEW")
            n_normal = sum(1 for r in results_log if r["result"]=="NORMAL")
            n_actual = sum(r["actual"] for r in results_log)
            detected = sum(1 for r in results_log if r["result"]=="FRAUD" and r["actual"]==1)

            summary_placeholder.markdown(f"""
            <div style="background:rgba(0,200,150,0.05);border:1px solid rgba(0,200,150,0.2);
                        border-radius:12px;padding:20px 24px;margin-top:16px">
                <div style="font-size:0.7rem;text-transform:uppercase;letter-spacing:0.1em;
                            color:#3a6a5a;margin-bottom:12px">Stream Complete — Summary</div>
                <div style="display:flex;gap:32px;font-family:'JetBrains Mono',monospace">
                    <div><div style="color:#00c896;font-size:1.4rem;font-weight:700">{n_normal}</div>
                         <div style="color:#3a6a5a;font-size:0.75rem">Normal</div></div>
                    <div><div style="color:#ffb400;font-size:1.4rem;font-weight:700">{n_review}</div>
                         <div style="color:#3a6a5a;font-size:0.75rem">Review</div></div>
                    <div><div style="color:#ff3232;font-size:1.4rem;font-weight:700">{n_fraud}</div>
                         <div style="color:#3a6a5a;font-size:0.75rem">Blocked</div></div>
                    <div><div style="color:#ffe066;font-size:1.4rem;font-weight:700">
                              {detected}/{n_actual}</div>
                         <div style="color:#3a6a5a;font-size:0.75rem">Fraud Caught</div></div>
                </div>
            </div>
            """, unsafe_allow_html=True)