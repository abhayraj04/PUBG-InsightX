"""
PUBG-InsightX: Machine Learning Placement Predictor & Telemetry Analytics
DataMites Certified Data Scientist Capstone Project (PRCP-1012-GameWinnerPred)
Author: Abhay Raj
Live App: https://pubg-insightx.streamlit.app/
GitHub: https://github.com/abhayraj04/PUBG-InsightX
"""

import os
import time
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# -----------------------------------------------------------------------------
# 1. Page Configuration & Ultra-Premium Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="PUBG-InsightX | Placement Predictor",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom High-End Cyber Luxe & Obsidian Dark Theme Styling
st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;600;700;800;900&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;700&display=swap" rel="stylesheet">

<style>
    /* CSS Variables for Cohesive Luxury Palette */
    :root {
        --bg-obsidian: #070A12;
        --card-bg: linear-gradient(135deg, rgba(17, 24, 39, 0.75) 0%, rgba(10, 15, 29, 0.88) 100%);
        --card-border: rgba(255, 255, 255, 0.08);
        --accent-amber: #F59E0B;
        --accent-amber-glow: rgba(245, 158, 11, 0.28);
        --accent-gold-gradient: linear-gradient(135deg, #FFFBEB 0%, #FBBF24 40%, #F59E0B 75%, #D97706 100%);
        --accent-cyan: #38BDF8;
        --accent-cyan-glow: rgba(56, 189, 248, 0.25);
        --accent-emerald: #10B981;
        --text-primary: #F8FAFC;
        --text-secondary: #94A3B8;
        --text-muted: #64748B;
    }

    /* Global Typography & Background */
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
        color: var(--text-primary);
    }
    
    .stApp {
        background: radial-gradient(circle at 12% 18%, rgba(245, 158, 11, 0.04) 0%, transparent 45%),
                    radial-gradient(circle at 88% 82%, rgba(56, 189, 248, 0.04) 0%, transparent 45%),
                    #070A12 !important;
    }

    /* Hero Typography */
    .hero-title {
        font-family: 'Outfit', sans-serif;
        font-size: 2.85rem;
        font-weight: 900;
        letter-spacing: -0.02em;
        background: var(--accent-gold-gradient);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 4px;
        line-height: 1.15;
        text-shadow: 0 0 35px rgba(245, 158, 11, 0.25);
    }
    .hero-subtitle {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.15rem;
        font-weight: 500;
        color: var(--text-secondary);
        letter-spacing: 0.06em;
        text-transform: uppercase;
        margin-bottom: 22px;
    }

    /* Premium Glassmorphic Cards */
    .metric-card {
        background: var(--card-bg);
        border: 1px solid var(--card-border);
        border-radius: 16px;
        padding: 22px 18px;
        text-align: center;
        box-shadow: 0 10px 30px -5px rgba(0, 0, 0, 0.5), inset 0 1px 0 rgba(255, 255, 255, 0.06);
        backdrop-filter: blur(16px);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        position: relative;
        overflow: hidden;
    }
    .metric-card::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0; height: 2px;
        background: linear-gradient(90deg, transparent, var(--accent-amber), transparent);
    }
    .metric-card:hover {
        transform: translateY(-4px);
        border-color: rgba(245, 158, 11, 0.4);
        box-shadow: 0 16px 35px -5px rgba(0, 0, 0, 0.7), 0 0 20px var(--accent-amber-glow);
    }
    .metric-value {
        font-family: 'Outfit', sans-serif;
        font-size: 2.3rem;
        font-weight: 800;
        color: #FBBF24;
        line-height: 1.1;
        letter-spacing: -0.02em;
    }
    .metric-label {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.88rem;
        font-weight: 600;
        color: var(--text-secondary);
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-top: 8px;
    }

    /* Badges & Status Pills */
    .badge-live {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.15) 0%, rgba(5, 150, 105, 0.25) 100%);
        color: #34D399;
        border: 1px solid rgba(52, 211, 153, 0.4);
        padding: 7px 16px;
        border-radius: 30px;
        font-size: 0.82rem;
        font-weight: 700;
        display: inline-flex;
        align-items: center;
        gap: 8px;
        box-shadow: 0 0 20px rgba(16, 185, 129, 0.2);
        transition: all 0.25s ease;
    }
    .badge-live:hover {
        box-shadow: 0 0 25px rgba(16, 185, 129, 0.35);
        transform: translateY(-1px);
    }
    .badge-github {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.7) 0%, rgba(15, 23, 42, 0.85) 100%);
        color: #F8FAFC;
        border: 1px solid rgba(255, 255, 255, 0.12);
        padding: 7px 16px;
        border-radius: 30px;
        font-size: 0.82rem;
        font-weight: 600;
        display: inline-flex;
        align-items: center;
        gap: 8px;
        text-decoration: none;
        transition: all 0.25s ease;
    }
    .badge-github:hover {
        border-color: var(--accent-amber);
        color: var(--accent-amber);
        box-shadow: 0 0 20px var(--accent-amber-glow);
        transform: translateY(-1px);
    }

    /* Content Cards & Tactical Callouts */
    .content-box {
        background: var(--card-bg);
        border: 1px solid var(--card-border);
        border-radius: 14px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.4);
        backdrop-filter: blur(12px);
    }
    
    .disclaimer-box {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.5) 0%, rgba(15, 23, 42, 0.7) 100%);
        border-left: 3px solid var(--accent-amber);
        border-top: 1px solid rgba(255, 255, 255, 0.05);
        border-right: 1px solid rgba(255, 255, 255, 0.05);
        border-bottom: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 0 12px 12px 0;
        padding: 16px 20px;
        margin-top: 15px;
        margin-bottom: 20px;
        font-size: 0.92rem;
        line-height: 1.55;
    }

    /* Section Subheadings */
    .form-section-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.05rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #FBBF24;
        border-bottom: 1px solid rgba(245, 158, 11, 0.2);
        padding-bottom: 8px;
        margin-top: 18px;
        margin-bottom: 14px;
        display: flex;
        align-items: center;
        gap: 8px;
    }

    /* Native Streamlit Button Customization */
    div.stButton > button, div.stDownloadButton > button {
        background: linear-gradient(135deg, #F59E0B 0%, #D97706 100%) !important;
        color: #070A12 !important;
        font-family: 'Space Grotesk', sans-serif !important;
        font-weight: 700 !important;
        font-size: 0.95rem !important;
        letter-spacing: 0.04em !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.65rem 1.4rem !important;
        box-shadow: 0 4px 16px rgba(245, 158, 11, 0.35) !important;
        transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1) !important;
    }
    div.stButton > button:hover, div.stDownloadButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 25px rgba(245, 158, 11, 0.55) !important;
        color: #000000 !important;
    }

    /* Streamlit Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: rgba(15, 23, 42, 0.6);
        padding: 6px;
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.06);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 18px;
        color: var(--text-secondary);
        font-weight: 600;
        font-size: 0.9rem;
        border: none !important;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, rgba(245, 158, 11, 0.15) 0%, rgba(217, 119, 6, 0.25) 100%) !important;
        color: #FBBF24 !important;
        border: 1px solid rgba(245, 158, 11, 0.3) !important;
    }

    /* Sidebar Refinement */
    [data-testid="stSidebar"] {
        background-color: #050811 !important;
        border-right: 1px solid rgba(255, 255, 255, 0.06) !important;
    }
    [data-testid="stSidebar"] hr {
        border-color: rgba(255, 255, 255, 0.08) !important;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 2. Model & Artifact Loader
# -----------------------------------------------------------------------------
MODEL_PATH = os.path.join("model", "best_model.pkl")

@st.cache_resource(show_spinner=False)
def load_model_artifact():
    if not os.path.exists(MODEL_PATH):
        return None
    try:
        artifact = joblib.load(MODEL_PATH)
        return artifact
    except Exception as e:
        st.error(f"Error loading model artifact: {e}")
        return None

artifact = load_model_artifact()

# -----------------------------------------------------------------------------
# 3. Helper Functions: Feature Engineering & Preprocessing
# -----------------------------------------------------------------------------
def categorize_match_type(mode):
    mode = str(mode).lower()
    if 'squad' in mode:
        return 'Squad'
    elif 'duo' in mode:
        return 'Duo'
    elif 'solo' in mode:
        return 'Solo'
    else:
        return 'Custom/Event'

def build_feature_vector(input_dict, feature_cols):
    df = pd.DataFrame([input_dict])
    
    walk = float(df['walkDistance'].iloc[0])
    ride = float(df['rideDistance'].iloc[0])
    swim = float(df['swimDistance'].iloc[0])
    total_dist = walk + ride + swim
    df['totalDistance'] = total_dist
    
    heals = float(df['heals'].iloc[0])
    boosts = float(df['boosts'].iloc[0])
    df['heals_and_boosts'] = heals + boosts
    
    assists = float(df['assists'].iloc[0])
    revives = float(df['revives'].iloc[0])
    df['assists_and_revives'] = assists + revives
    
    kills = float(df['kills'].iloc[0])
    headshots = float(df['headshotKills'].iloc[0])
    damage = float(df['damageDealt'].iloc[0])
    weapons = float(df['weaponsAcquired'].iloc[0])
    
    df['headshot_rate'] = (headshots / kills) if kills > 0 else 0.0
    df['damage_per_kill'] = (damage / kills) if kills > 0 else damage
    df['kills_per_distance'] = (kills / total_dist) if total_dist > 0 else 0.0
    df['weapons_per_distance'] = (weapons / total_dist) if total_dist > 0 else 0.0
    
    players = float(df.get('playersJoined', pd.Series([100])).iloc[0])
    if players <= 0:
        players = 100.0
    df['playersJoined'] = players
    df['kills_norm'] = kills * (100.0 / players)
    df['damageDealt_norm'] = damage * (100.0 / players)
    
    if 'group_totalDistance_mean' not in df or pd.isna(df['group_totalDistance_mean'].iloc[0]):
        df['group_totalDistance_mean'] = total_dist
    if 'group_max_walkDistance' not in df or pd.isna(df['group_max_walkDistance'].iloc[0]):
        df['group_max_walkDistance'] = walk
    if 'group_kills_mean' not in df or pd.isna(df['group_kills_mean'].iloc[0]):
        df['group_kills_mean'] = kills
    if 'group_damageDealt_mean' not in df or pd.isna(df['group_damageDealt_mean'].iloc[0]):
        df['group_damageDealt_mean'] = damage
    if 'group_heals_boosts_mean' not in df or pd.isna(df['group_heals_boosts_mean'].iloc[0]):
        df['group_heals_boosts_mean'] = heals + boosts
        
    macro = categorize_match_type(df['matchType'].iloc[0])
    df['matchType_Duo'] = 1 if macro == 'Duo' else 0
    df['matchType_Solo'] = 1 if macro == 'Solo' else 0
    df['matchType_Squad'] = 1 if macro == 'Squad' else 0
    
    for col in feature_cols:
        if col not in df:
            df[col] = 0.0
            
    return df[feature_cols]

def process_batch_dataframe(df_raw, feature_cols):
    df = df_raw.copy()
    
    base_defaults = {
        'assists': 0, 'boosts': 0, 'damageDealt': 0.0, 'DBNOs': 0,
        'headshotKills': 0, 'heals': 0, 'killPlace': 50, 'kills': 0,
        'killStreaks': 0, 'longestKill': 0.0, 'matchDuration': 1400,
        'maxPlace': 50, 'numGroups': 48, 'revives': 0, 'rideDistance': 0.0,
        'roadKills': 0, 'swimDistance': 0.0, 'teamKills': 0, 'vehicleDestroys': 0,
        'walkDistance': 0.0, 'weaponsAcquired': 1, 'matchType': 'squad-fpp'
    }
    for col, default_val in base_defaults.items():
        if col not in df.columns:
            df[col] = default_val
            
    df['totalDistance'] = df['walkDistance'] + df['rideDistance'] + df['swimDistance']
    df['heals_and_boosts'] = df['heals'] + df['boosts']
    df['assists_and_revives'] = df['assists'] + df['revives']
    
    df['headshot_rate'] = np.where(df['kills'] > 0, df['headshotKills'] / df['kills'], 0.0)
    df['damage_per_kill'] = np.where(df['kills'] > 0, df['damageDealt'] / df['kills'], df['damageDealt'])
    df['kills_per_distance'] = np.where(df['totalDistance'] > 0, df['kills'] / df['totalDistance'], 0.0)
    df['weapons_per_distance'] = np.where(df['totalDistance'] > 0, df['weaponsAcquired'] / df['totalDistance'], 0.0)
    
    if 'matchId' in df.columns:
        match_counts = df.groupby('matchId')['matchId'].transform('count')
        df['playersJoined'] = match_counts
    else:
        df['playersJoined'] = 100.0
        
    df['kills_norm'] = df['kills'] * (100.0 / df['playersJoined'].replace(0, 100.0))
    df['damageDealt_norm'] = df['damageDealt'] * (100.0 / df['playersJoined'].replace(0, 100.0))
    
    if 'matchId' in df.columns and 'groupId' in df.columns:
        group_aggs = df.groupby(['matchId', 'groupId']).agg({
            'totalDistance': 'mean',
            'walkDistance': 'max',
            'kills': 'mean',
            'damageDealt': 'mean',
            'heals_and_boosts': 'mean'
        })
        group_aggs.columns = [
            'group_totalDistance_mean',
            'group_max_walkDistance',
            'group_kills_mean',
            'group_damageDealt_mean',
            'group_heals_boosts_mean'
        ]
        df = df.merge(group_aggs, on=['matchId', 'groupId'], how='left')
    elif 'groupId' in df.columns:
        group_aggs = df.groupby('groupId').agg({
            'totalDistance': 'mean',
            'walkDistance': 'max',
            'kills': 'mean',
            'damageDealt': 'mean',
            'heals_and_boosts': 'mean'
        })
        group_aggs.columns = [
            'group_totalDistance_mean',
            'group_max_walkDistance',
            'group_kills_mean',
            'group_damageDealt_mean',
            'group_heals_boosts_mean'
        ]
        df = df.merge(group_aggs, on='groupId', how='left')
    else:
        df['group_totalDistance_mean'] = df['totalDistance']
        df['group_max_walkDistance'] = df['walkDistance']
        df['group_kills_mean'] = df['kills']
        df['group_damageDealt_mean'] = df['damageDealt']
        df['group_heals_boosts_mean'] = df['heals_and_boosts']
        
    df['macroMatchType'] = df['matchType'].apply(categorize_match_type)
    df['matchType_Duo'] = (df['macroMatchType'] == 'Duo').astype(int)
    df['matchType_Solo'] = (df['macroMatchType'] == 'Solo').astype(int)
    df['matchType_Squad'] = (df['macroMatchType'] == 'Squad').astype(int)
    
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0.0
            
    return df[feature_cols]

def assign_tier(p):
    if p >= 0.95: return 'Top 5% Champion'
    if p >= 0.80: return 'Top 20% Elite'
    if p >= 0.50: return 'Top 50% Competitive'
    if p >= 0.20: return 'Lower 50% Casual'
    return 'Bottom 20% Hot-Drop'

# -----------------------------------------------------------------------------
# 4. Sidebar Navigation
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("<div style='font-family:Outfit; font-size:1.45rem; font-weight:800; color:#FBBF24; letter-spacing:-0.01em;'>🎮 PUBG-INSIGHTX</div>", unsafe_allow_html=True)
    st.caption("Competitive Telemetry & Placement Intelligence")
    st.markdown("---")
    
    page = st.radio(
        "Navigation",
        [
            "🏠 Home Dashboard",
            "🎯 Single Prediction",
            "📁 Batch CSV Prediction",
            "📊 Model Benchmarking",
            "ℹ️ Project Architecture"
        ]
    )
    st.markdown("---")
    st.markdown("### Deployment Status")
    st.markdown("""
    <div style='margin-bottom:10px;'>
        <a href='https://pubg-insightx.streamlit.app/' target='_blank' style='text-decoration:none;'>
            <span class='badge-live'>● LIVE ON CLOUD</span>
        </a>
    </div>
    """, unsafe_allow_html=True)
    st.caption("🌐 `pubg-insightx.streamlit.app`")
    
    if artifact is not None:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("""
        <div style='background:rgba(15,23,42,0.65); border:1px solid rgba(255,255,255,0.06); border-radius:10px; padding:12px; font-size:0.82rem;'>
            <div style='color:#94A3B8; text-transform:uppercase; font-size:0.75rem; font-weight:700;'>Selected Model</div>
            <div style='color:#FBBF24; font-weight:700; margin-top:2px;'>Tuned HistGradientBoosting</div>
            <div style='color:#64748B; margin-top:4px;'>Test MAE: <b style='color:#F8FAFC;'>0.0545</b> • R²: <b style='color:#F8FAFC;'>0.9388</b></div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.error("Model artifact missing! Run `python train_model.py`.")
        
    st.markdown("---")
    st.caption("DataMites™ Certified Data Scientist")
    st.caption("Author: **Abhay Raj**")
    st.caption("[GitHub Repository](https://github.com/abhayraj04/PUBG-InsightX)")

# -----------------------------------------------------------------------------
# 5. Page Views
# -----------------------------------------------------------------------------

# =============================================================================
# View 1: Home Dashboard
# =============================================================================
if page == "🏠 Home Dashboard":
    st.markdown("<div class='hero-title'>PUBG-INSIGHTX</div>", unsafe_allow_html=True)
    st.markdown("<div class='hero-subtitle'>Machine Learning Placement Predictor & Telemetry Analytics</div>", unsafe_allow_html=True)
    
    st.markdown("""
    <div style='margin-bottom:24px; display:flex; gap:12px;'>
        <a href='https://pubg-insightx.streamlit.app/' target='_blank' style='text-decoration:none;'>
            <span class='badge-live'>🚀 Live Cloud App</span>
        </a>
        <a href='https://github.com/abhayraj04/PUBG-InsightX' target='_blank' class='badge-github'>
            💻 GitHub Repository
        </a>
    </div>
    """, unsafe_allow_html=True)
    
    # KPI Grid
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown("""
        <div class='metric-card'>
            <div class='metric-value'>0.0545</div>
            <div class='metric-label'>Test Mean Absolute Error</div>
        </div>
        """, unsafe_allow_html=True)
    with m2:
        st.markdown("""
        <div class='metric-card'>
            <div class='metric-value'>0.0762</div>
            <div class='metric-label'>Test Root Mean Squared Error</div>
        </div>
        """, unsafe_allow_html=True)
    with m3:
        st.markdown("""
        <div class='metric-card'>
            <div class='metric-value'>93.88%</div>
            <div class='metric-label'>Placement Variance (R²)</div>
        </div>
        """, unsafe_allow_html=True)
    with m4:
        st.markdown("""
        <div class='metric-card'>
            <div class='metric-value'>4.45M</div>
            <div class='metric-label'>Match Telemetry Records</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("### 🎯 Executive Summary")
        st.write(
            """
            In **PlayerUnknown's Battlegrounds (PUBG)**, up to 100 players compete across dynamic terrain to survive as the final squad alive. 
            **PUBG-InsightX** evaluates completed in-match telemetry to estimate a player's final placement percentile (`winPlacePerc` $\\in [0.0, 1.0]$) 
            using comprehensive features across spatial mobility, weapon efficiency, recovery item economy, and squad dynamics.
            """
        )
        st.markdown("""
        <div class='disclaimer-box'>
            <b style='color:#FBBF24;'>⚠️ Methodological Note: Post-Match Placement vs. Pre-Match Betting</b><br>
            The target variable <code>winPlacePerc</code> represents the final placement percentile achieved at match completion. 
            This application provides a post-match placement regression system based on completed game telemetry, rather than a pre-match betting odds forecasting system.
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("### 🏆 Core Data Science Findings")
        st.markdown("""
        - **Spatial Mobility Dominates:** Foot travel (`walkDistance`) exhibits the strongest positive linear association with survival ($r = +0.811$). Surviving successive blue zone circles mandates rotating across shrinking safe zones.
        - **Team Synergy Overrides Solo Frags:** In squad/duo matches, team-level movement (`group_max_walkDistance`, `group_totalDistance_mean`) is the #1 feature importance driver. Teammates finish together, meaning an early knock does not prevent victory if a teammate reaches late circles.
        - **Stimulants Economy:** Consuming boost items (`boosts`) provides speed acceleration and gradual healing vital for late-game rotations.
        - **In-Match Kill Rank:** Top fraggers (`killPlace` $\\le 10$) overwhelmingly secure top 10% placements, though stealth players with low kills can still reach high percentiles.
        """)
        
    with c2:
        st.markdown("### 📋 System Architecture")
        st.info("""
        - **Dataset Source:** Official DataMites CDS Capstone Repository (AWS S3 CloudFront)
        - **Dimensions:** 4,446,966 records × 29 features (~659.5 MB)
        - **Champion Model:** **Tuned HistGradientBoostingRegressor**
        - **Validation Strategy:** Match-Aware `GroupShuffleSplit` on `matchId` (Strict Zero Data Leakage)
        - **Interactive Cloud App:** [pubg-insightx.streamlit.app](https://pubg-insightx.streamlit.app/)
        """)
        
        st.markdown("### 🚀 Fast Navigation")
        st.markdown("""
        1. **🎯 Single Prediction:** Enter in-match telemetry or choose a preset scenario to forecast placement.
        2. **📁 Batch CSV Prediction:** Upload telemetry datasets for high-throughput batch scoring and download.
        3. **📊 Model Benchmarking:** Explore 9-model comparison table, Plotly visualizations, and feature importance.
        4. **ℹ️ Project Architecture:** Capstone documentation, CRISP-DM methodology, and deployment guide.
        """)

# =============================================================================
# View 2: Single Prediction (Enhanced with Presets & Radar Chart)
# =============================================================================
elif page == "🎯 Single Prediction":
    st.markdown("<div class='hero-title'>PLACEMENT FORECAST</div>", unsafe_allow_html=True)
    st.markdown("<div class='hero-subtitle'>Interactive In-Match Telemetry Prediction Engine</div>", unsafe_allow_html=True)
    
    if artifact is None:
        st.error("Model artifact not found! Run `python train_model.py` to generate `model/best_model.pkl`.")
        st.stop()
        
    st.markdown("#### ⚡ Quick Match Scenarios")
    preset_choice = st.selectbox(
        "Choose a Preset Scenario to Auto-Fill Inputs:",
        [
            "-- Custom User Input --",
            "🍗 Winner Winner Chicken Dinner (Late Game Champion)",
            "💀 Early Hot-Drop Elimination (Pecado/School)",
            "🏕️ Stealth Survivalist (Tactical Top 10)",
            "🩺 Squad Combat Medic / Support Specialist"
        ],
        index=0
    )
    
    if preset_choice == "🍗 Winner Winner Chicken Dinner (Late Game Champion)":
        d_walk, d_ride, d_swim = 3450.0, 1800.0, 45.0
        d_kills, d_damage, d_headshots = 6, 680.0, 2
        d_kill_place, d_longest, d_dbnos, d_weapons = 3, 145.0, 4, 7
        d_boosts, d_heals, d_assists, d_revives = 7, 5, 2, 1
        d_mode = "squad-fpp"
    elif preset_choice == "💀 Early Hot-Drop Elimination (Pecado/School)":
        d_walk, d_ride, d_swim = 110.0, 0.0, 0.0
        d_kills, d_damage, d_headshots = 0, 32.0, 0
        d_kill_place, d_longest, d_dbnos, d_weapons = 89, 0.0, 0, 1
        d_boosts, d_heals, d_assists, d_revives = 0, 0, 0, 0
        d_mode = "squad-fpp"
    elif preset_choice == "🏕️ Stealth Survivalist (Tactical Top 10)":
        d_walk, d_ride, d_swim = 2750.0, 2400.0, 120.0
        d_kills, d_damage, d_headshots = 1, 160.0, 0
        d_kill_place, d_longest, d_dbnos, d_weapons = 22, 55.0, 1, 4
        d_boosts, d_heals, d_assists, d_revives = 5, 4, 1, 0
        d_mode = "solo-fpp"
    elif preset_choice == "🩺 Squad Combat Medic / Support Specialist":
        d_walk, d_ride, d_swim = 2500.0, 950.0, 0.0
        d_kills, d_damage, d_headshots = 1, 240.0, 0
        d_kill_place, d_longest, d_dbnos, d_weapons = 26, 40.0, 2, 5
        d_boosts, d_heals, d_assists, d_revives = 6, 8, 4, 3
        d_mode = "squad-fpp"
    else:
        d_walk, d_ride, d_swim = 1850.0, 650.0, 0.0
        d_kills, d_damage, d_headshots = 3, 340.0, 1
        d_kill_place, d_longest, d_dbnos, d_weapons = 15, 85.0, 2, 5
        d_boosts, d_heals, d_assists, d_revives = 4, 3, 1, 1
        d_mode = "squad-fpp"

    with st.form("single_pred_form"):
        st.markdown("<div class='form-section-title'>🏃 1. Movement & Mobility Telemetry</div>", unsafe_allow_html=True)
        col1, col2, col3 = st.columns(3)
        with col1:
            walk_distance = st.number_input("Walk Distance (m)", min_value=0.0, max_value=20000.0, value=d_walk, step=50.0)
        with col2:
            ride_distance = st.number_input("Ride Distance (m)", min_value=0.0, max_value=30000.0, value=d_ride, step=100.0)
        with col3:
            swim_distance = st.number_input("Swim Distance (m)", min_value=0.0, max_value=5000.0, value=d_swim, step=10.0)
            
        st.markdown("<div class='form-section-title'>⚔️ 2. Combat & Weapon Performance</div>", unsafe_allow_html=True)
        col4, col5, col6, col7 = st.columns(4)
        with col4:
            kills = st.number_input("Kills", min_value=0, max_value=50, value=d_kills, step=1)
            kill_place = st.number_input("Kill Place Rank (1=Top Fragger)", min_value=1, max_value=100, value=d_kill_place, step=1)
        with col5:
            damage_dealt = st.number_input("Damage Dealt", min_value=0.0, max_value=5000.0, value=d_damage, step=10.0)
            longest_kill = st.number_input("Longest Kill (m)", min_value=0.0, max_value=1000.0, value=d_longest, step=5.0)
        with col6:
            headshot_kills = st.number_input("Headshot Kills", min_value=0, max_value=50, value=d_headshots, step=1)
            dbnos = st.number_input("Knocks (DBNOs)", min_value=0, max_value=50, value=d_dbnos, step=1)
        with col7:
            weapons_acquired = st.number_input("Weapons Picked Up", min_value=0, max_value=50, value=d_weapons, step=1)
            kill_streaks = st.number_input("Kill Streaks", min_value=0, max_value=20, value=1, step=1)

        st.markdown("<div class='form-section-title'>💊 3. Recovery Items & Support Dynamics</div>", unsafe_allow_html=True)
        col8, col9, col10, col11 = st.columns(4)
        with col8:
            boosts = st.number_input("Boosts Consumed", min_value=0, max_value=30, value=d_boosts, step=1)
        with col9:
            heals = st.number_input("Heals Consumed", min_value=0, max_value=40, value=d_heals, step=1)
        with col10:
            assists = st.number_input("Assists", min_value=0, max_value=20, value=d_assists, step=1)
        with col11:
            revives = st.number_input("Revives Performed", min_value=0, max_value=20, value=d_revives, step=1)

        st.markdown("<div class='form-section-title'>🌐 4. Match Context & Squad Dynamics</div>", unsafe_allow_html=True)
        col12, col13, col14 = st.columns(3)
        with col12:
            match_type = st.selectbox("Match Mode", ["squad-fpp", "squad", "duo-fpp", "duo", "solo-fpp", "solo"], index=0)
            players_joined = st.slider("Players Joined Lobby", min_value=50, max_value=100, value=96)
        with col13:
            max_place = st.number_input("Max Placement Rank in Lobby", min_value=2, max_value=100, value=28)
            num_groups = st.number_input("Number of Groups/Squads", min_value=2, max_value=100, value=26)
        with col14:
            squad_option = st.radio("Team Telemetry Estimation:", ["Auto-Estimate from Player Performance", "Enter Custom Squad Telemetry"], index=0)
            
        custom_group_max_walk = None
        custom_group_mean_dist = None
        custom_group_mean_kills = None
        
        if squad_option == "Enter Custom Squad Telemetry":
            sc1, sc2, sc3 = st.columns(3)
            with sc1:
                custom_group_max_walk = st.number_input("Squad Max Walk Distance (m)", value=walk_distance * 1.25)
            with sc2:
                custom_group_mean_dist = st.number_input("Squad Mean Total Distance (m)", value=(walk_distance + ride_distance) * 1.1)
            with sc3:
                custom_group_mean_kills = st.number_input("Squad Mean Kills", value=float(kills))

        submit_btn = st.form_submit_button("⚡ CALCULATE PLACEMENT PERCENTILE")
        
    if submit_btn:
        input_data = {
            'assists': assists,
            'boosts': boosts,
            'damageDealt': damage_dealt,
            'DBNOs': dbnos,
            'headshotKills': headshot_kills,
            'heals': heals,
            'killPlace': kill_place,
            'killPoints': 0,
            'kills': kills,
            'killStreaks': kill_streaks,
            'longestKill': longest_kill,
            'matchDuration': 1400,
            'maxPlace': max_place,
            'numGroups': num_groups,
            'rankPoints': 0,
            'revives': revives,
            'rideDistance': ride_distance,
            'roadKills': 0,
            'swimDistance': swim_distance,
            'teamKills': 0,
            'vehicleDestroys': 0,
            'walkDistance': walk_distance,
            'weaponsAcquired': weapons_acquired,
            'matchType': match_type,
            'playersJoined': players_joined,
            'group_max_walkDistance': custom_group_max_walk,
            'group_totalDistance_mean': custom_group_mean_dist,
            'group_kills_mean': custom_group_mean_kills
        }
        
        X_pred = build_feature_vector(input_data, artifact['feature_names'])
        model = artifact['model']
        pred_value = float(np.clip(model.predict(X_pred)[0], 0.0, 1.0))
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        res_col1, res_col2 = st.columns([2, 3])
        with res_col1:
            st.markdown(f"""
            <div class='metric-card' style='text-align:left; border-color:rgba(245, 158, 11, 0.5);'>
                <div class='metric-label'>Predicted Placement Percentile</div>
                <div class='metric-value' style='font-size:2.9rem;'>{pred_value*100:.1f}%</div>
                <div style='color:#94A3B8; font-size:0.88rem; margin-top:6px;'>winPlacePerc: <b style='color:#F8FAFC;'>{pred_value:.4f}</b> (± 0.0545 error bound)</div>
            </div>
            """, unsafe_allow_html=True)
            
            if pred_value >= 0.95:
                tier = "🥇 CHICKEN DINNER TIER (TOP 5%)"
                tier_color = "#F59E0B"
                tier_bg = "rgba(245, 158, 11, 0.12)"
                tier_border = "rgba(245, 158, 11, 0.4)"
            elif pred_value >= 0.80:
                tier = "🥈 ELITE PODIUM TIER (TOP 20%)"
                tier_color = "#38BDF8"
                tier_bg = "rgba(56, 189, 248, 0.12)"
                tier_border = "rgba(56, 189, 248, 0.4)"
            elif pred_value >= 0.50:
                tier = "🥉 COMPETITIVE MID TIER (UPPER 50%)"
                tier_color = "#34D399"
                tier_bg = "rgba(52, 211, 153, 0.12)"
                tier_border = "rgba(52, 211, 153, 0.4)"
            elif pred_value >= 0.20:
                tier = "⚠️ EARLY CASUALTY (LOWER 50%)"
                tier_color = "#FB923C"
                tier_bg = "rgba(251, 146, 60, 0.12)"
                tier_border = "rgba(251, 146, 60, 0.4)"
            else:
                tier = "💀 HOT-DROP ELIMINATION (BOTTOM 20%)"
                tier_color = "#F43F5E"
                tier_bg = "rgba(244, 63, 94, 0.12)"
                tier_border = "rgba(244, 63, 94, 0.4)"
                
            theoretical_place = max(1, int(round(max_place - (pred_value * (max_place - 1)))))
            
            st.markdown(f"""
            <div class='content-box' style='margin-top:16px; background:{tier_bg}; border-color:{tier_border};'>
                <div style='color:#94A3B8; font-size:0.82rem; text-transform:uppercase; letter-spacing:0.06em;'>Placement Category</div>
                <div style='color:{tier_color}; font-weight:800; font-size:1.18rem; font-family:Outfit; margin-top:2px;'>{tier}</div>
                <hr style='border-color:rgba(255,255,255,0.08); margin:12px 0;'>
                <div style='font-size:0.94rem;'>Estimated Finish Rank: <b style='color:#FBBF24;'>#{theoretical_place}</b> out of <b>{max_place}</b> squads</div>
                <div style='font-size:0.84rem; color:#94A3B8; margin-top:4px;'>Expected Interval: <b style='color:#F8FAFC;'>{max(0.0, pred_value-0.0545):.4f}</b> to <b style='color:#F8FAFC;'>{min(1.0, pred_value+0.0545):.4f}</b></div>
            </div>
            """, unsafe_allow_html=True)
            
        with res_col2:
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=pred_value * 100,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "PLACEMENT PERCENTILE GAUGE", 'font': {'size': 15, 'color': '#FBBF24', 'family': 'Space Grotesk'}},
                gauge={
                    'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#475569", 'tickfont': {'color': '#94A3B8'}},
                    'bar': {'color': "#F59E0B", 'thickness': 0.28},
                    'bgcolor': "rgba(15, 23, 42, 0.7)",
                    'borderwidth': 1,
                    'bordercolor': "rgba(255, 255, 255, 0.1)",
                    'steps': [
                        {'range': [0, 20], 'color': 'rgba(244, 63, 94, 0.25)'},
                        {'range': [20, 50], 'color': 'rgba(251, 146, 60, 0.25)'},
                        {'range': [50, 80], 'color': 'rgba(52, 211, 153, 0.25)'},
                        {'range': [80, 100], 'color': 'rgba(245, 158, 11, 0.35)'}
                    ],
                    'threshold': {
                        'line': {'color': "#FFFFFF", 'width': 3},
                        'thickness': 0.8,
                        'value': pred_value * 100
                    }
                }
            ))
            fig.update_layout(height=265, margin=dict(l=20, r=20, t=40, b=20), paper_bgcolor='rgba(0,0,0,0)', font={'color': '#F8FAFC'})
            st.plotly_chart(fig, use_container_width=True)
            
        st.markdown("#### 🕸️ Player Performance Radar Profile")
        st.caption("Multivariate comparison against typical match lobby averages (0-100 normalized score):")
        
        mobility_score = min(100, int((walk_distance + ride_distance) / 3500.0 * 100))
        combat_score = min(100, int((kills * 15 + damage_dealt / 8.0)))
        survival_score = min(100, int((boosts * 12 + heals * 8)))
        support_score = min(100, int((revives * 30 + assists * 20)))
        loot_score = min(100, int(weapons_acquired * 15))
        
        categories = ['Mobility', 'Combat', 'Survival Item', 'Support', 'Loot Economy']
        player_values = [mobility_score, combat_score, survival_score, support_score, loot_score]
        benchmark_values = [45, 30, 25, 20, 40]
        
        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(
            r=player_values, theta=categories, fill='toself',
            name='Current Player', line_color='#F59E0B', fillcolor='rgba(245, 158, 11, 0.25)'
        ))
        fig_radar.add_trace(go.Scatterpolar(
            r=benchmark_values, theta=categories, fill='toself',
            name='Lobby Average', line_color='#38BDF8', fillcolor='rgba(56, 189, 248, 0.12)'
        ))
        fig_radar.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 100], tickfont=dict(color='#64748B'), gridcolor='rgba(255, 255, 255, 0.08)'),
                angularaxis=dict(gridcolor='rgba(255, 255, 255, 0.08)'),
                bgcolor='rgba(15, 23, 42, 0.6)'
            ),
            showlegend=True,
            legend=dict(font=dict(color='#F8FAFC')),
            height=380,
            margin=dict(l=40, r=40, t=20, b=20),
            paper_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig_radar, use_container_width=True)

# =============================================================================
# View 3: Batch CSV Prediction
# =============================================================================
elif page == "📁 Batch CSV Prediction":
    st.markdown("<div class='hero-title'>BATCH TELEMETRY SCORING</div>", unsafe_allow_html=True)
    st.markdown("<div class='hero-subtitle'>High-Throughput Match Placement Analysis Engine</div>", unsafe_allow_html=True)
    
    if artifact is None:
        st.error("Model artifact not found! Run `python train_model.py` to generate `model/best_model.pkl`.")
        st.stop()
        
    st.write(
        """
        Upload raw player telemetry datasets in CSV format. The pipeline automatically validates schema requirements, 
        constructs all 39 engineered features, generates placement predictions, and outputs interactive diagnostic charts.
        """
    )
    
    sample_df = pd.DataFrame([
        {
            'Id': 'sample_player_1', 'groupId': 'grp_1', 'matchId': 'match_1',
            'assists': 1, 'boosts': 3, 'damageDealt': 280.5, 'DBNOs': 2, 'headshotKills': 1,
            'heals': 2, 'killPlace': 18, 'kills': 2, 'killStreaks': 1, 'longestKill': 45.0,
            'matchDuration': 1420, 'matchType': 'squad-fpp', 'maxPlace': 28, 'numGroups': 27,
            'revives': 0, 'rideDistance': 1200.0, 'roadKills': 0, 'swimDistance': 0.0,
            'teamKills': 0, 'vehicleDestroys': 0, 'walkDistance': 2100.0, 'weaponsAcquired': 4
        },
        {
            'Id': 'sample_player_2', 'groupId': 'grp_2', 'matchId': 'match_1',
            'assists': 0, 'boosts': 0, 'damageDealt': 45.0, 'DBNOs': 0, 'headshotKills': 0,
            'heals': 0, 'killPlace': 75, 'kills': 0, 'killStreaks': 0, 'longestKill': 0.0,
            'matchDuration': 1420, 'matchType': 'squad-fpp', 'maxPlace': 28, 'numGroups': 27,
            'revives': 0, 'rideDistance': 0.0, 'roadKills': 0, 'swimDistance': 0.0,
            'teamKills': 0, 'vehicleDestroys': 0, 'walkDistance': 150.0, 'weaponsAcquired': 1
        }
    ])
    
    csv_template = sample_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        "📥 Download Pre-Formatted CSV Template",
        data=csv_template,
        file_name="pubg_sample_template.csv",
        mime="text/csv"
    )
    
    uploaded_file = st.file_uploader("Upload Player Telemetry CSV:", type=["csv"])
    
    if uploaded_file is not None:
        try:
            df_upload = pd.read_csv(uploaded_file)
            st.success(f"File uploaded successfully! Loaded **{df_upload.shape[0]:,}** rows and **{df_upload.shape[1]}** columns.")
            
            with st.expander("Preview Uploaded Raw Telemetry (Top 5 Rows)", expanded=False):
                st.dataframe(df_upload.head(5), use_container_width=True)
                
            with st.spinner("Executing 39-feature transformation and model inference..."):
                t_infer_start = time.time()
                X_batch = process_batch_dataframe(df_upload, artifact['feature_names'])
                model = artifact['model']
                preds = np.clip(model.predict(X_batch), 0.0, 1.0)
                infer_duration = time.time() - t_infer_start
                
            df_results = df_upload.copy()
            df_results['Predicted_winPlacePerc'] = preds.round(4)
            df_results['Placement_Tier'] = df_results['Predicted_winPlacePerc'].apply(assign_tier)
            
            st.markdown("### 📊 Batch Scoring Results Summary")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Scored Records", f"{len(preds):,}")
            c2.metric("Median Predicted Placement", f"{np.median(preds):.4f}")
            c3.metric("Top 5% Champions", f"{(preds >= 0.95).sum():,}")
            c4.metric("Inference Time", f"{infer_duration:.2f}s")
            
            pcol1, pcol2 = st.columns(2)
            with pcol1:
                fig_hist = px.histogram(
                    df_results, x='Predicted_winPlacePerc', nbins=30,
                    title="Predicted Placement Distribution",
                    color_discrete_sequence=['#F59E0B'],
                    marginal="box"
                )
                fig_hist.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(15, 23, 42, 0.6)',
                    font=dict(color='#F8FAFC'),
                    xaxis=dict(gridcolor='rgba(255, 255, 255, 0.08)'),
                    yaxis=dict(gridcolor='rgba(255, 255, 255, 0.08)')
                )
                st.plotly_chart(fig_hist, use_container_width=True)
                
            with pcol2:
                fig_scatter = px.scatter(
                    df_results.head(1000), x='walkDistance', y='Predicted_winPlacePerc',
                    color='Placement_Tier',
                    title="Walk Distance vs. Predicted Placement (Top 1,000)",
                    color_discrete_map={
                        'Top 5% Champion': '#F59E0B',
                        'Top 20% Elite': '#38BDF8',
                        'Top 50% Competitive': '#34D399',
                        'Lower 50% Casual': '#FB923C',
                        'Bottom 20% Hot-Drop': '#F43F5E'
                    }
                )
                fig_scatter.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(15, 23, 42, 0.6)',
                    font=dict(color='#F8FAFC'),
                    xaxis=dict(gridcolor='rgba(255, 255, 255, 0.08)'),
                    yaxis=dict(gridcolor='rgba(255, 255, 255, 0.08)')
                )
                st.plotly_chart(fig_scatter, use_container_width=True)
                
            st.markdown("### 📋 Prediction Results Data Table")
            display_cols = [c for c in ['Id', 'matchId', 'walkDistance', 'killPlace', 'kills', 'damageDealt', 'boosts', 'Predicted_winPlacePerc', 'Placement_Tier'] if c in df_results.columns]
            st.dataframe(df_results[display_cols].head(100), use_container_width=True)
            
            csv_result = df_results.to_csv(index=False).encode('utf-8')
            st.download_button(
                "💾 Download Full Scored Predictions CSV",
                data=csv_result,
                file_name="pubg_scored_predictions.csv",
                mime="text/csv"
            )
            
        except Exception as e:
            st.error(f"Error processing batch CSV: {e}")

# =============================================================================
# View 4: Model Benchmarking
# =============================================================================
elif page == "📊 Model Benchmarking":
    st.markdown("<div class='hero-title'>MODEL BENCHMARKING</div>", unsafe_allow_html=True)
    st.markdown("<div class='hero-subtitle'>Comparative Evaluation Across 9 Machine Learning Algorithms</div>", unsafe_allow_html=True)
    
    if artifact is None:
        st.error("Model artifact not found! Run `python train_model.py` to generate `model/best_model.pkl`.")
        st.stop()
        
    comp_df = artifact.get('comparison_table', pd.DataFrame())
    
    st.markdown("### 🏆 Comprehensive Model Comparison Table")
    st.write("All metrics below are derived from actual out-of-sample test match evaluations:")
    st.dataframe(
        comp_df.style.highlight_min(subset=['Test MAE', 'Test RMSE', 'Test MSE'], color='#1A3E2F')
                     .highlight_max(subset=['Test R²'], color='#1A3E2F')
                     .format({
                         'Test MAE': '{:.4f}', 'Test RMSE': '{:.4f}', 'Test MSE': '{:.6f}',
                         'Test R²': '{:.4f}', 'Train MAE': '{:.4f}', 'Train R²': '{:.4f}',
                         'Fit Time (s)': '{:.2f}'
                     }),
        use_container_width=True
    )
    
    st.markdown("""
    <div class='disclaimer-box'>
        <b style='color:#FBBF24;'>💡 Model Comparison & Champion Selection:</b><br>
        • <b>Tuned HistGradientBoosting</b> decisively achieves the best results across all evaluated metrics: <b>lowest Test MAE (0.0545)</b>, <b>lowest Test RMSE (0.0762)</b>, <b>lowest Test MSE (0.0058)</b>, and <b>highest explained variance (R² = 0.9388)</b>.<br>
        • <b>XGBoost Regressor</b> is the close runner-up with Test MAE of <b>0.0546</b> and Test RMSE of <b>0.0765</b> (R² = 0.9383).<br>
        • <b>Technical Selection:</b> Tuned HistGradientBoosting (with optimal parameters <code>learning_rate=0.08, max_iter=150, max_leaf_nodes=63, min_samples_leaf=20</code> tuned via leak-free <code>GroupKFold</code> on <code>matchId</code>) is selected as the primary champion model. It runs natively in pure Scikit-Learn without external C++ runtime dependencies.
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    st.markdown("### 📈 Multi-Metric Comparative Visualizations")
    tab1, tab2, tab3 = st.tabs(["📉 Mean Absolute Error (MAE)", "📉 Root Mean Squared Error (RMSE)", "📈 Variance Explained (R²)"])
    
    with tab1:
        fig_mae = px.bar(
            comp_df.sort_values('Test MAE'), x='Test MAE', y='Model', orientation='h',
            title="Test Mean Absolute Error Across Models (Lower is Better)",
            color='Test MAE', color_continuous_scale='Oranges_r'
        )
        fig_mae.update_layout(
            height=400, margin=dict(l=20, r=20, t=40, b=20),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(15, 23, 42, 0.6)',
            font=dict(color='#F8FAFC'),
            xaxis=dict(gridcolor='rgba(255, 255, 255, 0.08)'),
            yaxis=dict(gridcolor='rgba(255, 255, 255, 0.08)')
        )
        st.plotly_chart(fig_mae, use_container_width=True)
        
    with tab2:
        fig_rmse = px.bar(
            comp_df.sort_values('Test RMSE'), x='Test RMSE', y='Model', orientation='h',
            title="Test Root Mean Squared Error Across Models (Lower is Better)",
            color='Test RMSE', color_continuous_scale='Purples_r'
        )
        fig_rmse.update_layout(
            height=400, margin=dict(l=20, r=20, t=40, b=20),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(15, 23, 42, 0.6)',
            font=dict(color='#F8FAFC'),
            xaxis=dict(gridcolor='rgba(255, 255, 255, 0.08)'),
            yaxis=dict(gridcolor='rgba(255, 255, 255, 0.08)')
        )
        st.plotly_chart(fig_rmse, use_container_width=True)
        
    with tab3:
        fig_r2 = px.bar(
            comp_df.sort_values('Test R²', ascending=False), x='Test R²', y='Model', orientation='h',
            title="Test R² Score Across Models (Higher is Better)",
            color='Test R²', color_continuous_scale='Teal'
        )
        fig_r2.update_layout(
            height=400, margin=dict(l=20, r=20, t=40, b=20),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(15, 23, 42, 0.6)',
            font=dict(color='#F8FAFC'),
            xaxis=dict(gridcolor='rgba(255, 255, 255, 0.08)'),
            yaxis=dict(gridcolor='rgba(255, 255, 255, 0.08)')
        )
        st.plotly_chart(fig_r2, use_container_width=True)
        
    if 'feature_importance' in artifact:
        st.markdown("---")
        st.markdown("### 🌲 Permutation Feature Importance (Champion Model)")
        st.write("Measures the degradation in out-of-sample Test MAE when feature columns are randomly shuffled:")
        feat_df = artifact['feature_importance'].head(15)
        
        fig_feat = px.bar(
            feat_df.sort_values('Importance', ascending=True),
            x='Importance', y='Feature', orientation='h',
            title="Top 15 Predictive Features by Permutation Importance",
            color='Importance', color_continuous_scale='Viridis'
        )
        fig_feat.update_layout(
            height=480, margin=dict(l=20, r=20, t=40, b=20),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(15, 23, 42, 0.6)',
            font=dict(color='#F8FAFC'),
            xaxis=dict(gridcolor='rgba(255, 255, 255, 0.08)'),
            yaxis=dict(gridcolor='rgba(255, 255, 255, 0.08)')
        )
        st.plotly_chart(fig_feat, use_container_width=True)

# =============================================================================
# View 5: Project Architecture & Documentation
# =============================================================================
elif page == "ℹ️ Project Architecture":
    st.markdown("<div class='hero-title'>PROJECT ARCHITECTURE</div>", unsafe_allow_html=True)
    st.markdown("<div class='hero-subtitle'>Methodology, Machine Learning Pipeline & Technical Documentation</div>", unsafe_allow_html=True)
    
    st.markdown("""
    ### 📌 Project Background & Live Deployment
    - **Live Application URL:** [https://pubg-insightx.streamlit.app/](https://pubg-insightx.streamlit.app/)
    - **GitHub Repository:** [https://github.com/abhayraj04/PUBG-InsightX](https://github.com/abhayraj04/PUBG-InsightX)
    - **Capstone Examination:** DataMites™ Certified Data Scientist (`PRCP-1012-GameWinnerPred`)
    - **Author:** Abhay Raj
    
    ### 📂 Dataset Provenance
    - **Source:** [Official DataMites CloudFront Repository](https://d3ilbtxij3aepc.cloudfront.net/projects/CDS-Capstone-Projects/PRCP-1012-GameWinnerPred.zip)
    - **Local Dataset:** `Data/pubg.csv` (4,446,966 records × 29 columns)
    - **Data Integrity:** Fully audited for 0 duplicate records, single null row mathematical resolution, and telemetry anomaly removal.
    
    ### 🛠️ Technology Stack
    - **Core ML & Data:** Python 3.10+, NumPy, Pandas, Scikit-Learn, SciPy
    - **Advanced Ensembles:** HistGradientBoostingRegressor, XGBoost, Random Forest
    - **Interpretability:** Permutation Importance, SHAP (SHapley Additive exPlanations)
    - **Web Framework:** Streamlit, Plotly Express & Graph Objects
    - **Model Persistence:** Joblib Serialization (`model/best_model.pkl`)
    
    ### ⚙️ Leak-Free Methodology
    1. **Match-Aware Splitting:** Standard row-wise random train/test splits severely leak data because teammates and rivals in the same match share competition dynamics. This project enforces `GroupShuffleSplit` on `matchId`, ensuring $\\text{Train Matches} \\cap \\text{Test Matches} = \\emptyset$.
    2. **Group Team Mechanics:** In PUBG, all teammates finish together. The survival of the top player elevates all teammates. Group-aggregated metrics (`group_max_walkDistance`, `group_totalDistance_mean`) capture this real-world team mechanic.
    3. **Anomalous Telemetry Filtering:** Threshold-based filtering of physically impossible records (zero-movement players with multiple kills, sniper kills $>1,000$m exceeding rendering limits, inventory overflows) to protect regression loss functions from distortion. Note that threshold filtering identifies suspicious anomalies and telemetry artifacts, but does not establish cheating.
    
    ### ⚠️ Limitations & Future Enhancements
    - **Post-Match Feature Nuance:** `winPlacePerc` is an ex-post placement percentile, and features such as `killPlace` and group aggregations are accumulated over the match. This model provides retroactive placement assessment based on completed performance rather than pre-match outcome prediction.
    - **Sampling Limitation:** Modeling runs on a match-aware sample of complete matches (1,000 matches, ~93k records) to ensure RAM stability during ensemble training; player historical MMR is not provided in public telemetry.
    - **Future Work:** Integration with live gaming telemetry streaming (WebSockets/Kafka) for real-time win probability forecasting; distributed training across PySpark for whole-dataset (4.45M) scale.
    """)

# -----------------------------------------------------------------------------
# Footer
# -----------------------------------------------------------------------------
st.markdown("---")
st.caption("PUBG-InsightX • Author: Abhay Raj • [Live Web Dashboard](https://pubg-insightx.streamlit.app/) • [GitHub Repository](https://github.com/abhayraj04/PUBG-InsightX)")
