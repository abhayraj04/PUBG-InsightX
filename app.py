"""
app.py
PUBG-InsightX: PUBG Game Winner Prediction - Interactive Streamlit Web Application
Certified Data Scientist Capstone Project (PRCP-1012-GameWinnerPred)
Author: Abhay Raj
Live App: https://pubg-insightx.streamlit.app/
"""

import os
import sys
import time
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# -----------------------------------------------------------------------------
# 1. Page Configuration & Premium CSS Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="PUBG-InsightX | Placement Predictor",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom High-End Styling with Google Fonts & Tactical Gaming UI
st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@600;800;900&family=Rajdhani:wght@500;600;700&family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">

<style>
    /* Global Base */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    /* Hero Title Styling */
    .hero-title {
        font-family: 'Orbitron', sans-serif;
        font-size: 2.6rem;
        font-weight: 900;
        letter-spacing: 0.05em;
        background: linear-gradient(90deg, #F1A80A 0%, #FFD700 50%, #FFA500 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 2px;
        text-shadow: 0 0 25px rgba(241, 168, 10, 0.25);
    }
    .hero-subtitle {
        font-family: 'Rajdhani', sans-serif;
        font-size: 1.25rem;
        font-weight: 600;
        color: #94A3B8;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 24px;
    }
    
    /* Glassmorphism Metric Cards */
    .metric-container {
        display: flex;
        gap: 15px;
        margin-bottom: 25px;
    }
    .metric-card {
        background: linear-gradient(135deg, rgba(26, 32, 44, 0.85) 0%, rgba(15, 23, 42, 0.95) 100%);
        border: 1px solid rgba(241, 168, 10, 0.2);
        border-radius: 14px;
        padding: 20px 16px;
        text-align: center;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.5), 0 8px 10px -6px rgba(0, 0, 0, 0.5);
        backdrop-filter: blur(12px);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        position: relative;
        overflow: hidden;
    }
    .metric-card::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0; height: 3px;
        background: linear-gradient(90deg, transparent, #F1A80A, transparent);
    }
    .metric-card:hover {
        transform: translateY(-4px);
        border-color: #F1A80A;
        box-shadow: 0 15px 30px -5px rgba(241, 168, 10, 0.2);
    }
    .metric-value {
        font-family: 'Orbitron', sans-serif;
        font-size: 2.1rem;
        font-weight: 800;
        color: #F1A80A;
        line-height: 1.1;
    }
    .metric-label {
        font-family: 'Rajdhani', sans-serif;
        font-size: 0.9rem;
        font-weight: 600;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-top: 6px;
    }
    
    /* Badges & Status Pills */
    .badge-live {
        background: linear-gradient(135deg, rgba(34, 197, 94, 0.15) 0%, rgba(22, 101, 52, 0.25) 100%);
        color: #4ADE80;
        border: 1px solid rgba(74, 222, 128, 0.4);
        padding: 6px 14px;
        border-radius: 20px;
        font-size: 0.82rem;
        font-weight: 700;
        display: inline-flex;
        align-items: center;
        gap: 6px;
        box-shadow: 0 0 15px rgba(34, 197, 94, 0.2);
    }
    .badge-github {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.8) 0%, rgba(15, 23, 42, 0.9) 100%);
        color: #E2E8F0;
        border: 1px solid rgba(148, 163, 184, 0.3);
        padding: 6px 14px;
        border-radius: 20px;
        font-size: 0.82rem;
        font-weight: 600;
        display: inline-flex;
        align-items: center;
        gap: 6px;
        text-decoration: none;
    }
    .badge-github:hover {
        border-color: #F1A80A;
        color: #F1A80A;
    }
    
    /* Section Content Card */
    .content-box {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.5) 0%, rgba(15, 23, 42, 0.7) 100%);
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 12px;
        padding: 22px;
        margin-bottom: 20px;
        backdrop-filter: blur(8px);
    }
    
    /* Highlight Winner Banner */
    .winner-banner {
        background: linear-gradient(135deg, rgba(241, 168, 10, 0.15) 0%, rgba(217, 119, 6, 0.25) 100%);
        border: 1px solid #F1A80A;
        border-radius: 12px;
        padding: 20px;
        margin-top: 15px;
        margin-bottom: 20px;
        box-shadow: 0 0 25px rgba(241, 168, 10, 0.2);
    }
    
    /* Form Section Header */
    .form-section-title {
        font-family: 'Rajdhani', sans-serif;
        font-size: 1.15rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        color: #F1A80A;
        border-bottom: 1px solid rgba(241, 168, 10, 0.25);
        padding-bottom: 6px;
        margin-top: 14px;
        margin-bottom: 12px;
    }
    
    /* Sidebar polish */
    [data-testid="stSidebar"] {
        background-color: #0B0F17;
        border-right: 1px solid rgba(148, 163, 184, 0.1);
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
    
    if 'groupId' in df.columns:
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
        if col not in df:
            df[col] = 0.0
            
    return df[feature_cols]

# -----------------------------------------------------------------------------
# 4. Sidebar Navigation
# -----------------------------------------------------------------------------
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/en/thumb/9/9f/PlayerUnknown%27s_Battlegrounds_Mobile_logo.png/250px-PlayerUnknown%27s_Battlegrounds_Mobile_logo.png", width=140)
    st.markdown("### Navigation Menu")
    page = st.radio(
        "Select Portal View:",
        [
            "🏠 Home Dashboard",
            "🎯 Single Prediction",
            "📁 Batch CSV Prediction",
            "📊 Model Benchmarking",
            "ℹ️ Project Architecture"
        ]
    )
    st.markdown("---")
    st.markdown("### Live Deployment")
    st.markdown("""
    <div style='margin-bottom:8px;'>
        <a href='https://pubg-insightx.streamlit.app/' target='_blank' style='text-decoration:none;'>
            <span class='badge-live'>● LIVE ON CLOUD</span>
        </a>
    </div>
    """, unsafe_allow_html=True)
    st.caption("🌐 **URL:** `pubg-insightx.streamlit.app`")
    
    if artifact is not None:
        st.caption(f"**Champion:** {artifact['model_name']}")
        st.caption(f"**Features:** {len(artifact['feature_names'])} columns")
        st.caption(f"**Test MAE:** {artifact['metrics']['test_mae']:.4f} | **R²:** {artifact['metrics']['test_r2']:.4f}")
    else:
        st.error("Model artifact missing! Run `python train_model.py`.")
        
    st.markdown("---")
    st.caption("DataMites™ Certified Data Scientist")
    st.caption("Author: **Abhay Raj**")
    st.caption("[GitHub: PUBG-InsightX](https://github.com/abhayraj04/PUBG-InsightX)")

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
    <div style='margin-bottom:20px; display:flex; gap:10px;'>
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
            <div class='metric-value'>0.0547</div>
            <div class='metric-label'>Test Mean Absolute Error</div>
        </div>
        """, unsafe_allow_html=True)
    with m2:
        st.markdown("""
        <div class='metric-card'>
            <div class='metric-value'>0.0763</div>
            <div class='metric-label'>Test Root Mean Squared Error</div>
        </div>
        """, unsafe_allow_html=True)
    with m3:
        st.markdown("""
        <div class='metric-card'>
            <div class='metric-value'>93.86%</div>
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
            **PUBG-InsightX** predicts a player's final placement percentile (`winPlacePerc` $\\in [0.0, 1.0]$) 
            using comprehensive in-match telemetry across mobility, weapon efficiency, recovery item economy, and squad dynamics.
            """
        )
        st.markdown("""
        <div class='disclaimer-box'>
            <b>⚠️ Methodological Principle: Post-Match Placement vs. Pre-Match Betting</b><br>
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
            headshot_kills = st.number_input("Headshot Kills", min_value=0, max_value=30, value=d_headshots, step=1)
            kill_streaks = st.number_input("Kill Streaks", min_value=0, max_value=10, value=1 if d_kills > 0 else 0, step=1)
        with col7:
            dbnos = st.number_input("DBNOs (Knockdowns)", min_value=0, max_value=30, value=d_dbnos, step=1)
            weapons_acquired = st.number_input("Weapons Acquired", min_value=0, max_value=50, value=d_weapons, step=1)
            
        st.markdown("<div class='form-section-title'>💊 3. Recovery Items & Squad Support</div>", unsafe_allow_html=True)
        col8, col9, col10, col11 = st.columns(4)
        with col8:
            boosts = st.number_input("Boosts Consumed", min_value=0, max_value=30, value=d_boosts, step=1)
        with col9:
            heals = st.number_input("Heals Consumed", min_value=0, max_value=40, value=d_heals, step=1)
        with col10:
            assists = st.number_input("Assists", min_value=0, max_value=20, value=d_assists, step=1)
        with col11:
            revives = st.number_input("Revives", min_value=0, max_value=20, value=d_revives, step=1)
            
        st.markdown("<div class='form-section-title'>🗺️ 4. Match Context & Game Mode</div>", unsafe_allow_html=True)
        col12, col13, col14, col15 = st.columns(4)
        with col12:
            mode_options = ["squad-fpp", "duo-fpp", "solo-fpp", "squad", "duo", "solo", "custom/event"]
            mode_idx = mode_options.index(d_mode) if d_mode in mode_options else 0
            match_type = st.selectbox("Match Type", mode_options, index=mode_idx)
        with col13:
            match_duration = st.number_input("Match Duration (s)", min_value=300, max_value=3000, value=1420, step=20)
        with col14:
            max_place = st.number_input("Max Place (Lobby Capacity)", min_value=2, max_value=100, value=28, step=1)
        with col15:
            players_joined = st.number_input("Players in Lobby", min_value=10, max_value=100, value=96, step=1)

        st.markdown("<div class='form-section-title'>👥 5. Squad Telemetry Context</div>", unsafe_allow_html=True)
        with st.expander("Team Telemetry Estimation Settings (Click to expand)", expanded=False):
            st.caption(
                "Because PUBG awards placement at the team level, group features heavily influence placement. "
                "Select how to handle team context:"
            )
            team_mode = st.radio(
                "Team Context Mode:",
                [
                    "Auto-Estimate from Player Stats (Assumes team performed proportionally)",
                    "Specify Custom Team Statistics (Advanced)"
                ],
                index=0
            )
            if team_mode == "Specify Custom Team Statistics (Advanced)":
                tc1, tc2, tc3 = st.columns(3)
                with tc1:
                    custom_group_max_walk = st.number_input("Team Max Walk Distance (m)", min_value=0.0, value=walk_distance * 1.1)
                with tc2:
                    custom_group_mean_dist = st.number_input("Team Mean Total Distance (m)", min_value=0.0, value=(walk_distance + ride_distance) * 0.9)
                with tc3:
                    custom_group_mean_kills = st.number_input("Team Mean Kills", min_value=0.0, value=float(kills))
            else:
                custom_group_max_walk = None
                custom_group_mean_dist = None
                custom_group_mean_kills = None

        submit_btn = st.form_submit_button("🚀 CALCULATE PLACEMENT PERCENTILE", use_container_width=True)

    if submit_btn:
        input_data = {
            'assists': assists,
            'boosts': boosts,
            'damageDealt': damage_dealt,
            'DBNOs': dbnos,
            'headshotKills': headshot_kills,
            'heals': heals,
            'killPlace': kill_place,
            'kills': kills,
            'killStreaks': kill_streaks,
            'longestKill': longest_kill,
            'matchDuration': match_duration,
            'maxPlace': max_place,
            'numGroups': max_place - 1,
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
            <div class='metric-card' style='text-align:left; border-color:#F1A80A;'>
                <div class='metric-label'>Predicted Placement Percentile</div>
                <div class='metric-value' style='font-size:2.8rem;'>{pred_value*100:.1f}%</div>
                <div style='color:#94A3B8; font-size:0.88rem; margin-top:4px;'>winPlacePerc: <b>{pred_value:.4f}</b> (± 0.0547 error bound)</div>
            </div>
            """, unsafe_allow_html=True)
            
            if pred_value >= 0.95:
                tier = "🥇 CHICKEN DINNER TIER (TOP 5%)"
                tier_color = "#FFD700"
            elif pred_value >= 0.80:
                tier = "🥈 ELITE PODIUM TIER (TOP 20%)"
                tier_color = "#38BDF8"
            elif pred_value >= 0.50:
                tier = "🥉 COMPETITIVE MID TIER (UPPER 50%)"
                tier_color = "#4ADE80"
            elif pred_value >= 0.20:
                tier = "⚠️ EARLY CASUALTY (LOWER 50%)"
                tier_color = "#FB923C"
            else:
                tier = "💀 HOT-DROP ELIMINATION (BOTTOM 20%)"
                tier_color = "#F87171"
                
            theoretical_place = max(1, int(round(max_place - (pred_value * (max_place - 1)))))
            
            st.markdown(f"""
            <div class='content-box' style='margin-top:15px;'>
                <div style='color:#94A3B8; font-size:0.85rem; text-transform:uppercase;'>Placement Category</div>
                <div style='color:{tier_color}; font-weight:800; font-size:1.15rem; font-family:Orbitron;'>{tier}</div>
                <hr style='border-color:rgba(148,163,184,0.15); margin:10px 0;'>
                <div style='font-size:0.92rem;'>Estimated Finish Rank: <b style='color:#F1A80A;'>#{theoretical_place}</b> out of <b>{max_place}</b> squads</div>
                <div style='font-size:0.82rem; color:#64748B; margin-top:4px;'>Confidence Range: {max(0.0, pred_value-0.0547):.4f} to {min(1.0, pred_value+0.0547):.4f}</div>
            </div>
            """, unsafe_allow_html=True)
            
        with res_col2:
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=pred_value * 100,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "PLACEMENT PERCENTILE GAUGE", 'font': {'size': 16, 'color': '#F1A80A', 'family': 'Orbitron'}},
                gauge={
                    'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#475569"},
                    'bar': {'color': "#F1A80A", 'thickness': 0.3},
                    'bgcolor': "#0B0F17",
                    'borderwidth': 2,
                    'bordercolor': "#334155",
                    'steps': [
                        {'range': [0, 20], 'color': '#1F1618'},
                        {'range': [20, 50], 'color': '#211E16'},
                        {'range': [50, 80], 'color': '#142127'},
                        {'range': [80, 100], 'color': '#13261C'}
                    ],
                    'threshold': {
                        'line': {'color': "#FFFFFF", 'width': 3},
                        'thickness': 0.8,
                        'value': pred_value * 100
                    }
                }
            ))
            fig.update_layout(height=260, margin=dict(l=20, r=20, t=40, b=20), paper_bgcolor='rgba(0,0,0,0)')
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
            name='Current Player', line_color='#F1A80A', fillcolor='rgba(241, 168, 10, 0.35)'
        ))
        fig_radar.add_trace(go.Scatterpolar(
            r=benchmark_values, theta=categories, fill='toself',
            name='Lobby Average', line_color='#38BDF8', fillcolor='rgba(56, 189, 248, 0.15)'
        ))
        fig_radar.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 100], tickfont=dict(color='#64748B')),
                bgcolor='#0F172A'
            ),
            showlegend=True,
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
                
            if st.button("🚀 EXECUTE BATCH PREDICTION PIPELINE", use_container_width=True):
                with st.spinner("Processing 39-feature pipeline & scoring records..."):
                    t0 = time.time()
                    X_batch = process_batch_dataframe(df_upload, artifact['feature_names'])
                    
                    model = artifact['model']
                    preds = np.clip(model.predict(X_batch), 0.0, 1.0)
                    duration = time.time() - t0
                    
                    df_results = df_upload.copy()
                    df_results['Predicted_winPlacePerc'] = preds.round(4)
                    
                    def assign_tier(p):
                        if p >= 0.95: return 'Top 5% Champion'
                        elif p >= 0.80: return 'Top 20% Elite'
                        elif p >= 0.50: return 'Upper Mid Tier'
                        elif p >= 0.20: return 'Lower Mid Tier'
                        else: return 'Bottom 20%'
                    df_results['Placement_Tier'] = df_results['Predicted_winPlacePerc'].apply(assign_tier)
                    
                st.success(f"Batch prediction complete in **{duration:.2f} seconds** ({len(preds)/duration:.0f} records/sec)!")
                
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Total Records Scored", f"{len(preds):,}")
                c2.metric("Mean Predicted Percentile", f"{preds.mean():.4f}")
                c3.metric("Top 5% Champions", f"{(preds >= 0.95).sum():,}")
                c4.metric("Early Casualties (<0.20)", f"{(preds < 0.20).sum():,}")
                
                vcol1, vcol2 = st.columns(2)
                with vcol1:
                    fig_hist = px.histogram(
                        df_results, x='Predicted_winPlacePerc', nbins=30,
                        title="Predicted Placement Percentile Distribution",
                        color_discrete_sequence=['#F1A80A'], marginal='box'
                    )
                    fig_hist.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20), paper_bgcolor='rgba(0,0,0,0)')
                    st.plotly_chart(fig_hist, use_container_width=True)
                    
                with vcol2:
                    if 'walkDistance' in df_results.columns:
                        fig_scatter = px.scatter(
                            df_results.head(1000), x='walkDistance', y='Predicted_winPlacePerc',
                            color='kills' if 'kills' in df_results.columns else None,
                            title="Predicted Percentile vs. Walk Distance (Sample)",
                            color_continuous_scale='Viridis'
                        )
                        fig_scatter.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20), paper_bgcolor='rgba(0,0,0,0)')
                        st.plotly_chart(fig_scatter, use_container_width=True)
                
                st.markdown("### 📋 Prediction Output Data")
                display_cols = [c for c in ['Id', 'groupId', 'matchId', 'walkDistance', 'kills', 'damageDealt', 'boosts', 'Predicted_winPlacePerc', 'Placement_Tier'] if c in df_results.columns]
                st.dataframe(df_results[display_cols].head(100), use_container_width=True)
                
                out_csv = df_results.to_csv(index=False).encode('utf-8')
                st.download_button(
                    "💾 Download Full Batch Predictions (CSV)",
                    data=out_csv,
                    file_name="pubg_predictions_output.csv",
                    mime="text/csv",
                    use_container_width=True
                )
                
        except Exception as e:
            st.error(f"Error processing CSV file: {e}")

# =============================================================================
# View 4: Model Benchmarking
# =============================================================================
elif page == "📊 Model Benchmarking":
    st.markdown("<div class='hero-title'>BENCHMARK SUITE</div>", unsafe_allow_html=True)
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
        <b>💡 Model Selection & Optimization Trade-off:</b><br>
        • <b>XGBoost Regressor</b> achieves the lowest Test MAE (<b>0.0546</b>), optimizing for minimum absolute residual error.<br>
        • <b>Tuned HistGradientBoosting</b> achieves the lowest Test RMSE (<b>0.0763</b>), lowest Test MSE (<b>0.0058</b>), and highest explained variance (<b>R² = 0.9386</b>), with a Test MAE of 0.0547.<br>
        • <b>Selection Justification:</b> Tuned HistGradientBoosting is selected as the deployable champion model because it penalizes extreme outlier mispredictions more heavily (via lower RMSE/MSE), captures maximum placement variance, and provides pure Scikit-Learn native deployment without external C++ runtime dependencies.
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    st.markdown("### 📈 Multi-Metric Comparative Visualizations")
    tab1, tab2, tab3 = st.tabs(["📉 Mean Absolute Error (MAE)", "📉 Root Mean Squared Error (RMSE)", "📈 Variance Explained (R²)"])
    
    with tab1:
        fig_mae = px.bar(
            comp_df.sort_values('Test MAE'), x='Test MAE', y='Model', orientation='h',
            title="Test Mean Absolute Error Across Models (Lower is Better)",
            color='Test MAE', color_continuous_scale='Reds_r'
        )
        fig_mae.update_layout(height=400, margin=dict(l=20, r=20, t=40, b=20), paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_mae, use_container_width=True)
        
    with tab2:
        fig_rmse = px.bar(
            comp_df.sort_values('Test RMSE'), x='Test RMSE', y='Model', orientation='h',
            title="Test Root Mean Squared Error Across Models (Lower is Better)",
            color='Test RMSE', color_continuous_scale='Viridis_r'
        )
        fig_rmse.update_layout(height=400, margin=dict(l=20, r=20, t=40, b=20), paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_rmse, use_container_width=True)
        
    with tab3:
        fig_r2 = px.bar(
            comp_df.sort_values('Test R²', ascending=False), x='Test R²', y='Model', orientation='h',
            title="Test R² Score Across Models (Higher is Better)",
            color='Test R²', color_continuous_scale='Greens'
        )
        fig_r2.update_layout(height=400, margin=dict(l=20, r=20, t=40, b=20), paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_r2, use_container_width=True)
        
    if 'feature_importance' in artifact:
        st.markdown("---")
        st.markdown("### 🌲 Permutation Feature Importance (Champion Model)")
        st.write("Measures the degradation in out-of-sample Test MAE when feature columns are randomly shuffled:")
        feat_df = artifact['feature_importance'].head(15)
        
        fig_feat = px.bar(
            feat_df.sort_values('Importance'), x='Importance', y='Feature', orientation='h',
            title="Top 15 Predictive Features by Permutation Importance",
            color='Importance', color_continuous_scale='Viridis'
        )
        fig_feat.update_layout(height=450, margin=dict(l=20, r=20, t=40, b=20), paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_feat, use_container_width=True)

# =============================================================================
# View 5: Project Architecture
# =============================================================================
elif page == "ℹ️ Project Architecture":
    st.markdown("<div class='hero-title'>PROJECT ARCHITECTURE</div>", unsafe_allow_html=True)
    st.markdown("<div class='hero-subtitle'>Methodology, Data Engineering & Verification Protocols</div>", unsafe_allow_html=True)
    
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
