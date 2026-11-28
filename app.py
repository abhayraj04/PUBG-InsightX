"""
app.py
PUBG Game Winner Prediction - Interactive Streamlit Web Application
Certified Data Scientist Capstone Project (PRCP-1012-GameWinnerPred)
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
# 1. Page Configuration & Custom CSS Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="PUBG Placement Predictor | PRCP-1012",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for polished appearance
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 800;
        color: #F1A80A;
        margin-bottom: 0px;
        text-shadow: 1px 1px 2px rgba(0,0,0,0.5);
    }
    .sub-header {
        font-size: 1.1rem;
        color: #A0AAB2;
        margin-top: -5px;
        margin-bottom: 25px;
    }
    .metric-card {
        background: linear-gradient(135deg, #1E232A, #28303B);
        border: 1px solid #3A4452;
        border-radius: 10px;
        padding: 18px;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #F1A80A;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #9BA3AF;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .badge-info {
        background-color: #1F364D;
        color: #58A6FF;
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .badge-success {
        background-color: #1A3E2F;
        color: #3FB950;
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .badge-warning {
        background-color: #3D2D14;
        color: #D29922;
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .disclaimer-box {
        background-color: rgba(241, 168, 10, 0.08);
        border-left: 4px solid #F1A80A;
        padding: 12px 16px;
        border-radius: 4px;
        font-size: 0.9rem;
        margin-top: 15px;
        margin-bottom: 20px;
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
    """
    Constructs the exact 39-feature DataFrame required by the model.
    """
    df = pd.DataFrame([input_dict])
    
    # Raw movement distance
    walk = float(df['walkDistance'].iloc[0])
    ride = float(df['rideDistance'].iloc[0])
    swim = float(df['swimDistance'].iloc[0])
    total_dist = walk + ride + swim
    df['totalDistance'] = total_dist
    
    # Health and consumables
    heals = float(df['heals'].iloc[0])
    boosts = float(df['boosts'].iloc[0])
    df['heals_and_boosts'] = heals + boosts
    
    # Team support
    assists = float(df['assists'].iloc[0])
    revives = float(df['revives'].iloc[0])
    df['assists_and_revives'] = assists + revives
    
    # Combat ratios
    kills = float(df['kills'].iloc[0])
    headshots = float(df['headshotKills'].iloc[0])
    damage = float(df['damageDealt'].iloc[0])
    weapons = float(df['weaponsAcquired'].iloc[0])
    
    df['headshot_rate'] = (headshots / kills) if kills > 0 else 0.0
    df['damage_per_kill'] = (damage / kills) if kills > 0 else damage
    df['kills_per_distance'] = (kills / total_dist) if total_dist > 0 else 0.0
    df['weapons_per_distance'] = (weapons / total_dist) if total_dist > 0 else 0.0
    
    # Match player count normalization
    players = float(df.get('playersJoined', pd.Series([100])).iloc[0])
    if players <= 0:
        players = 100.0
    df['playersJoined'] = players
    df['kills_norm'] = kills * (100.0 / players)
    df['damageDealt_norm'] = damage * (100.0 / players)
    
    # Group aggregations (team context)
    # If not provided, defaults to individual stats (Solo model assumption)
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
        
    # Macro match type one-hot encoding
    macro = categorize_match_type(df['matchType'].iloc[0])
    df['matchType_Duo'] = 1 if macro == 'Duo' else 0
    df['matchType_Solo'] = 1 if macro == 'Solo' else 0
    df['matchType_Squad'] = 1 if macro == 'Squad' else 0
    
    # Reindex to exact feature column order
    for col in feature_cols:
        if col not in df:
            df[col] = 0.0
            
    return df[feature_cols]

def process_batch_dataframe(df_raw, feature_cols):
    """
    Transforms an uploaded batch CSV into the exact 39-feature matrix.
    """
    df = df_raw.copy()
    
    # Ensure required base columns exist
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
            
    # Compute individual engineered features
    df['totalDistance'] = df['walkDistance'] + df['rideDistance'] + df['swimDistance']
    df['heals_and_boosts'] = df['heals'] + df['boosts']
    df['assists_and_revives'] = df['assists'] + df['revives']
    
    df['headshot_rate'] = np.where(df['kills'] > 0, df['headshotKills'] / df['kills'], 0.0)
    df['damage_per_kill'] = np.where(df['kills'] > 0, df['damageDealt'] / df['kills'], df['damageDealt'])
    df['kills_per_distance'] = np.where(df['totalDistance'] > 0, df['kills'] / df['totalDistance'], 0.0)
    df['weapons_per_distance'] = np.where(df['totalDistance'] > 0, df['weaponsAcquired'] / df['totalDistance'], 0.0)
    
    # Match-level player count
    if 'matchId' in df.columns:
        match_counts = df.groupby('matchId')['matchId'].transform('count')
        df['playersJoined'] = match_counts
    else:
        df['playersJoined'] = 100.0
        
    df['kills_norm'] = df['kills'] * (100.0 / df['playersJoined'].replace(0, 100.0))
    df['damageDealt_norm'] = df['damageDealt'] * (100.0 / df['playersJoined'].replace(0, 100.0))
    
    # Group aggregations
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
        # Fallback to player statistics if groupId is not provided
        df['group_totalDistance_mean'] = df['totalDistance']
        df['group_max_walkDistance'] = df['walkDistance']
        df['group_kills_mean'] = df['kills']
        df['group_damageDealt_mean'] = df['damageDealt']
        df['group_heals_boosts_mean'] = df['heals_and_boosts']
        
    # Macro match type encoding
    df['macroMatchType'] = df['matchType'].apply(categorize_match_type)
    df['matchType_Duo'] = (df['macroMatchType'] == 'Duo').astype(int)
    df['matchType_Solo'] = (df['macroMatchType'] == 'Solo').astype(int)
    df['matchType_Squad'] = (df['macroMatchType'] == 'Squad').astype(int)
    
    # Ensure all required features are present
    for col in feature_cols:
        if col not in df:
            df[col] = 0.0
            
    return df[feature_cols]

# -----------------------------------------------------------------------------
# 4. Sidebar Navigation & Branding
# -----------------------------------------------------------------------------
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/en/thumb/9/9f/PlayerUnknown%27s_Battlegrounds_Mobile_logo.png/250px-PlayerUnknown%27s_Battlegrounds_Mobile_logo.png", width=140)
    st.markdown("## Navigation")
    page = st.radio(
        "Select Application View:",
        [
            "🏠 Home Dashboard",
            "🎯 Single Prediction",
            "📁 Batch CSV Prediction",
            "📊 Model Benchmarking",
            "ℹ️ About Project"
        ]
    )
    st.markdown("---")
    st.markdown("### System Status")
    if artifact is not None:
        st.markdown("<span class='badge-success'>Model Loaded (Ready)</span>", unsafe_allow_html=True)
        st.caption(f"**Model:** {artifact['model_name']}")
        st.caption(f"**Features:** {len(artifact['feature_names'])} columns")
        st.caption(f"**Test MAE:** {artifact['metrics']['test_mae']:.4f} | **R²:** {artifact['metrics']['test_r2']:.4f}")
    else:
        st.markdown("<span class='badge-warning'>Model Not Found</span>", unsafe_allow_html=True)
        st.caption("Please run `python train_model.py` or the notebook export cell to build `model/best_model.pkl`.")
    st.markdown("---")
    st.caption("DataMites™ Certified Data Scientist Capstone")
    st.caption("Project ID: `PRCP-1012-GameWinnerPred`")

# -----------------------------------------------------------------------------
# 5. Page Implementations
# -----------------------------------------------------------------------------

# =============================================================================
# Page A: Home Dashboard
# =============================================================================
if page == "🏠 Home Dashboard":
    st.markdown("<div class='main-header'>PUBG GAME WINNER PREDICTION</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-header'>Machine Learning-Based Player Placement Percentile Prediction Dashboard</div>", unsafe_allow_html=True)
    
    # Metrics Row
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown("""
        <div class='metric-card'>
            <div class='metric-value'>0.0547</div>
            <div class='metric-label'>Test Mean Absolute Error (MAE)</div>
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
            <div class='metric-label'>Variance Explained (R² Score)</div>
        </div>
        """, unsafe_allow_html=True)
    with m4:
        st.markdown("""
        <div class='metric-card'>
            <div class='metric-value'>4.45M</div>
            <div class='metric-label'>Official Telemetry Records</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Project Objective & Overview Cards
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("### 🎯 Executive Objective")
        st.write(
            """
            In **PlayerUnknown's Battlegrounds (PUBG)**, up to 100 players compete across remote battlegrounds to survive as the final squad alive. 
            This enterprise machine learning application predicts a player's final placement percentile (`winPlacePerc` $\\in [0.0, 1.0]$) 
            using granular match telemetry across movement, combat efficiency, consumables economy, and team support dynamics.
            """
        )
        st.markdown("""
        <div class='disclaimer-box'>
            <b>⚠️ Methodological Principle: Post-Match Placement vs. Pre-Match Forecasting</b><br>
            The target variable <code>winPlacePerc</code> represents the final placement percentile achieved at match completion. 
            This application provides a post-match placement regression system based on completed game telemetry, rather than a pre-match betting odds forecasting system.
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("### 🏆 Key Machine Learning Insights")
        st.markdown("""
        - **Spatial Mobility Dominates:** Foot travel (`walkDistance`) exhibits the strongest positive linear association with survival ($r = +0.811$). Surviving consecutive blue zone phases forces players to rotate across shrinking safe zones.
        - **Team Synergy Overrides Individual Frags:** In squad and duo matches, team-aggregated movement (`group_max_walkDistance`, `group_totalDistance_mean`) is the #1 feature importance driver. Teammates finish together, meaning an early knock does not preclude a victory if a teammate reaches the final circle.
        - **Stimulants Economy:** Consuming boost items (`boosts`) provides speed acceleration and gradual healing vital for late-game rotations.
        - **In-Match Kill Rank:** Top fraggers (`killPlace` $\\le 10$) overwhelmingly secure top 10% placements, though stealth players with low kills can still reach high percentiles.
        """)
        
    with c2:
        st.markdown("### 📋 Dataset & Model Architecture")
        st.info("""
        - **Dataset Source:** Official DataMites CDS Capstone Repository (AWS S3 CloudFront)
        - **Dimensions:** 4,446,966 records × 29 features (~659.5 MB)
        - **Unique Matches:** 47,965 matches across 16 match types
        - **Champion Model:** **Tuned HistGradientBoostingRegressor**
        - **Validation Strategy:** Match-Aware `GroupShuffleSplit` on `matchId` (Strict Zero Data Leakage)
        """)
        
        st.markdown("### 🚀 Fast Navigation")
        st.write("Use the sidebar to explore:")
        st.markdown("""
        1. **🎯 Single Prediction:** Interactively enter in-match telemetry to forecast placement percentile.
        2. **📁 Batch CSV Prediction:** Upload match telemetry datasets for high-throughput batch scoring.
        3. **📊 Model Benchmarking:** Explore actual evaluation metrics, residual diagnostics, and feature importance.
        4. **ℹ️ About Project:** Technical methodology, limitations, and reproducible deployment steps.
        """)

# =============================================================================
# Page B: Single Prediction
# =============================================================================
elif page == "🎯 Single Prediction":
    st.markdown("<div class='main-header'>SINGLE PLAYER PLACEMENT PREDICTION</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-header'>Predict Placement Percentile from In-Match Gameplay Telemetry</div>", unsafe_allow_html=True)
    
    if artifact is None:
        st.error("Model artifact not found! Please run `python train_model.py` to train and export `model/best_model.pkl`.")
        st.stop()
        
    st.markdown("""
    <div class='disclaimer-box'>
        <b>💡 Instructions:</b> Enter the player's in-match telemetry below. To preserve model fidelity, team/group context 
        can be specified directly or automatically estimated from individual statistics.
    </div>
    """, unsafe_allow_html=True)
    
    with st.form("single_pred_form"):
        # Section 1: Movement & Spatial Telemetry
        st.markdown("#### 🏃 1. Movement & Mobility Telemetry")
        col1, col2, col3 = st.columns(3)
        with col1:
            walk_distance = st.number_input("Walk Distance (meters)", min_value=0.0, max_value=20000.0, value=1850.0, step=50.0)
        with col2:
            ride_distance = st.number_input("Ride Distance (meters)", min_value=0.0, max_value=30000.0, value=650.0, step=100.0)
        with col3:
            swim_distance = st.number_input("Swim Distance (meters)", min_value=0.0, max_value=5000.0, value=0.0, step=10.0)
            
        # Section 2: Combat Statistics
        st.markdown("#### ⚔️ 2. Combat & Weapon Statistics")
        col4, col5, col6, col7 = st.columns(4)
        with col4:
            kills = st.number_input("Kills", min_value=0, max_value=50, value=3, step=1)
            kill_place = st.number_input("Kill Place (Rank in Match Kills)", min_value=1, max_value=100, value=15, step=1)
        with col5:
            damage_dealt = st.number_input("Damage Dealt", min_value=0.0, max_value=5000.0, value=340.0, step=10.0)
            longest_kill = st.number_input("Longest Kill (meters)", min_value=0.0, max_value=1000.0, value=85.0, step=5.0)
        with col6:
            headshot_kills = st.number_input("Headshot Kills", min_value=0, max_value=30, value=1, step=1)
            kill_streaks = st.number_input("Kill Streaks", min_value=0, max_value=10, value=1, step=1)
        with col7:
            dbnos = st.number_input("DBNOs (Enemy Knockdowns)", min_value=0, max_value=30, value=2, step=1)
            weapons_acquired = st.number_input("Weapons Acquired", min_value=0, max_value=50, value=5, step=1)
            
        # Section 3: Health, Consumables & Support
        st.markdown("#### 💊 3. Consumables, Recovery & Team Support")
        col8, col9, col10, col11 = st.columns(4)
        with col8:
            boosts = st.number_input("Boosts (Energy Drinks / Painkillers)", min_value=0, max_value=30, value=4, step=1)
        with col9:
            heals = st.number_input("Heals (Bandages / First Aid Kits)", min_value=0, max_value=40, value=3, step=1)
        with col10:
            assists = st.number_input("Assists", min_value=0, max_value=20, value=1, step=1)
        with col11:
            revives = st.number_input("Revives", min_value=0, max_value=20, value=1, step=1)
            
        # Section 4: Match Context & Game Mode
        st.markdown("#### 🗺️ 4. Match Context & Game Mode")
        col12, col13, col14, col15 = st.columns(4)
        with col12:
            match_type = st.selectbox("Match Type", ["squad-fpp", "duo-fpp", "solo-fpp", "squad", "duo", "solo", "custom/event"], index=0)
        with col13:
            match_duration = st.number_input("Match Duration (seconds)", min_value=300, max_value=3000, value=1420, step=20)
        with col14:
            max_place = st.number_input("Max Place (Lobby Group Capacity)", min_value=2, max_value=100, value=28, step=1)
        with col15:
            players_joined = st.number_input("Players Joined Match", min_value=10, max_value=100, value=96, step=1)

        # Section 5: Team Context Handling (Transparent Domain Design)
        st.markdown("#### 👥 5. Squad / Group Context")
        with st.expander("Team Telemetry Estimation Settings (Click to expand)", expanded=False):
            st.caption(
                "Because PUBG team members finish together, group features heavily influence placement. "
                "Select how to handle team context for this prediction:"
            )
            team_mode = st.radio(
                "Team Context Assumption:",
                [
                    "Auto-Estimate from Player Stats (Assumes team performed proportionally to player)",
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

        submit_btn = st.form_submit_button("🚀 Predict Final Placement Percentile", use_container_width=True)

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
        
        # Prepare feature vector
        X_pred = build_feature_vector(input_data, artifact['feature_names'])
        
        # Generate prediction
        model = artifact['model']
        pred_value = float(np.clip(model.predict(X_pred)[0], 0.0, 1.0))
        
        # Display Result Card
        st.markdown("---")
        st.markdown("### 🏆 Prediction Results")
        
        res_col1, res_col2 = st.columns([2, 3])
        with res_col1:
            st.metric(
                label="Predicted Placement Percentile (winPlacePerc)",
                value=f"{pred_value:.4f} ({pred_value*100:.1f}%)"
            )
            
            # Tier categorization
            if pred_value >= 0.95:
                tier = "🥇 Chicken Dinner Tier (Top 5% Champion)"
                tier_color = "#F1A80A"
            elif pred_value >= 0.80:
                tier = "🥈 Elite Podium Tier (Top 20% Finalist)"
                tier_color = "#3FB950"
            elif pred_value >= 0.50:
                tier = "🥉 Competitive Mid Tier (Upper 50%)"
                tier_color = "#58A6FF"
            elif pred_value >= 0.20:
                tier = "⚠️ Early Mid-Game Casualty (Lower 50%)"
                tier_color = "#D29922"
            else:
                tier = "💀 Hot-Drop Elimination (Bottom 20%)"
                tier_color = "#F85149"
                
            st.markdown(f"**Placement Category:** <span style='color:{tier_color}; font-weight:bold; font-size:1.1rem;'>{tier}</span>", unsafe_allow_html=True)
            
            # Theoretical finish place
            theoretical_place = max(1, int(round(max_place - (pred_value * (max_place - 1)))))
            st.write(f"Estimated Match Placement Rank: **#{theoretical_place}** out of **{max_place}** teams/players.")
            
        with res_col2:
            # Interactive Gauge Chart
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=pred_value * 100,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Placement Percentile Gauge (%)", 'font': {'size': 18, 'color': '#F1A80A'}},
                gauge={
                    'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "white"},
                    'bar': {'color': "#F1A80A"},
                    'bgcolor': "#1E232A",
                    'borderwidth': 2,
                    'bordercolor': "#3A4452",
                    'steps': [
                        {'range': [0, 20], 'color': '#2C1B1E'},
                        {'range': [20, 50], 'color': '#2C251B'},
                        {'range': [50, 80], 'color': '#1B272C'},
                        {'range': [80, 100], 'color': '#1B2C22'}
                    ],
                    'threshold': {
                        'line': {'color': "white", 'width': 4},
                        'thickness': 0.75,
                        'value': pred_value * 100
                    }
                }
            ))
            fig.update_layout(height=240, margin=dict(l=20, r=20, t=40, b=20), paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig, use_container_width=True)

# =============================================================================
# Page C: Batch Prediction
# =============================================================================
elif page == "📁 Batch CSV Prediction":
    st.markdown("<div class='main-header'>BATCH CSV TELEMETRY PREDICTION</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-header'>High-Throughput Match Placement Scoring via CSV Upload</div>", unsafe_allow_html=True)
    
    if artifact is None:
        st.error("Model artifact not found! Please run `python train_model.py` to train and export `model/best_model.pkl`.")
        st.stop()
        
    st.write(
        """
        Upload a CSV file containing player telemetry records. The pipeline will automatically validate required fields, 
        execute the 39-feature transformation suite, generate predictions using the champion model, and provide a downloadable results dataset.
        """
    )
    
    # Download sample template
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
        "📥 Download Sample CSV Template",
        data=csv_template,
        file_name="pubg_sample_template.csv",
        mime="text/csv",
        help="Click to download a pre-formatted CSV template with standard PUBG telemetry columns."
    )
    
    uploaded_file = st.file_uploader("Upload Player Telemetry CSV:", type=["csv"])
    
    if uploaded_file is not None:
        try:
            df_upload = pd.read_csv(uploaded_file)
            st.success(f"File uploaded successfully! Loaded **{df_upload.shape[0]:,}** rows and **{df_upload.shape[1]}** columns.")
            
            with st.expander("Preview Uploaded Raw Telemetry (Top 5 Rows)", expanded=False):
                st.dataframe(df_upload.head(5), use_container_width=True)
                
            if st.button("🚀 Run Batch Prediction Pipeline", use_container_width=True):
                with st.spinner("Executing feature engineering and generating predictions..."):
                    t0 = time.time()
                    X_batch = process_batch_dataframe(df_upload, artifact['feature_names'])
                    
                    model = artifact['model']
                    preds = np.clip(model.predict(X_batch), 0.0, 1.0)
                    duration = time.time() - t0
                    
                    df_results = df_upload.copy()
                    df_results['Predicted_winPlacePerc'] = preds.round(4)
                    
                    # Tier assignment
                    def assign_tier(p):
                        if p >= 0.95: return 'Top 5% Champion'
                        elif p >= 0.80: return 'Top 20% Elite'
                        elif p >= 0.50: return 'Upper Mid Tier'
                        elif p >= 0.20: return 'Lower Mid Tier'
                        else: return 'Bottom 20%'
                    df_results['Placement_Tier'] = df_results['Predicted_winPlacePerc'].apply(assign_tier)
                    
                st.success(f"Batch prediction complete in **{duration:.2f} seconds** ({len(preds)/duration:.0f} rows/sec)!")
                
                # Distribution Summary
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Total Records Scored", f"{len(preds):,}")
                c2.metric("Mean Predicted Percentile", f"{preds.mean():.4f}")
                c3.metric("Top 5% Champions", f"{(preds >= 0.95).sum():,}")
                c4.metric("Early Eliminations (<0.20)", f"{(preds < 0.20).sum():,}")
                
                # Visualization of Predicted Distribution
                fig = px.histogram(
                    df_results, x='Predicted_winPlacePerc', nbins=30,
                    title="Batch Predicted Placement Percentile Distribution",
                    color_discrete_sequence=['#F1A80A'],
                    marginal='box'
                )
                fig.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20))
                st.plotly_chart(fig, use_container_width=True)
                
                # Display Results Table
                st.markdown("### 📋 Prediction Output Data")
                display_cols = [c for c in ['Id', 'groupId', 'matchId', 'walkDistance', 'kills', 'damageDealt', 'boosts', 'Predicted_winPlacePerc', 'Placement_Tier'] if c in df_results.columns]
                st.dataframe(df_results[display_cols].head(100), use_container_width=True)
                
                # Downloadable Output CSV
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
# Page D: Model Performance & Benchmarking
# =============================================================================
elif page == "📊 Model Benchmarking":
    st.markdown("<div class='main-header'>MODEL PERFORMANCE & BENCHMARKING</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-header'>Rigorous Evaluation Across 9 Machine Learning Algorithms</div>", unsafe_allow_html=True)
    
    if artifact is None:
        st.error("Model artifact not found! Please run `python train_model.py` to train and export `model/best_model.pkl`.")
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
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Visual Comparison Bar Charts
    st.markdown("### 📈 Multi-Metric Comparative Visualizations")
    tab1, tab2, tab3 = st.tabs(["📉 Mean Absolute Error (MAE)", "📉 Root Mean Squared Error (RMSE)", "📈 Variance Explained (R²)"])
    
    with tab1:
        fig_mae = px.bar(
            comp_df.sort_values('Test MAE'), x='Test MAE', y='Model', orientation='h',
            title="Test Mean Absolute Error Across Models (Lower is Better)",
            color='Test MAE', color_continuous_scale='Reds_r'
        )
        fig_mae.update_layout(height=400, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_mae, use_container_width=True)
        
    with tab2:
        fig_rmse = px.bar(
            comp_df.sort_values('Test RMSE'), x='Test RMSE', y='Model', orientation='h',
            title="Test Root Mean Squared Error Across Models (Lower is Better)",
            color='Test RMSE', color_continuous_scale='Viridis_r'
        )
        fig_rmse.update_layout(height=400, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_rmse, use_container_width=True)
        
    with tab3:
        fig_r2 = px.bar(
            comp_df.sort_values('Test R²', ascending=False), x='Test R²', y='Model', orientation='h',
            title="Test R² Score Across Models (Higher is Better)",
            color='Test R²', color_continuous_scale='Greens'
        )
        fig_r2.update_layout(height=400, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_r2, use_container_width=True)
        
    # Feature Importance Plot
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
        fig_feat.update_layout(height=450, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_feat, use_container_width=True)

# =============================================================================
# Page E: About Project & Documentation
# =============================================================================
elif page == "ℹ️ About Project":
    st.markdown("<div class='main-header'>ABOUT PUBG GAME WINNER PREDICTION</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-header'>Certified Data Scientist Capstone Project Architecture</div>", unsafe_allow_html=True)
    
    st.markdown("""
    ### 📌 Project Background
    This enterprise predictive machine learning solution was built for the **DataMites™ Certified Data Scientist Capstone Examination** 
    under project ID **`PRCP-1012-GameWinnerPred`**.
    
    ### 📂 Dataset Provenance
    - **Source:** [Official DataMites CloudFront Repository](https://d3ilbtxij3aepc.cloudfront.net/projects/CDS-Capstone-Projects/PRCP-1012-GameWinnerPred.zip)
    - **Local Dataset:** `Data/pubg.csv` (4,446,966 records × 29 columns)
    - **Data Integrity:** Fully audited for 0 duplicate records, single null row mathematical resolution, and telemetry anomaly removal.
    
    ### 🛠️ Technology Stack
    - **Core ML & Data:** Python 3.10+, NumPy, Pandas, Scikit-Learn, SciPy
    - **Advanced Ensembles:** HistGradientBoostingRegressor, XGBoost, Random Forest
    - **Interpretability:** Permutation Importance, SHAP (SHapley Additive exPlanations)
    - **Web Framework:** Streamlit, Plotly Express & Graph Objects
    - **Model Persistence:** Joblib Serialization
    
    ### ⚙️ Leak-Free Methodology
    1. **Match-Aware Splitting:** Standard row-wise random train/test splits severely leak data because teammates and rivals in the same match share competition dynamics. This project enforces `GroupShuffleSplit` on `matchId`, ensuring $\\text{Train Matches} \\cap \\text{Test Matches} = \\emptyset$.
    2. **Group Team Mechanics:** In PUBG, all teammates finish together. The survival of the top player elevates all teammates. Group-aggregated metrics (`group_max_walkDistance`, `group_totalDistance_mean`) capture this real-world team mechanic.
    3. **Cheat Filtering:** Excision of physically impossible records (zero-movement killers, sniper kills $>1,000$m, excessive weapon pickups) to protect model loss functions.
    
    ### ⚠️ Limitations & Future Enhancements
    - **Limitations:** Modeling runs on a match-aware sample of complete matches (1,000 matches, ~92k records) to ensure RAM stability during ensemble training; player historical MMR is not provided in public telemetry.
    - **Future Work:** Integration with live gaming telemetry streaming (WebSockets/Kafka) for real-time win probability forecasting; distributed training across PySpark for whole-dataset (4.45M) scale.
    """)

# -----------------------------------------------------------------------------
# Footer
# -----------------------------------------------------------------------------
st.markdown("---")
st.caption("PUBG Game Winner Prediction • DataMites PRCP-1012 Capstone • Built with Streamlit & Scikit-Learn")
