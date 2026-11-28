# PUBG-InsightX: PUBG Game Winner Prediction (PRCP-1012)
### Machine Learning-Powered PUBG Gameplay Analysis & Player Placement Prediction
#### Certified Data Scientist Capstone Project – DataMites™

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://pubg-insightx.streamlit.app/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange.svg)](https://scikit-learn.org/)
[![Plotly](https://img.shields.io/badge/Plotly-5.15%2B-3F4F75.svg)](https://plotly.com/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-red.svg)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/SHAP-0.42%2B-brightgreen.svg)](https://shap.readthedocs.io/)

> 🌐 **Live Cloud Application:** [https://pubg-insightx.streamlit.app/](https://pubg-insightx.streamlit.app/)  
> 💻 **GitHub Repository:** [https://github.com/abhayraj04/PUBG-InsightX](https://github.com/abhayraj04/PUBG-InsightX)

---

## 1. Project Overview & Problem Definition

PlayerUnknown's Battlegrounds (PUBG) is a landmark battle royale multiplayer game where up to 100 players parachute onto a remote island, scavenge for weapons, armor, and supplies, and eliminate opponents while evading an ever-shrinking playzone. The ultimate objective is to be the last surviving player or team alive ("Winner Winner Chicken Dinner").

### Project Objectives
The primary objective of this DataMites Capstone Project (**PRCP-1012-GameWinnerPred**) is to build a scientifically rigorous, fully reproducible, and leak-free machine learning regression framework to predict a player's final placement percentile (`winPlacePerc`) based on in-match telemetry statistics, integrated with an interactive **Streamlit Web Application** (`app.py`).

### Critical Domain & Methodological Principles
1. **Placement Percentile Regression vs. Pre-Match Win Probability:**
   - The target variable `winPlacePerc` represents the final placement percentile achieved at the conclusion of a match, normalized between $0.0$ (last place) and $1.0$ (first place).
   - Predicting `winPlacePerc` using end-of-match statistics (e.g., total distance traveled, damage dealt, weapons acquired, and `killPlace`) is an **ex-post placement evaluation problem**, not a pre-match winning probability forecast.
   - Crucially, features such as `killPlace` (which represents the player's final rank in kills across all match participants) and group-level aggregations (`group_max_walkDistance`, `group_totalDistance_mean`) are accumulated throughout the entire match and finalized after combat ends. These metrics cannot be known prior to or early during match execution. Therefore, this model functions as an objective retroactive placement scoring system rather than a pre-game betting or forecasting oracle.
2. **Match-Aware Leakage Prevention:**
   - In PUBG, all members of a squad or duo receive the exact same placement percentile. Standard random row splitting causes severe data leakage because teammates and match rivals appear in both training and test sets.
   - To eliminate this risk, this project implements strict **Match-Aware Group Splitting** (`GroupShuffleSplit` on `matchId`), guaranteeing zero overlap between training and testing matches.
3. **Anomalous Gameplay Records & Telemetry Filtering:**
   - Competitive telemetry data contains anomalous records caused by network disconnects, server coordinate desynchronization, inventory glitches, and suspicious gameplay patterns (e.g. 0 meters traveled with $\ge 5$ kills, or sniper kills $>1,000$ meters exceeding engine rendering bounds).
   - Threshold-based heuristic filtering is applied to remove these non-physical records and prevent distortion of regression loss functions.
   - **Important Clarification:** Threshold-based filtering identifies suspicious gameplay telemetry and non-physical outliers, but does not constitute forensic anti-cheat verification or establish malicious intent.
4. **Unified Jupyter + Streamlit Workflow:**
   - The project is designed for end-to-end execution directly from Jupyter Notebook. Users can train the model, verify evaluation metrics, export the serialized artifact (`model/best_model.pkl`), and launch the Streamlit web dashboard without switching development environments.

---

## 2. Dataset Architecture & Source

- **Official Dataset Source:** [DataMites CDS Capstone Repository](https://d3ilbtxij3aepc.cloudfront.net/projects/CDS-Capstone-Projects/PRCP-1012-GameWinnerPred.zip)
- **Extracted File:** `Data/pubg.csv`
- **Dimensions:** 4,446,966 rows × 29 columns (~659.5 MB)
- **Unique Matches:** 47,965 matches across 16 game modes
- **Unique Groups:** 2,026,745 teams/squads

### Schema Summary & Feature Categorization
| Feature Category | Features | Description |
| :--- | :--- | :--- |
| **Identifiers** | `Id`, `groupId`, `matchId` | Anonymized tracking hashes (strictly excluded from model features) |
| **Movement Telemetry** | `walkDistance`, `rideDistance`, `swimDistance` | Total distance traveled in meters across movement modes |
| **Combat Metrics** | `kills`, `damageDealt`, `headshotKills`, `killStreaks`, `longestKill`, `roadKills`, `teamKills` | Player elimination, damage, and weapon combat statistics |
| **Support & Consumables** | `assists`, `revives`, `heals`, `boosts` | Teammate support and health/stimulant item consumption |
| **Match Context** | `matchDuration`, `matchType`, `maxPlace`, `numGroups` | Game mode type, lobby capacity, and duration in seconds |
| **Ranking Features** | `killPlace`, `rankPoints`, `killPoints`, `winPoints` | Kill rank in match and legacy/deprecated Elo ratings |
| **Target Variable** | `winPlacePerc` | Continuous placement percentile ($[0.0, 1.0]$) |

---

## 3. Exploratory Data Analysis (EDA) Highlights

### 1. Target Variable (`winPlacePerc`) Distribution
- **Range & Mean:** Spans $[0.0, 1.0]$ with a mean of **0.4728** and median of **0.4583**.
- **Bimodal Extreme Peaks:** Clear spike at $0.0$ (~5% of players who die immediately upon landing) and at $1.0$ (winning squads/champions).
- **Intermediate Uniformity:** Between $0.10$ and $0.90$, cumulative eliminations proceed at a steady sequential rate.

### 2. Match Type Dynamics
- **Squad Domination:** Squad modes account for **54.0%** of gameplay, Duo modes represent **29.6%**, and Solo modes represent **16.2%**.
- **Perspective:** First-Person Perspective (FPP) modes outnumber Third-Person Perspective (TPP) by nearly 3 to 1.
- **Team-Finish Mechanics:** All players in a group share identical `winPlacePerc`, demonstrating the necessity of group-aggregated features.

### 3. Gameplay Telemetry Anomalies (Suspicious Records)
- **Zero Movement with Kills:** 639 players registered $\ge 5$ kills while moving exactly 0 meters.
- **Impossible Long Snipes:** 21 players logged kills $>1,000$ meters (exceeding terrain render distance limits).
- **Inventory Glitches:** 165 players acquired $>50$ weapons in a single match (up to 236 weapons).
- **Treatment:** All non-physical records were filtered out during preprocessing to protect gradient optimization. Threshold filtering removes data artifacts but does not prove cheating.

### 4. Correlation Analysis & Post-Match Nuance
- **Top Positive Correlates:** `walkDistance` ($r = +0.811$), `boosts` ($r = +0.634$), `weaponsAcquired` ($r = +0.584$), `damageDealt` ($r = +0.441$), `kills` ($r = +0.420$).
- **Top Negative Correlate:** `killPlace` ($r = -0.719$), representing inverse kill rank.
- **Post-Match Feature Limitation:** `killPlace`, `damageDealt`, and `walkDistance` are post-match accumulated metrics. In particular, `killPlace` is a relative ranking calculated across all players after the match concludes; it cannot be known prior to or during early gameplay.
- **Inactive Ranking Columns:** `rankPoints` ($r = 0.013$), `killPoints` ($r = 0.013$), `winPoints` ($r = 0.007$) exhibit zero correlation and were pruned.

---

## 4. Preprocessing & Feature Engineering Pipeline

### Preprocessing Architecture
1. **Missing Value Treatment:** Removed the single record with `winPlacePerc = NaN` at index 2744604. This was mathematically caused by a solo match with $\text{maxPlace}=1$, producing an impossible $0/0$ division in the PUBG placement formula.
2. **Anomalous Record Filtering:** Filtered 921 non-physical records violating gameplay constraints.
3. **Match-Aware Representative Sampling:** Extracted 1,000 complete matches (~93,000 records) to preserve memory stability while maintaining 100% intra-match distribution fidelity.
4. **Categorical Encoding:** One-hot encoded macro game modes (`Solo`, `Duo`, `Squad`, `Custom`).
5. **Feature Pruning:** Dropped non-predictive identifiers (`Id`, `groupId`, `matchId`) and inactive ranking columns (`rankPoints`, `killPoints`, `winPoints`).
6. **Feature Scaling:** Applied `StandardScaler` inside Scikit-Learn pipelines for linear models.

### Engineered Features (12+ Features, 39 Total Dimensionality)
- `totalDistance = walkDistance + rideDistance + swimDistance`
- `heals_and_boosts = heals + boosts`
- `assists_and_revives = assists + revives`
- `headshot_rate = headshotKills / kills` (zero-safe)
- `damage_per_kill = damageDealt / kills` (zero-safe)
- `kills_per_distance = kills / totalDistance` (zero-safe)
- `weapons_per_distance = weaponsAcquired / totalDistance` (zero-safe)
- `playersJoined` = player count in match
- `kills_norm = kills * (100 / playersJoined)`
- `damageDealt_norm = damageDealt * (100 / playersJoined)`
- **Group Aggregations:** `group_totalDistance_mean`, `group_max_walkDistance`, `group_kills_mean`, `group_damageDealt_mean`, `group_heals_boosts_mean`.

### Match-Aware Train/Test Split
- Applied `GroupShuffleSplit` on `matchId` (80% train matches, 20% test matches).
- **Confirmed Result:** $\text{Train Matches} \cap \text{Test Matches} = \emptyset$ (Strict Zero Leakage).

---

## 5. Model Evaluation & Benchmark Results

All models were evaluated on out-of-sample test matches across four standard metrics: **MAE**, **MSE**, **RMSE**, and **$R^2$ Score**.

| Model | Test MAE | Test RMSE | Test MSE | Test R² | Train MAE | Train R² | Fit Time (s) | Overfitting Check ($\Delta$ MAE) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost Regressor** | **0.0546** | 0.0765 | 0.0059 | 0.9383 | 0.0471 | 0.9568 | 1.75s | Lowest Test MAE ($\Delta=0.0075$) |
| **Tuned HistGradientBoosting** *(Champion)* | **0.0547** | **0.0763** | **0.0058** | **0.9386** | 0.0411 | 0.9675 | 56.84s | Lowest Test RMSE & Highest R² ($\Delta=0.0136$) |
| **HistGradientBoosting (Default)** | 0.0554 | 0.0766 | 0.0059 | 0.9381 | 0.0490 | 0.9535 | 1.59s | High Scalability ($\Delta=0.0064$) |
| **Gradient Boosting Regressor** | 0.0556 | 0.0774 | 0.0060 | 0.9369 | 0.0502 | 0.9511 | 63.12s | High Accuracy ($\Delta=0.0054$) |
| **Random Forest Regressor** | 0.0587 | 0.0829 | 0.0069 | 0.9275 | 0.0308 | 0.9804 | 12.36s | Slight Variance ($\Delta=0.0279$) |
| **Decision Tree Regressor** | 0.0678 | 0.0967 | 0.0093 | 0.9015 | 0.0482 | 0.9495 | 1.13s | Non-linear Thresholds ($\Delta=0.0196$) |
| **Linear Regression (OLS)** | 0.0796 | 0.1068 | 0.0114 | 0.8799 | 0.0798 | 0.8788 | 0.14s | Zero Overfitting ($\Delta=-0.0002$) |
| **Ridge Regression (L2)** | 0.0796 | 0.1068 | 0.0114 | 0.8799 | 0.0798 | 0.8788 | 0.09s | Zero Overfitting ($\Delta=-0.0002$) |
| **Dummy Regressor (Baseline)** | 0.2688 | 0.3081 | 0.0949 | -0.0001 | 0.2671 | 0.0000 | 0.00s | Baseline Error Floor |

### Model Selection Nuance & Champion Justification
The empirical results reveal a clear statistical trade-off between the two top-performing gradient boosting models:
- **XGBoost Regressor** achieved the **lowest Test MAE across all models (0.0546)**, optimizing for absolute linear deviation.
- **Tuned HistGradientBoosting Regressor** achieved the **lowest Test RMSE (0.0763)**, the lowest Test MSE (0.0058), and the **highest explained variance ($R^2 = 0.9386$)**, with a virtually identical Test MAE of 0.0547 (differing by only ~0.0001).

**Tuned HistGradientBoosting Regressor** is selected as the deployable champion model for three technical reasons:
1. **Suppression of Extreme Outlier Errors (Lowest RMSE):** In battle royale ranking, large prediction errors are significantly more damaging than minor deviations. By minimizing squared loss (RMSE: 0.0763, MSE: 0.0058), Tuned HistGradientBoosting penalizes and suppresses extreme mispredictions more effectively than any other model.
2. **Maximum Explained Variance (Highest $R^2$):** At $R^2 = 0.9386$, it explains 93.86% of the variance in placement percentiles across out-of-sample matches.
3. **Pure Scikit-Learn Native Deployment:** HistGradientBoosting requires zero external C++ runtime or OpenMP shared library dependencies, produces a compact serialized artifact (~1.1 MB), and delivers sub-millisecond inference latency in pure Python environments.

---

## 6. Streamlit Web Application (`app.py`)

An interactive **Streamlit Web Application** (`app.py`) is provided, directly powered by the exported champion model artifact (`model/best_model.pkl`).

### Application Features & Navigation
- **🏠 Home Dashboard:** Executive overview, key performance indicators (MAE: 0.0547, RMSE: 0.0763, R²: 93.86%), dataset architecture, and primary data science findings.
- **🎯 Single Prediction:** Interactive parameter inputs for movement, combat, items, match context, and transparent squad context handling (auto-estimated from player performance or custom squad telemetry). Displays predicted `winPlacePerc`, finish tier classification, match placement rank estimate, and Plotly gauge visualization.
- **📁 Batch CSV Prediction:** High-throughput batch scoring with downloadable CSV template, automated 39-feature engineering, results table, interactive histogram, and one-click predictions download.
- **📊 Model Benchmarking:** Full 9-model comparison table with interactive Plotly bar charts for MAE, RMSE, and R², plus permutation feature importance visualization.
- **ℹ️ About Project:** CRISP-DM methodology, dataset provenance, leakage prevention protocols, limitations, and future enhancements.

---

## 7. Installation & Step-by-Step Execution Guide

### Prerequisites
- Python 3.10, 3.11, 3.12, 3.13, or 3.14
- Virtual environment tool (`venv`)

### Step 1: Clone Repository & Create Virtual Environment
```bash
git clone https://github.com/abhayraj04/PUBG-InsightX.git
cd PUBG-InsightX

# Windows PowerShell
python -m venv venv
.\venv\Scripts\Activate.ps1

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 2: Install Package Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Dataset Setup
Ensure the official `pubg.csv` dataset is placed inside the `Data/` folder:
```
PRCP-1012-GameWinnerPred/
└── Data/
    └── pubg.csv
```

### Step 4: Launch via Jupyter Notebook (Recommended)
1. Launch Jupyter Notebook from the project root:
   ```bash
   jupyter notebook PRCP-1012-GameWinnerPred.ipynb
   ```
2. Navigate to **Section 12: Streamlit Application Integration and Launch**.
3. Run the model verification cell to confirm `model/best_model.pkl` is loaded.
4. Execute the launch cell:
   ```python
   !streamlit run app.py
   ```
5. Open your web browser at `http://localhost:8501`.
6. To return control to the Jupyter notebook, click the **Stop / Interrupt Kernel** button.

### Step 5: Standalone Execution (Alternative)
- **Train/Export Model Separately:**
  ```bash
  python train_model.py
  ```
- **Launch Streamlit from Terminal:**
  ```bash
  streamlit run app.py
  ```
- **Port Conflict Resolution:** If port 8501 is occupied:
  ```bash
  streamlit run app.py --server.port 8502
  ```

---

## 8. Project Structure & Deliverables

```
PRCP-1012-GameWinnerPred/
│
├── PRCP-1012-GameWinnerPred.ipynb   # Executed Jupyter Notebook (nbformat valid, all outputs present)
├── app.py                           # Interactive Streamlit web application
├── train_model.py                   # Standalone model training & export script
├── model/
│   └── best_model.pkl               # Serialized champion model artifact & metadata (~1.1 MB)
├── Data/
│   └── pubg.csv                     # Official dataset (~659.5 MB)
├── requirements.txt                 # Complete environment dependencies
├── README.md                        # Comprehensive project report & documentation
└── .gitignore                       # Git ignore rules for cache and large CSVs
```

---

## 9. GitHub & Streamlit Community Cloud Deployment

### GitHub Repository Setup
```bash
git init
git add PRCP-1012-GameWinnerPred.ipynb app.py train_model.py model/best_model.pkl requirements.txt README.md .gitignore
git commit -m "Audit and finalize PUBG Game Winner Prediction capstone project"
git remote add origin https://github.com/abhayraj04/PUBG-InsightX.git
git branch -M main
git push -u origin main
```
*(Note: `.gitignore` automatically prevents pushing `Data/*.csv`, ensuring clean commits under GitHub's 100 MB file limit).*

### Streamlit Community Cloud Deployment
1. Log in to [share.streamlit.io](https://share.streamlit.io/) with your GitHub account.
2. Select your repository: `abhayraj04/PUBG-InsightX`.
3. Set the Main file path to `app.py`.
4. Click **Deploy**. The application installs dependencies from `requirements.txt` and loads `model/best_model.pkl` automatically.

---

## 10. Verified Limitations & Methodological Constraints

1. **Ex-Post Telemetry vs Pre-Match Probability:** The model predicts finalized placement percentile (`winPlacePerc`) based on full-match gameplay statistics. It does not provide real-time or pre-match outcome predictions because features like `killPlace`, `totalDistance`, and group aggregations are accumulated over the entire match.
2. **Computational Sampling:** Model training and SHAP analysis were executed on a match-aware stratified sample of 1,000 complete matches (~93,000 records) to maintain memory stability on standard workstations. While intra-match distributions are 100% preserved, full-dataset fitting (4.45M rows) would require distributed frameworks such as PySpark.
3. **Threshold Heuristics vs Anti-Cheat:** Filtering based on non-physical metrics (e.g. 0m movement with $\ge 5$ kills, $>1,000$m kill distance) successfully protects regression loss functions from distortion, but does not constitute forensic anti-cheat detection.

---

## 11. Project Information & Author

- **Author:** Abhay Raj
- **Project ID:** `PRCP-1012-GameWinnerPred`
- **Academic Body:** DataMites™ Institute of Data Science
- **Certification Track:** Certified Data Scientist (CDS) Capstone Project
