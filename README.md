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

## 1. Project Overview & Business Problem

PlayerUnknown's Battlegrounds (PUBG) is a landmark battle royale multiplayer game where up to 100 players parachute onto a remote island, scavenge for weapons, armor, and supplies, and eliminate opponents while evading an ever-shrinking playzone. The ultimate objective is to be the last surviving player or team alive ("Winner Winner Chicken Dinner").

### Project Objectives
The primary objective of this DataMites Capstone Project (**PRCP-1012-GameWinnerPred**) is to build a scientifically rigorous, fully reproducible, and leak-free machine learning regression framework to predict a player's final placement percentile (`winPlacePerc`) based on in-match telemetry statistics, integrated seamlessly with a production-grade **Streamlit Web Application** (`app.py`).

### Critical Domain & Methodological Principles
1. **Placement Regression vs. Pre-Match Outcome:** `winPlacePerc` is an end-of-match placement percentile ($[0.0, 1.0]$). Predicting this target using end-of-match statistics (e.g., total distance traveled, damage dealt, weapons acquired) is a post-match placement regression problem rather than a pre-match forecasting system. Claiming that post-match statistics predict future match outcomes before a match begins is a common methodological error that this project explicitly identifies and avoids.
2. **Match-Aware Leakage Prevention:** In PUBG, all members of a squad or duo receive the exact same placement percentile. Standard random row splitting causes severe data leakage because teammates and match rivals appear in both training and test sets. To eliminate this risk, this project implements strict **Match-Aware Group Splitting** (`GroupShuffleSplit` on `matchId`), guaranteeing zero overlap between training and testing matches.
3. **Cheater & Telemetry Anomaly Filtering:** Competitive telemetry data contains anomalous records caused by third-party exploits (aimbots, speed hacks, teleportation) and server disconnects. These records are rigorously audited and filtered out to prevent distortion of regression weights.
4. **Unified Jupyter + Streamlit Workflow:** The solution is designed for end-to-end execution directly from Jupyter Notebook. Users can train the model, verify evaluation metrics, export the serialized artifact (`model/best_model.pkl`), and launch the Streamlit web dashboard without switching development environments.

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

### 3. Gameplay Telemetry Anomalies (Cheater Detection)
- **Aimbot / Teleportation:** 639 players secured $\ge 5$ kills while moving exactly 0 meters.
- **Impossible Long Snipes:** 21 players logged kills $>1,000$ meters (exceeding terrain render distance).
- **Inventory Glitches:** 165 players acquired $>50$ weapons in a single match (up to 236 weapons).
- **Treatment:** All verified non-physical records were filtered out during preprocessing.

### 4. Correlation Analysis
- **Top Positive Correlates:** `walkDistance` ($r = +0.811$), `boosts` ($r = +0.634$), `weaponsAcquired` ($r = +0.584$), `damageDealt` ($r = +0.441$), `kills` ($r = +0.420$).
- **Top Negative Correlate:** `killPlace` ($r = -0.719$), representing inverse kill rank.
- **Inactive Ranking Columns:** `rankPoints` ($r = 0.013$), `killPoints` ($r = 0.013$), `winPoints` ($r = 0.007$) exhibit zero correlation and were pruned.

---

## 4. Preprocessing & Feature Engineering Pipeline

### Preprocessing Architecture
1. **Missing Value Treatment:** Removed the single record with `winPlacePerc = NaN` at index 2744604. This was mathematically caused by a solo match with $\text{maxPlace}=1$, producing an impossible $0/0$ division in the PUBG placement formula.
2. **Cheat Excision:** Filtered 921 confirmed invalid records violating game physics.
3. **Match-Aware Representative Sampling:** Extracted 1,000 complete matches (~92,000 records) to preserve memory stability while maintaining 100% intra-match distribution fidelity.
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
| **XGBoost Regressor** | **0.0546** | 0.0765 | 0.0059 | 0.9383 | 0.0471 | 0.9568 | 1.75s | Good Generalization ($\Delta=0.0075$) |
| **Tuned HistGradientBoosting** *(Champion)* | **0.0547** | **0.0763** | **0.0058** | **0.9386** | 0.0411 | 0.9675 | 56.84s | Optimal Accuracy & Balance ($\Delta=0.0136$) |
| **HistGradientBoosting (Default)** | 0.0554 | 0.0766 | 0.0059 | 0.9381 | 0.0490 | 0.9535 | 1.59s | High Scalability ($\Delta=0.0064$) |
| **Gradient Boosting Regressor** | 0.0556 | 0.0774 | 0.0060 | 0.9369 | 0.0502 | 0.9511 | 63.12s | High Accuracy ($\Delta=0.0054$) |
| **Random Forest Regressor** | 0.0587 | 0.0829 | 0.0069 | 0.9275 | 0.0308 | 0.9804 | 12.36s | Slight Variance ($\Delta=0.0279$) |
| **Decision Tree Regressor** | 0.0678 | 0.0967 | 0.0093 | 0.9015 | 0.0482 | 0.9495 | 1.13s | Non-linear Thresholds ($\Delta=0.0196$) |
| **Linear Regression (OLS)** | 0.0796 | 0.1068 | 0.0114 | 0.8799 | 0.0798 | 0.8788 | 0.14s | Zero Overfitting ($\Delta=-0.0002$) |
| **Ridge Regression (L2)** | 0.0796 | 0.1068 | 0.0114 | 0.8799 | 0.0798 | 0.8788 | 0.09s | Zero Overfitting ($\Delta=-0.0002$) |
| **Dummy Regressor (Baseline)** | 0.2688 | 0.3081 | 0.0949 | -0.0001 | 0.2671 | 0.0000 | 0.00s | Error Floor Floor Benchmark |

### Champion Model Selection & Technical Justification
**Tuned HistGradientBoosting Regressor** is selected as the champion model:
1. **Highest Predictive Accuracy:** Achieves an extraordinary Test MAE of **0.0547**, Test RMSE of **0.0763**, and explains **93.86%** of total placement variance ($R^2 = 0.9386$).
2. **Computational Speed:** Uses integer-binned histograms for split point evaluation, training over $40\times$ faster than standard Gradient Boosting.
3. **Absence of Overfitting:** The train-to-test MAE gap is narrow ($\Delta = 0.0136$), demonstrating exceptional generalization across out-of-sample matches.
4. **Residual Quality:** Residual errors are normally distributed around $\mu = 0.00$ with homoscedastic dispersion across the entire prediction range.

---

## 6. Streamlit Web Application (`app.py`)

A full-featured, responsive, and production-ready **Streamlit Web Application** (`app.py`) is provided, directly powered by the exported champion model artifact (`model/best_model.pkl`).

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
├── PRCP-1012-GameWinnerPred.ipynb   # Master executed & validated Jupyter Notebook (2.14 MB)
├── app.py                           # Full-featured Streamlit web application
├── train_model.py                   # Standalone champion model training & export script
├── model/
│   └── best_model.pkl               # Serialized champion model artifact & metadata (~1.1 MB)
├── Data/
│   └── pubg.csv                     # Extracted official dataset (~659.5 MB)
├── requirements.txt                 # Complete environment dependencies
├── README.md                        # Comprehensive project report & documentation
├── .gitignore                       # Git ignore rules for cache and large CSVs
├── builder_cells.py                 # Notebook cell definitions & narratives
└── update_notebook_streamlit.py     # Reproducible notebook updater
```

---

## 9. GitHub & Streamlit Community Cloud Deployment

### GitHub Repository Setup
```bash
git init
git add PRCP-1012-GameWinnerPred.ipynb app.py train_model.py model/best_model.pkl requirements.txt README.md .gitignore
git commit -m "Deploy complete PUBG Game Winner Prediction capstone with Streamlit app"
git remote add origin https://github.com/abhayraj04/PUBG-InsightX.git
git branch -M main
git push -u origin main
```
*(Note: `.gitignore` automatically prevents pushing `Data/*.csv`, ensuring clean commits under GitHub's 100 MB file limit).*

### Streamlit Community Cloud Deployment
1. Log in to [share.streamlit.io](https://share.streamlit.io/) with your GitHub account.
2. Select your repository: `<your-username>/PRCP-1012-GameWinnerPred`.
3. Set the Main file path to `app.py`.
4. Click **Deploy**. The application will automatically install dependencies from `requirements.txt` and load `model/best_model.pkl` seamlessly.

---

## 10. Authors & Citation

- **Author:** Certified Data Scientist Candidate
- **Project ID:** `PRCP-1012-GameWinnerPred`
- **Evaluation Body:** DataMites™ Institute of Data Science
- **Standard Target:** Capstone Evaluation Grade: 90+ Score Standard
