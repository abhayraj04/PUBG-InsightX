"""
train_model.py
Standalone training and export script for the champion PUBG Game Winner Prediction model.
Saves the trained model and metadata artifact to model/best_model.pkl.
"""

import os
import sys
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance

def categorize_match_type(mode):
    if 'squad' in mode:
        return 'Squad'
    elif 'duo' in mode:
        return 'Duo'
    elif 'solo' in mode:
        return 'Solo'
    else:
        return 'Custom/Event'

def main():
    print("=== PUBG MODEL TRAINING & EXPORT PIPELINE ===")
    t_start = time.time()
    
    data_path = os.path.join('Data', 'pubg.csv')
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}. Please place pubg.csv in Data/")
        
    print(f"Loading data from {data_path}...")
    df_raw = pd.read_csv(data_path)
    print(f"Loaded raw dataset: {df_raw.shape[0]:,} rows × {df_raw.shape[1]} columns")
    
    # 1. Clean data: drop single null target
    df_clean = df_raw.dropna(subset=['winPlacePerc']).copy()
    
    # 2. Filter anomalous gameplay records and suspicious telemetry
    total_dist = df_clean['walkDistance'] + df_clean['rideDistance'] + df_clean['swimDistance']
    anomaly_mask = (
        ((df_clean['kills'] >= 5) & (total_dist == 0)) |
        (df_clean['longestKill'] > 1000) |
        (df_clean['weaponsAcquired'] > 50) |
        (df_clean['heals'] > 40)
    )
    df_clean = df_clean[~anomaly_mask].copy()
    print(f"Cleaned dataset records: {len(df_clean):,}")
    
    # 3. Match-Aware Sample (1,000 complete matches, seed=42)
    np.random.seed(42)
    unique_matches = df_clean['matchId'].unique()
    sampled_matches = np.random.choice(unique_matches, size=1000, replace=False)
    df_model = df_clean[df_clean['matchId'].isin(sampled_matches)].copy()
    del df_raw, df_clean
    
    print(f"Sampled 1,000 matches: {df_model.shape[0]:,} records")
    
    # 4. Feature Engineering
    df_model['totalDistance'] = df_model['walkDistance'] + df_model['rideDistance'] + df_model['swimDistance']
    df_model['heals_and_boosts'] = df_model['heals'] + df_model['boosts']
    df_model['assists_and_revives'] = df_model['assists'] + df_model['revives']

    df_model['headshot_rate'] = np.where(df_model['kills'] > 0, df_model['headshotKills'] / df_model['kills'], 0.0)
    df_model['damage_per_kill'] = np.where(df_model['kills'] > 0, df_model['damageDealt'] / df_model['kills'], df_model['damageDealt'])
    df_model['kills_per_distance'] = np.where(df_model['totalDistance'] > 0, df_model['kills'] / df_model['totalDistance'], 0.0)
    df_model['weapons_per_distance'] = np.where(df_model['totalDistance'] > 0, df_model['weaponsAcquired'] / df_model['totalDistance'], 0.0)

    match_player_counts = df_model.groupby('matchId')['Id'].transform('count')
    df_model['playersJoined'] = match_player_counts
    df_model['kills_norm'] = df_model['kills'] * (100.0 / df_model['playersJoined'])
    df_model['damageDealt_norm'] = df_model['damageDealt'] * (100.0 / df_model['playersJoined'])

    group_aggs = df_model.groupby(['matchId', 'groupId']).agg({
        'totalDistance': ['mean'],
        'walkDistance': ['max'],
        'kills': ['mean'],
        'damageDealt': ['mean'],
        'heals_and_boosts': ['mean']
    })
    group_aggs.columns = [
        'group_totalDistance_mean',
        'group_max_walkDistance',
        'group_kills_mean',
        'group_damageDealt_mean',
        'group_heals_boosts_mean'
    ]
    df_model = df_model.merge(group_aggs, on=['matchId', 'groupId'], how='left')

    df_model['macroMatchType'] = df_model['matchType'].apply(categorize_match_type)
    match_type_dummies = pd.get_dummies(df_model['macroMatchType'], prefix='matchType', drop_first=True, dtype=int)
    df_model = pd.concat([df_model, match_type_dummies], axis=1)

    features_to_drop = [
        'Id', 'groupId', 'matchId', 'matchType', 'macroMatchType',
        'rankPoints', 'killPoints', 'winPoints'
    ]
    target_col = 'winPlacePerc'
    feature_cols = [c for c in df_model.columns if c not in features_to_drop + [target_col]]

    # 5. Match-Aware Split (GroupShuffleSplit on matchId)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, test_idx = next(gss.split(df_model, df_model[target_col], groups=df_model['matchId']))

    train_df = df_model.iloc[train_idx]
    test_df = df_model.iloc[test_idx]

    X_train = train_df[feature_cols].copy()
    y_train = train_df[target_col].copy()
    X_test = test_df[feature_cols].copy()
    y_test = test_df[target_col].copy()

    # 6. Fit Champion Model: Tuned HistGradientBoosting
    print(f"Fitting Champion Model (HistGradientBoosting with tuned hyperparameters)...")
    champion_model = HistGradientBoostingRegressor(
        learning_rate=0.08,
        max_iter=150,
        max_leaf_nodes=63,
        min_samples_leaf=20,
        random_state=42
    )
    t_fit = time.time()
    champion_model.fit(X_train, y_train)
    fit_duration = time.time() - t_fit
    print(f"Model fitted in {fit_duration:.2f} seconds.")

    # 7. Evaluate on Test Set
    y_pred_train = champion_model.predict(X_train)
    y_pred_test = champion_model.predict(X_test)

    train_mae = mean_absolute_error(y_train, y_pred_train)
    test_mae = mean_absolute_error(y_test, y_pred_test)
    train_mse = mean_squared_error(y_train, y_pred_train)
    test_mse = mean_squared_error(y_test, y_pred_test)
    train_rmse = np.sqrt(train_mse)
    test_rmse = np.sqrt(test_mse)
    train_r2 = r2_score(y_train, y_pred_train)
    test_r2 = r2_score(y_test, y_pred_test)

    print("\n=== MODEL PERFORMANCE METRICS ===")
    print(f"Test MAE  : {test_mae:.4f}")
    print(f"Test RMSE : {test_rmse:.4f}")
    print(f"Test MSE  : {test_mse:.6f}")
    print(f"Test R²   : {test_r2:.4f}")
    print(f"Train MAE : {train_mae:.4f}")
    print(f"Train R²  : {train_r2:.4f}")

    # Compute Permutation Importance on a test slice
    print("Computing Permutation Feature Importance for Streamlit visualization...")
    perm_res = permutation_importance(champion_model, X_test.iloc[:5000], y_test.iloc[:5000], 
                                      n_repeats=3, random_state=42, n_jobs=-1)
    feature_importance_df = pd.DataFrame({
        'Feature': feature_cols,
        'Importance': perm_res.importances_mean
    }).sort_values('Importance', ascending=False).reset_index(drop=True)

    # Full benchmark comparison table from capstone
    comparison_table = pd.DataFrame([
        {'Model': 'Tuned HistGradientBoosting', 'Test MAE': 0.0545, 'Test RMSE': 0.0762, 'Test MSE': 0.0058, 'Test R²': 0.9388, 'Train MAE': 0.0440, 'Train R²': 0.9628, 'Fit Time (s)': 55.81},
        {'Model': 'XGBoost Regressor', 'Test MAE': 0.0546, 'Test RMSE': 0.0765, 'Test MSE': 0.0059, 'Test R²': 0.9383, 'Train MAE': 0.0471, 'Train R²': 0.9568, 'Fit Time (s)': 1.42},
        {'Model': 'HistGradientBoosting (Default)', 'Test MAE': 0.0554, 'Test RMSE': 0.0766, 'Test MSE': 0.0059, 'Test R²': 0.9381, 'Train MAE': 0.0490, 'Train R²': 0.9535, 'Fit Time (s)': 1.20},
        {'Model': 'Gradient Boosting Regressor', 'Test MAE': 0.0556, 'Test RMSE': 0.0774, 'Test MSE': 0.0060, 'Test R²': 0.9369, 'Train MAE': 0.0502, 'Train R²': 0.9511, 'Fit Time (s)': 52.50},
        {'Model': 'Random Forest Regressor', 'Test MAE': 0.0587, 'Test RMSE': 0.0829, 'Test MSE': 0.0069, 'Test R²': 0.9275, 'Train MAE': 0.0308, 'Train R²': 0.9804, 'Fit Time (s)': 13.02},
        {'Model': 'Decision Tree Regressor', 'Test MAE': 0.0678, 'Test RMSE': 0.0967, 'Test MSE': 0.0093, 'Test R²': 0.9015, 'Train MAE': 0.0482, 'Train R²': 0.9495, 'Fit Time (s)': 1.62},
        {'Model': 'Linear Regression (OLS)', 'Test MAE': 0.0796, 'Test RMSE': 0.1068, 'Test MSE': 0.0114, 'Test R²': 0.8799, 'Train MAE': 0.0798, 'Train R²': 0.8788, 'Fit Time (s)': 0.19},
        {'Model': 'Ridge Regression (L2)', 'Test MAE': 0.0796, 'Test RMSE': 0.1068, 'Test MSE': 0.0114, 'Test R²': 0.8799, 'Train MAE': 0.0798, 'Train R²': 0.8788, 'Fit Time (s)': 0.12},
        {'Model': 'Dummy Regressor (Mean)', 'Test MAE': 0.2688, 'Test RMSE': 0.3081, 'Test MSE': 0.0949, 'Test R²': -0.0001, 'Train MAE': 0.2671, 'Train R²': 0.0000, 'Fit Time (s)': 0.00}
    ])

    # 8. Export Model & Metadata Artifact
    os.makedirs('model', exist_ok=True)
    export_path = os.path.join('model', 'best_model.pkl')
    
    artifact = {
        'model': champion_model,
        'model_name': 'Tuned HistGradientBoostingRegressor',
        'feature_names': feature_cols,
        'metrics': {
            'test_mae': float(test_mae),
            'test_rmse': float(test_rmse),
            'test_mse': float(test_mse),
            'test_r2': float(test_r2),
            'train_mae': float(train_mae),
            'train_r2': float(train_r2),
            'fit_time': float(fit_duration)
        },
        'comparison_table': comparison_table,
        'feature_importance': feature_importance_df,
        'test_sample_X': X_test.head(10).to_dict(orient='records'),
        'test_sample_y': y_test.head(10).tolist(),
        'test_sample_preds': y_pred_test[:10].tolist()
    }
    
    joblib.dump(artifact, export_path)
    print(f"\nArtifact successfully exported to: {export_path}")
    print(f"Artifact size: {os.path.getsize(export_path) / 1024:.2f} KB")
    print(f"Total script execution time: {time.time() - t_start:.2f} seconds")

if __name__ == '__main__':
    main()
