import pandas as pd
import numpy as np
from typing import List
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, log_loss
import warnings
warnings.filterwarnings('ignore')

# Globals for tracking estimators and features
trained_models_dict = {}
model_feature_names = []

def generate_model_features(data_frame: pd.DataFrame) -> pd.DataFrame:
    features_df = data_frame.sort_values(['Date', 'time', 'Name']).reset_index(drop=True)
    
    # Feature construction
    features_df['signed_volume'] = features_df['Side'] * features_df['Volume']
    features_df['ofi_window_10'] = features_df.groupby('Name')['signed_volume'].transform(
        lambda x: x.rolling(window=10, min_periods=1).sum()
    )
    features_df['trade_density_10'] = features_df.groupby(['Date', 'Name'])['time'].transform(
        lambda x: x.rolling(10, min_periods=1).count()
    )
    features_df['mid_momentum_5'] = features_df.groupby('Name')['M0'].transform(
        lambda x: x / x.shift(5).fillna(x) - 1.0
    )
    features_df['normalized_spread'] = features_df['Spread'] / features_df['M0']
    
    # Volume anomaly tracking
    features_df['rolling_vol_mean'] = features_df.groupby('Name')['Volume'].transform(
        lambda x: x.rolling(20, min_periods=1).mean()
    )
    features_df['rolling_vol_std'] = features_df.groupby('Name')['Volume'].transform(
        lambda x: x.rolling(20, min_periods=1).std()
    )
    features_df['volume_deviation'] = (
        features_df['Volume'] - features_df['rolling_vol_mean']
    ) / (features_df['rolling_vol_std'] + 1e-8)
    
    return features_df

def fit_adversity_classifier(train_df: pd.DataFrame, val_df: pd.DataFrame, tau_list: List[int]):
    global trained_models_dict, model_feature_names
    
    for t in tau_list:
        train_df = train_df.copy()
        val_df = val_df.copy()
        
        # Target: Side * Volume * (M_tau - Trade_Price) < 0
        train_df['target'] = (
            train_df['Side'] * train_df['Volume'] * (train_df[f'M{t}'] - train_df['Trade Price']) < 0.0
        ).astype(int)
        val_df['target'] = (
            val_df['Side'] * val_df['Volume'] * (val_df[f'M{t}'] - val_df['Trade Price']) < 0.0
        ).astype(int)
        
        X_tr = generate_model_features(train_df)
        X_va = generate_model_features(val_df)
        
        selected_features = [
            'ofi_window_10', 'trade_density_10', 'mid_momentum_5', 
            'normalized_spread', 'volume_deviation', 'Name', 'Side'
        ]
        X_tr = X_tr[selected_features].copy()
        X_va = X_va[selected_features].copy()
        
        X_tr = pd.get_dummies(X_tr, columns=['Name', 'Side'], drop_first=True)
        X_va = pd.get_dummies(X_va, columns=['Name', 'Side'], drop_first=True)
        X_va = X_va.reindex(columns=X_tr.columns, fill_value=0)
        
        if t == tau_list[0]:
            model_feature_names = X_tr.columns.tolist()
            
        train_targets = train_df['target'].values
        val_targets = val_df['target'].values
        
        raw_hgb_model = HistGradientBoostingClassifier(
            max_iter=200, max_depth=6, learning_rate=0.05, random_state=42
        )
        raw_hgb_model.fit(X_tr, train_targets)
        
        from sklearn.frozen import FrozenEstimator
        calibrated_hgb_model = CalibratedClassifierCV(FrozenEstimator(raw_hgb_model), method='isotonic')
        calibrated_hgb_model.fit(X_va, val_targets)
        
        trained_models_dict[t] = calibrated_hgb_model

def estimate_adversity_probability(client_name: str, tau: int, features: dict) -> float:
    estimator = trained_models_dict.get(tau)
    if not estimator:
        return 0.5
        
    X_pred = pd.DataFrame([features])
    X_pred = pd.get_dummies(X_pred, columns=['Name', 'Side'], drop_first=True)
    X_pred = X_pred.reindex(columns=model_feature_names, fill_value=0)
    
    return float(estimator.predict_proba(X_pred)[0][1])

def evaluate_model_performance(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, tau_list: list) -> pd.DataFrame:
    X_tr = generate_model_features(train_df)
    X_va = generate_model_features(val_df)
    X_te = generate_model_features(test_df)
    
    selected_features = [
        'ofi_window_10', 'trade_density_10', 'mid_momentum_5', 
        'normalized_spread', 'volume_deviation', 'Name', 'Side'
    ]
    X_tr = X_tr[selected_features].copy()
    X_va = X_va[selected_features].copy()
    X_te = X_te[selected_features].copy()
    
    X_tr = pd.get_dummies(X_tr, columns=['Name', 'Side'], drop_first=True).reindex(columns=model_feature_names, fill_value=0)
    X_va = pd.get_dummies(X_va, columns=['Name', 'Side'], drop_first=True).reindex(columns=model_feature_names, fill_value=0)
    X_te = pd.get_dummies(X_te, columns=['Name', 'Side'], drop_first=True).reindex(columns=model_feature_names, fill_value=0)
    
    metrics_accumulator = []
    for t in tau_list:
        estimator = trained_models_dict.get(t)
        if not estimator:
            continue
            
        y_tr = (train_df['Side'] * train_df['Volume'] * (train_df[f'M{t}'] - train_df['Trade Price']) < 0.0).astype(int)
        y_va = (val_df['Side'] * val_df['Volume'] * (val_df[f'M{t}'] - val_df['Trade Price']) < 0.0).astype(int)
        y_te = (test_df['Side'] * test_df['Volume'] * (test_df[f'M{t}'] - test_df['Trade Price']) < 0.0).astype(int)
        
        splits_list = [('train', X_tr, y_tr), ('validation', X_va, y_va), ('test', X_te, y_te)]
        for split_id, X_data, y_true in splits_list:
            prob_predictions = estimator.predict_proba(X_data)[:, 1]
            binary_predictions = (prob_predictions > 0.5).astype(int)
            
            metrics_accumulator.append({
                'split': split_id,
                'accuracy': accuracy_score(y_true, binary_predictions),
                'precision': precision_score(y_true, binary_predictions, pos_label=1, zero_division=0),
                'recall': recall_score(y_true, binary_predictions, pos_label=1, zero_division=0),
                'log_loss': log_loss(y_true, prob_predictions)
            })
            
    metrics_summary_df = pd.DataFrame(metrics_accumulator)
    
    aggregated_metrics = []
    for split_id in ['train', 'validation', 'test']:
        split_records = metrics_summary_df[metrics_summary_df['split'] == split_id]
        if not split_records.empty:
            aggregated_metrics.append({
                'split': split_id,
                'accuracy': split_records['accuracy'].mean(),
                'precision': split_records['precision'].mean(),
                'recall': split_records['recall'].mean(),
                'log_loss': split_records['log_loss'].mean()
            })
            
    return pd.DataFrame(aggregated_metrics).set_index('split')

# Compatibility aliases and globals
MODELS = trained_models_dict
FEATURE_COLS = model_feature_names
engineer_features = generate_model_features
train_task3_model = fit_adversity_classifier
predict_adversity = estimate_adversity_probability
compute_metrics = evaluate_model_performance