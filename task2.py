import pandas as pd
import numpy as np
from typing import List

def calculate_expected_pnl(client_name: str, horizons: List[int]) -> dict:
    client_data = df[df['Name'] == client_name].copy()
    horizon_pnl_values = []
    
    for h in horizons:
        # Calculate mean PnL for each specific time horizon
        pnl = client_data['Side'] * client_data['Volume'] * (client_data[f'M{h}'] - client_data['Trade Price'])
        horizon_pnl_values.append(float(pnl.mean()))
        
    # Calculate aggregate PnL across all horizons
    mean_pnl = float(np.mean(horizon_pnl_values))
    
    return {'per_horizon': horizon_pnl_values, 'aggregate': mean_pnl}

def categorize_client_profitability(client_name: str) -> str:
    # Profitable if aggregate PnL is non-negative, else costly
    total_agg = calculate_expected_pnl(client_name, [5, 10, 15, 20, 25, 30])['aggregate']
    return 'profitable' if total_agg >= 0.0 else 'costly'

def compute_minimum_half_spread(client_name: str) -> float:
    client_data = df[df['Name'] == client_name].copy()
    
    # Extract target mid columns and calculate row-wise mean
    target_mid_columns = [f'M{h}' for h in [5, 10, 15, 20, 25, 30]]
    average_mids = client_data[target_mid_columns].mean(axis=1)
    
    # Calculate unspread PnL base
    unspread_pnl = client_data['Side'] * client_data['Volume'] * (average_mids - client_data['Trade Price'])
    
    average_unspread_pnl = unspread_pnl.mean()
    mean_volume = client_data['Volume'].mean()
    
    if mean_volume == 0.0:
        return 0.0
        
    # Calculate minimum half-spread delta required for breakeven
    optimal_delta = -average_unspread_pnl / mean_volume
    
    return float(optimal_delta) if optimal_delta > 0.0 else 0.0

# Compatibility aliases
expected_pnl = calculate_expected_pnl
classify_client = categorize_client_profitability
min_half_spread = compute_minimum_half_spread