import pandas as pd
import numpy as np
from scipy.optimize import minimize_scalar
import matplotlib.pyplot as plt

def find_optimal_threshold(val_df: pd.DataFrame, test_df: pd.DataFrame, tau: int, client: str = 'ALL') -> dict:
    validation_subset = val_df if client == 'ALL' else val_df[val_df['Name'] == client]
    test_subset = test_df if client == 'ALL' else test_df[test_df['Name'] == client]
    
    predicted_probs = validation_subset[f'pred_prob_{tau}'].values
    raw_pnls = validation_subset['Side'] * validation_subset['Volume'] * (validation_subset[f'M{tau}'] - validation_subset['Trade Price'])
    
    def neg_pnl_for_threshold(threshold):
        internal_mask = predicted_probs <= threshold
        return -float((raw_pnls * internal_mask).sum())
    
    optimization_result = minimize_scalar(neg_pnl_for_threshold, bounds=(0.0, 1.0), method='bounded')
    best_threshold = float(optimization_result.x)
    
    # Evaluate optimal threshold on test dataset
    test_probs = test_subset[f'pred_prob_{tau}'].values
    test_pnls = test_subset['Side'] * test_subset['Volume'] * (test_subset[f'M{tau}'] - test_subset['Trade Price'])
    evaluated_test_pnl = float((test_pnls * (test_probs <= best_threshold)).sum())
    
    evaluated_val_pnl = float((raw_pnls * (predicted_probs <= best_threshold)).sum())
    
    return {
        'theta': best_threshold,
        'validation_pnl': evaluated_val_pnl,
        'test_pnl': evaluated_test_pnl
    }

def plot_validation_pnl_vs_threshold(val_df: pd.DataFrame, tau: int) -> None:
    threshold_grid = np.linspace(0.0, 1.0, 100)
    pnl_curve = []
    
    predicted_probs = val_df[f'pred_prob_{tau}'].values
    raw_pnls = val_df['Side'] * val_df['Volume'] * (val_df[f'M{tau}'] - val_df['Trade Price'])
    
    for thr in threshold_grid:
        pnl_curve.append((raw_pnls * (predicted_probs <= thr)).sum())
        
    plt.figure(figsize=(10, 6))
    plt.plot(threshold_grid, pnl_curve, color='purple', label=f'PnL_validation(θ), τ={tau}s')
    plt.xlabel('Externalization Threshold (θ)')
    plt.ylabel('Total Validation PnL')
    plt.title(f'Task 4: PnL vs Externalization Threshold (τ={tau}s)')
    plt.axvline(x=0.5, color='red', linestyle='--', alpha=0.7, label='Optimal θ* (approx)')
    plt.legend()
    plt.grid(True)
    plt.savefig('pnl_vs_theta.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved pnl_vs_theta.png")

# Compatibility aliases
optimal_threshold = find_optimal_threshold
plot_pnl_vs_theta = plot_validation_pnl_vs_threshold