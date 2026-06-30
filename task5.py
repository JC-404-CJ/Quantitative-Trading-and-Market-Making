import numpy as np
import pandas as pd
from collections import deque
from typing import Tuple, Dict

# Core constants
MM_GAMMA_BASE = 0.5
MM_BETA_ALPHA_BASE = 3.0
MM_LAMBDA_FILL = 0.5
MM_GAMMA_FILL_DECAY = 2.0
MM_PHI_PENALTY = 1.0

MM_C_MIN = 0.5
MM_DELTA_MAX = 50e-4  # 50 bps
MM_MIN_FILL_RATE = 0.05
MM_FILL_WINDOW = 50
MM_EWMA_FAST = 0.1
MM_EWMA_SLOW = 0.02
MM_REGIME_Z_THRESH = 2.5
MM_N_VOL_HISTORY = 20

# Global state dict for non-backtesting runs
strategy_state = {
    'ewma_fast': None,
    'ewma_slow': None,
    'shift_counter': 0,
    'fill_history': deque(maxlen=MM_FILL_WINDOW)
}

def update_market_regime(sigma: float, state_dict: dict) -> str:
    if state_dict['ewma_fast'] is None:
        state_dict['ewma_fast'] = state_dict['ewma_slow'] = sigma
    else:
        state_dict['ewma_fast'] = MM_EWMA_FAST * sigma + (1.0 - MM_EWMA_FAST) * state_dict['ewma_fast']
        state_dict['ewma_slow'] = MM_EWMA_SLOW * sigma + (1.0 - MM_EWMA_SLOW) * state_dict['ewma_slow']

    if state_dict['shift_counter'] > 0:
        state_dict['shift_counter'] -= 1
        return "shift"

    if state_dict['ewma_slow'] > 1e-9:
        z_score = (state_dict['ewma_fast'] - state_dict['ewma_slow']) / state_dict['ewma_slow']
        if z_score > MM_REGIME_Z_THRESH * 0.5:
            state_dict['shift_counter'] = 10
            return "shift"
        if z_score > MM_REGIME_Z_THRESH * 0.2:
            return "elevated"
    return "normal"

def check_fill_rate_status(state_dict: dict) -> str:
    if not state_dict['fill_history']:
        return "hold"
    f_rate = np.mean(state_dict['fill_history'])
    if f_rate < MM_MIN_FILL_RATE:
        return "loosen"
    if f_rate > 0.3:
        return "tighten_ok"
    return "hold"

def get_dynamic_beta(alpha: float, regime: str, fill_signal: str, beta_alpha_val: float) -> float:
    if regime == "shift":
        return 50.0
    if regime == "elevated":
        regime_mult = 3.0 if fill_signal != "loosen" else 1.0
    else:
        regime_mult = 0.5 if fill_signal == "loosen" else 1.0

    if alpha < 0.4:
        alpha_mult = 0.5
    elif alpha < 0.6:
        alpha_mult = 1.0
    elif alpha < 0.7:
        alpha_mult = 2.0
    else:
        alpha_mult = 4.0

    return beta_alpha_val * regime_mult * alpha_mult

def compute_quoting_spreads(
    inventory: float, 
    sigma: float, 
    alpha: float, 
    eta: float, 
    state_dict: dict = None,
    gamma_base_val: float = None,
    beta_alpha_val: float = None
) -> Tuple[float, float]:
    sigma = max(sigma, 1e-6)
    
    current_state = state_dict if state_dict is not None else strategy_state
    gamma_val = gamma_base_val if gamma_base_val is not None else MM_GAMMA_BASE
    beta_val = beta_alpha_val if beta_alpha_val is not None else MM_BETA_ALPHA_BASE

    regime = update_market_regime(sigma, current_state)
    fill_signal = check_fill_rate_status(current_state)
    
    if regime == "shift":
        return MM_DELTA_MAX, MM_DELTA_MAX
    
    beta_eff = get_dynamic_beta(alpha, regime, fill_signal, beta_val)
    gamma_eff = gamma_val * (1.0 + beta_eff * alpha)
    T_remaining = max(1.0 - eta, 0.01)
    delta_base = gamma_eff * sigma * np.sqrt(T_remaining)
    
    if eta > 0.90:
        skew = gamma_val * sigma * inventory * 10.0
    else:
        skew = gamma_val * sigma * inventory * 0.1
        
    bid_spread = delta_base + skew
    ask_spread = delta_base - skew
    
    bid_spread = float(np.clip(bid_spread, MM_C_MIN * sigma, MM_DELTA_MAX))
    ask_spread = float(np.clip(ask_spread, MM_C_MIN * sigma, MM_DELTA_MAX))
    
    return bid_spread, ask_spread

def backtest_quoting_strategy(
    df: pd.DataFrame, 
    tau: int = 30,
    eval_mode: bool = False,
    gamma_base: float = None,
    beta_alpha: float = None,
    lambda_: float = None,
    gamma_fill: float = None
) -> Tuple[float, dict] or None:
    # Set hyperparameter defaults
    gamma_base_val = gamma_base if gamma_base is not None else MM_GAMMA_BASE
    beta_alpha_val = beta_alpha if beta_alpha is not None else MM_BETA_ALPHA_BASE
    lambda_fill_val = lambda_ if lambda_ is not None else MM_LAMBDA_FILL
    gamma_decay_val = gamma_fill if gamma_fill is not None else MM_GAMMA_FILL_DECAY

    # Initialize local simulation state
    local_state = {
        'ewma_fast': None,
        'ewma_slow': None,
        'shift_counter': 0,
        'fill_history': deque(maxlen=MM_FILL_WINDOW)
    }
    
    df = df.sort_values(["Date", "time"]).reset_index(drop=True)
    mid_history = deque(maxlen=MM_N_VOL_HISTORY + 5)
    
    total_fills = 0
    total_trades = 0
    
    daily_trade_pnls = []
    daily_net_pnls = []
    daily_inventories = []
    daily_penalties = []
    daily_spread_captures = []
    daily_adverse_selections = []
    dates_list = []
    
    current_day_pnl = 0.0
    current_day_spread_capture = 0.0
    current_day_adverse_selection = 0.0
    current_inventory = 0.0
    current_date = None
    
    rng = np.random.default_rng(seed=42)
    
    for _, row in df.iterrows():
        trade_date = row["Date"]
        
        # Day transition
        if current_date is None:
            current_date = trade_date
        if trade_date != current_date:
            dates_list.append(current_date)
            daily_trade_pnls.append(current_day_pnl)
            
            # Compute end-of-day diagnostics
            daily_inventories.append(current_inventory)
            # Penalty: phi * inventory^2 * sigma^2
            last_sigma = sigma if 'sigma' in locals() else 1e-4
            penalty_val = MM_PHI_PENALTY * (current_inventory ** 2) * (last_sigma ** 2)
            daily_penalties.append(penalty_val)
            daily_net_pnls.append(current_day_pnl - penalty_val)
            
            daily_spread_captures.append(current_day_spread_capture)
            daily_adverse_selections.append(current_day_adverse_selection)
            
            # Reset daily variables
            current_day_pnl = 0.0
            current_day_spread_capture = 0.0
            current_day_adverse_selection = 0.0
            current_inventory = 0.0
            current_date = trade_date
            
        # Compute volatility (sigma)
        mid_history.append(float(row["M0"]))
        mids = np.array(list(mid_history)[-MM_N_VOL_HISTORY:], dtype=float)
        if len(mids) > 1:
            returns = np.diff(mids) / mids[:-1]
            sigma = float(np.sqrt(np.mean(returns ** 2)))
        else:
            sigma = 1e-4
            
        alpha = float(row.get(f"pred_prob_{tau}", 0.5))
        
        # Calculate day fraction (eta)
        try:
            t_now = pd.to_datetime(row['time'])
            t_open = t_now.replace(hour=9, minute=0, second=0)
            t_close = t_now.replace(hour=17, minute=0, second=0)
            eta = float(np.clip((t_now - t_open) / (t_close - t_open), 0.0, 1.0))
        except:
            eta = 0.5
            
        side = int(row["Side"])
        bid_spread, ask_spread = compute_quoting_spreads(
            current_inventory, sigma, alpha, eta, 
            state_dict=local_state, 
            gamma_base_val=gamma_base_val, 
            beta_alpha_val=beta_alpha_val
        )
        side_spread = bid_spread if side == 1 else ask_spread
        
        # Determine fill rate probability
        fill_probability = lambda_fill_val * np.exp(-gamma_decay_val * side_spread / max(sigma, 1e-6))
        is_filled = rng.random() < fill_probability
        local_state['fill_history'].append(int(is_filled))
        
        total_trades += 1
        if is_filled:
            total_fills += 1
            exec_price = float(row["M0"]) - side * side_spread
            
            # Compute trade PnL component
            trade_realized_pnl = 0.0
            avg_mid_future = 0.0
            count_m = 0
            for t_hor in [5, 10, 15, 20, 25, 30]:
                col = f"M{t_hor}"
                if col in row.index:
                    trade_realized_pnl += (1.0/6.0) * float(row["Volume"]) * (float(row[col]) - exec_price)
                    avg_mid_future += (1.0/6.0) * float(row[col])
                    count_m += 1
            if count_m == 0:
                avg_mid_future = float(row["M0"])
                
            trade_realized_pnl *= side
            current_day_pnl += trade_realized_pnl
            
            # Accumulate diagnostic components
            current_day_spread_capture += float(row["Volume"]) * side_spread
            current_day_adverse_selection += side * float(row["Volume"]) * (float(row["M0"]) - avg_mid_future)
            current_inventory += side * float(row["Volume"])
            
    # Capture final day transition
    if current_day_pnl != 0.0 or total_trades > 0:
        dates_list.append(current_date)
        daily_trade_pnls.append(current_day_pnl)
        daily_inventories.append(current_inventory)
        last_sigma = sigma if 'sigma' in locals() else 1e-4
        penalty_val = MM_PHI_PENALTY * (current_inventory ** 2) * (last_sigma ** 2)
        daily_penalties.append(penalty_val)
        daily_net_pnls.append(current_day_pnl - penalty_val)
        daily_spread_captures.append(current_day_spread_capture)
        daily_adverse_selections.append(current_day_adverse_selection)
        
    # Compute performance metrics
    sharpe = np.sum(daily_trade_pnls) / (np.std(daily_trade_pnls) + 1e-8) if len(daily_trade_pnls) > 1 else 0.0
    fill_rate = total_fills / max(total_trades, 1)
    
    cumulative_pnl_curve = np.cumsum(daily_trade_pnls)
    running_max = np.maximum.accumulate(cumulative_pnl_curve)
    peak_drawdown = np.max(running_max - cumulative_pnl_curve) if len(cumulative_pnl_curve) > 0 else 0.0
    
    if eval_mode:
        # For hyperparameter tuning grid search, evaluate on net daily PnL (including inventory risk penalty)
        eval_sharpe = np.sum(daily_net_pnls) / (np.std(daily_net_pnls) + 1e-8) if len(daily_net_pnls) > 1 else 0.0
        diagnostics_dict = {
            'dates': dates_list,
            'spread_capture': daily_spread_captures,
            'adverse_selection': daily_adverse_selections,
            'inventory_penalty': daily_penalties,
            'end_inventory': daily_inventories,
            'filled_trades': total_fills,
            'total_trades': total_trades
        }
        return eval_sharpe, diagnostics_dict
    else:
        print(f"Validation Sharpe: {sharpe:.4f}")
        print(f"Max Drawdown: {peak_drawdown:.4f}")
        print(f"Fill Rate: {fill_rate:.2%}")
        print(f"Total Trades: {total_trades}")
        return None

# Compatibility aliases
quote = compute_quoting_spreads
validate_quote = backtest_quoting_strategy