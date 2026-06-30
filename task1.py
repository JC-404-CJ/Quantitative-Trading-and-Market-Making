import pandas as pd
import numpy as np
from typing import List

# df variable is injected dynamically from the environment
def compute_adversity_rates(client_name: str, horizons: List[int]) -> List[float]:
    # Extract records specific to the client
    client_records = df[df['Name'] == client_name].copy()
    rates_list = []
    
    for h in horizons:
        # Calculate PnL for each trade at the specified horizon
        trade_pnl = client_records['Side'] * client_records['Volume'] * (client_records[f'M{h}'] - client_records['Trade Price'])
        
        # Identify trades that resulted in a loss
        adverse_flags = (trade_pnl < 0.0).astype(int)
        
        # Calculate and round the marginal adversity rate percentage
        marginal_rate = float(adverse_flags.mean() * 100.0)
        rates_list.append(round(marginal_rate, 2))
        
    return rates_list

# Compatibility alias
adversity_profile = compute_adversity_rates