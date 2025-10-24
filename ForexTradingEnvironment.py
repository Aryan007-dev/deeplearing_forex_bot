
import talib
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torch.distributions import Categorical
import pandas as pd
import numpy as np
import random
import math
import os
from tqdm import tqdm
import matplotlib.pyplot as plt
import json
import pickle
import time
from collections import defaultdict
import torch.nn.functional as F
from scipy import stats
SAFE_COLUMNS = [
    # --- Top 20 Predictive Features ---
    'log_return_4h',
    'CCI_15min',
    'log_return_1h',
    'WILLR_15min',
    'RSI_15min',
    'log_return_15min',
    'WILLR_1h',
    'STOCH_K_15min',
    'STOCH_K_1h',
    'CDL_HAMMER_1h',
    'WILLR_4h',
    'roll_std_10_15min',
    'MACD_15min',
    'CDL_DOJI_4h',
    'CCI_1h',
    'CCI_4h',
    'TRANGE_4h',
    'MACD_1h',
    'MACD_signal_1h',
    'CDL_ENGULFING_1h',

    # --- Essential Columns for Environment Logic ---
    "open_15min",
    "high_15min",
    "low_15min",
    "close_15min"
]
def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"🚀 Using CUDA device: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("🖥️ Using CPU (CUDA not available)")
    return device
class ForexTradingEnvironment:
    def __init__(self, raw_csv_path, norm_csv_path, seq_len, initial_balance=10000,
                 spread=0.0002, commission=0.000075, swap_rate=0.0002,
                 base_risk_per_trade=0.01, volatility_factor=0.7,
                 confidence_threshold=0.65, min_rrr=2.0, max_rrr=5.0,
                 trailing_tp_factor=0.3, breakeven_at_rrr=1.5, max_trade_duration=48,
                 max_daily_trades=5, daily_drawdown_limit=0.03, max_drawdown_limit=0.05,
                 slippage_factor=0.0001, verbose=False):
        # Load data
        # This is the new, corrected code
        self.raw_df = pd.read_csv(raw_csv_path, parse_dates=['datetime'], index_col='datetime')
        self.norm_df = pd.read_csv(norm_csv_path, parse_dates=['datetime'], index_col='datetime')

        # --- FIX: Filter the normalized DataFrame using SAFE_COLUMNS ---
        # Ensure only the selected features are used by the environment
        safe_cols_in_df = [col for col in SAFE_COLUMNS if col in self.norm_df.columns]
        self.norm_df = self.norm_df[safe_cols_in_df]
        # --- End of fix ---

        # Extract timeframes from the NOW-FILTERED normalized data
        self.timeframes = sorted(list(set(col.split("_")[-1] for col in self.norm_df.columns)))
        self.tf_columns = {tf: [col for col in self.norm_df.columns if col.endswith(f"_{tf}")]
                          for tf in self.timeframes}
        self.norm_data = {tf: self.norm_df[self.tf_columns[tf]].values.astype(np.float32)
                         for tf in self.timeframes}
        self.datetime_index = self.raw_df.index
        self.device = get_device()
        self.is_training_mode = True


        # Extract timeframes from normalized data


        # Extract raw data structure similarly
        self.raw_tf_columns = {tf: [col for col in self.raw_df.columns if col.endswith(f"_{tf}")]
                              for tf in self.timeframes}
        self.raw_data = {tf: self.raw_df[self.raw_tf_columns[tf]].values.astype(np.float32)
                        for tf in self.timeframes}

        # Environment parameters
        self.add_input_noise = False
        self.regime_diversification = False
        self.last_trade_regime = None
        self.seq_len = seq_len
        self.initial_balance = initial_balance
        self.balance = initial_balance
        self.equity = initial_balance
        self.spread = spread
        self.base_risk_per_trade = base_risk_per_trade
        self.volatility_factor = volatility_factor
        self.max_daily_trades=max_daily_trades
        self.confidence_threshold = confidence_threshold
        self.min_rrr = min_rrr
        self.max_rrr = max_rrr
        self.trailing_tp_factor = trailing_tp_factor
        self.breakeven_at_rrr = breakeven_at_rrr
        self.max_trade_duration = max_trade_duration
        self.verbose = verbose
        self.volatility_window = 20
        self.base_tf = self.timeframes[0]
        self.datetime_index = self.raw_df.index
        self.target_close_index = 3  # Assuming close is the 4th column (0-based index)
        self.trade_cooldown = 0  # Steps before next trade
        self.max_daily_trades = 5  # Max trades per day

        # State tracking
         # Enhanced trading costs
        self.spread = spread  # Bid/ask spread
        self.commission = commission  # Per trade commission (0.75 pip)
        self.swap_rate = swap_rate  # Overnight financing cost
        self.slippage_factor = slippage_factor  # Random slippage factor

        # Enhanced risk management
        self.daily_drawdown_limit = daily_drawdown_limit  # 3% of equity
        self.max_drawdown_limit = max_drawdown_limit  # 5% of equity
        self.daily_peak_equity = initial_balance
        self.current_date = None
        self.last_trade_day = None
        self.consecutive_losses = 0
        self.win_streak = 0
        self.position = None
        self.current_step = seq_len
        self.max_steps = len(self.raw_df) - 1
        self.trade_counter = 0
        self.equity_curve = [initial_balance]
        self.trade_history = []
        self.step_history = []
        self.current_regime = 0
        self.skipped_trades = 0
        self.max_drawdown = 0
        self.peak_balance = initial_balance
        self.market_regime = "neutral"

    def reset(self):
        """Reset the environment to initial state"""
        self.balance = self.initial_balance
        self.equity = self.initial_balance
        self.position = None
        self.current_step = self.seq_len
        self.trade_counter = 0
        self.trade_history = []
        self.step_history = []
        self.equity_curve = [self.initial_balance]
        self.skipped_trades = 0
        self.max_drawdown = 0
        self.peak_balance = self.initial_balance
        self.market_regime = "neutral"
        self.trade_cooldown = 0
        self.spread = np.random.uniform(0.00015, 0.00030)
        self.base_risk_per_trade = np.random.uniform(0.005, 0.015)
        return self._get_norm_state()

    def _get_norm_state(self):
        """Get normalized market state with optional input noise"""
        state = {}
        for tf in self.timeframes:
            start_idx = self.current_step - self.seq_len
            end_idx = self.current_step
            state[tf] = self.norm_data[tf][start_idx:end_idx]
            # --- NEW: Feature Dropping Augmentation ---
            if self.is_training_mode and np.random.rand() < 0.1: # Apply 10% of the time
                # Drop up to 20% of indicator columns
                num_features = state[tf].shape[1]
                num_to_drop = int(num_features * 0.2)
                cols_to_drop = np.random.choice(range(num_features), num_to_drop, replace=False)
                state[tf][:, cols_to_drop] = 0 # Zero out the features
        # --- End of Augmentation ---

            # Optional Gaussian noise
            if self.add_input_noise:
                noise = np.random.normal(0, 0.03, state[tf].shape)
                state[tf] = np.clip(state[tf] + noise, -1, 1)

        return state
    def _get_raw_state(self):
        """Get raw market state (for environment calculations)"""
        state = {}
        for tf in self.timeframes:
            start_idx = self.current_step - self.seq_len
            end_idx = self.current_step
            state[tf] = self.raw_data[tf][start_idx:end_idx]
        return state

    def _calculate_volatility(self):
        """Calculate current market volatility (ATR-like)"""
        if self.current_step < self.seq_len + self.volatility_window:
            return 0.0005  # Default volatility

        # Get raw data for base timeframe
        base_data = self.raw_data[self.base_tf]
        start_idx = self.current_step - self.volatility_window
        end_idx = self.current_step

        highs = base_data[start_idx:end_idx, 1]  # High prices
        lows = base_data[start_idx:end_idx, 2]   # Low prices
        closes = base_data[start_idx:end_idx, 3] # Close prices

        # Calculate True Range
        hl = highs - lows
        hc = np.abs(highs - np.roll(closes, 1))
        lc = np.abs(lows - np.roll(closes, 1))
        tr = np.maximum(hl, np.maximum(hc, lc))
        return np.mean(tr[1:])  # Skip first NaN value

    def _detect_market_regime(self):
        """Detect current market regime based on price action"""
        # Get close prices for base timeframe
        base_data = self.raw_data[self.base_tf]
        start_idx = self.current_step - 50
        end_idx = self.current_step
        closes = base_data[start_idx:end_idx, 3]

        if len(closes) < 30:
            return "neutral"

        # Calculate short-term and long-term trends
        short_term = np.mean(closes[-10:]) - np.mean(closes[-20:-10])
        long_term = np.mean(closes[-30:]) - np.mean(closes[-50:-30])
        volatility = np.std(closes[-20:]) / np.mean(closes[-20:])

        # Determine market regime
        if volatility < 0.0003:
            return "range"
        elif short_term > 0.0005 and long_term > 0.0002:
            return "bullish"
        elif short_term < -0.0005 and long_term < -0.0002:
            return "bearish"
        else:
            return "neutral"

    def _calculate_dynamic_rrr(self, confidence, market_regime):
        """
        Calculate dynamic RRR based on confidence and market regime
        Higher confidence = higher RRR, but capped at max_rrr
        """
        # Base RRR based on confidence
        rrr = self.min_rrr + (confidence - 0.5) * (self.max_rrr - self.min_rrr) * 2

        # Adjust based on market regime
        if market_regime == "bullish":
            rrr *= 1.1  # Slightly higher RRR in strong trends
        elif market_regime == "bearish":
            rrr *= 1.1
        elif market_regime == "range":
            rrr *= 0.9  # Lower RRR in ranging markets

        return min(max(rrr, self.min_rrr), self.max_rrr)

    def _calculate_position_size(self, entry_price, stop_loss_price, confidence=0.5, entropy=0.5):
        """
        Advanced position sizing with confidence-based scaling and entropy adjustment
        Returns size in dollars and number of units
        """
        # Entropy-based risk reduction (higher entropy = lower risk)
        entropy_factor = 1.0 - entropy * 0.5  # 50% reduction at max uncertainty

        # Base risk amount
        base_risk_amount = self.initial_balance * self.base_risk_per_trade * entropy_factor

        # Confidence-based risk scaling
        confidence_multiplier = 1.0
        if confidence > self.confidence_threshold:
            confidence_multiplier = 1.0 + (confidence - self.confidence_threshold) * 2.0
        risk_amount = base_risk_amount * confidence_multiplier

        # Calculate price difference in pips
        price_diff = abs(entry_price - stop_loss_price)
        pip_diff = price_diff / 0.0001  # Convert to pips

        # Enforce minimum stop loss size (based on volatility)
        volatility = self._calculate_volatility()
        min_pip_diff = max(volatility / 0.0001 * self.volatility_factor, 10)
        pip_diff = max(pip_diff, min_pip_diff)

        if pip_diff == 0:  # Prevent division by zero
            return 0, 0, 0, 0

        # Calculate required units to risk exactly risk_amount
        units = (risk_amount / (pip_diff * 10)) * 100000

        # Calculate dollar value of position
        size = units * entry_price

        # Allow up to 50:1 leverage (standard in forex)
        max_leverage = 100
        max_size = self.balance * max_leverage

        if size > max_size:
            size = max_size
            units = size / entry_price

        return size, units, risk_amount, confidence_multiplier

    def _calculate_dynamic_stop(self, entry_price, direction):
        """Calculate dynamic stop loss based on volatility"""
        volatility = self._calculate_volatility()
        if direction == 'long':
            return entry_price - volatility * 2.0
        else:
            return entry_price + volatility * 2.0

    def _calculate_trailing_take_profit(self, entry_price, current_price, direction):
        """Calculate trailing take profit based on price movement"""
        if direction == 'long':
            # Move TP up as price increases
            price_move = current_price - entry_price
            return entry_price + price_move * (1 + self.trailing_tp_factor)
        else:
            # Move TP down as price decreases
            price_move = entry_price - current_price
            return entry_price - price_move * (1 + self.trailing_tp_factor)
    def _apply_trading_costs(self, price, direction, units):
        """Apply realistic trading costs"""
        # Slippage (random price impact)
        slippage = np.random.uniform(0, self.slippage_factor)
        adjusted_price = price + (slippage if direction == 'long' else -slippage)

        # Commission (per trade)
        commission_cost = abs(units) * adjusted_price * self.commission

        return adjusted_price, commission_cost

    def _apply_overnight_costs(self, position):
        """Apply swap rates for positions held overnight"""
        if pd.to_datetime(self.datetime_index[self.current_step]).date() > \
           pd.to_datetime(position['entry_time']).date():
            swap_cost = position['units'] * position['entry_price'] * self.swap_rate
            self.balance -= swap_cost
            return swap_cost
        return 0
    def _calculate_regime(self):
      """
      Determines the market regime (trend) using a 200-period EMA on the 4h chart.
      This acts as a master filter to prevent trading against the dominant trend.
      """
      try:
          # Access the raw 4-hour data needed for the calculation
          close_prices_4h = self.raw_data['4h'][:self.current_step + 1, 3]

          # FIX: Ensure data is float64 for TA-Lib
          close_prices_4h = close_prices_4h.astype(np.float64)

          # Ensure there is enough data to calculate a 200-period EMA
          if len(close_prices_4h) < 200:
              return "ranging" # Not enough data, assume ranging market

          # Calculate the 200 EMA on all available historical data up to the current step
          ema_200 = talib.EMA(close_prices_4h, timeperiod=200)

          # Get the most recent close price and the most recent valid EMA value
          last_close = close_prices_4h[-1]
          last_ema = ema_200[-1]

          # Determine the regime
          if last_close > last_ema:
              return "bullish"
          else:
              return "bearish"

      except Exception as e:
          # If any error occurs (e.g., not enough data), default to a safe state
          print(f"Warning: Could not calculate regime. Defaulting to 'ranging'. Error: {e}")
          return "ranging"
    def _check_breakeven(self, current_price, position):
        """Move stop loss to breakeven when target RRR is reached"""
        if position['breakeven_activated']:
            return position['stop_loss']

        entry = position['entry_price']
        stop = position['stop_loss']
        initial_risk = abs(entry - stop)

        if position['type'] == 'long':
            profit = current_price - entry
            if profit >= initial_risk * self.breakeven_at_rrr:
                position['stop_loss'] = entry + self.spread  # Move to breakeven plus spread
                position['breakeven_activated'] = True
                if self.verbose:
                    print(f"🔒 Breakeven activated at {position['stop_loss']:.5f}")
        return position['stop_loss']

    def _check_trade_duration(self, entry_time, current_time):
        """Check if trade has exceeded maximum duration"""
        entry_dt = pd.to_datetime(entry_time)
        current_dt = pd.to_datetime(current_time)
        duration = (current_dt - entry_dt).total_seconds() / 3600
        return duration >= self.max_trade_duration
    def _calculate_reward(self, trade_details):
        """Enhanced reward function with multiple components"""
        pnl = trade_details['pnl']
        risk_amount = trade_details['risk_amount']
        duration = trade_details['duration_hours']
        max_dd = trade_details['max_dd_during_trade']
        confidence = trade_details['confidence']

        # Base reward (risk-adjusted return)
        base_reward = pnl / (risk_amount + 1e-6)  # Avoid division by zero

        # Time efficiency factor (penalize long trades)
        time_factor = 1.0 - min(duration / 24.0, 0.5)  # Max 50% penalty

        # Drawdown penalty (scaled to risk amount)
        dd_penalty = -0.5 * (max_dd / (risk_amount + 1e-6))

        # Win/loss streak adjustment
        streak_bonus = 1.0
        if pnl > 0:
            self.win_streak += 1
            self.consecutive_losses = 0
            streak_bonus += 0.1 * min(self.win_streak, 5)  # Max 50% bonus
        else:
            self.consecutive_losses += 1
            self.win_streak = 0
            streak_bonus -= 0.2 * min(self.consecutive_losses, 3)  # Max 60% penalty

        # Confidence bonus (only for winning trades)
        confidence_bonus = 1.0
        if pnl > 0:
            confidence_bonus += (confidence - 0.5) * 2.0

        # Combine components
        reward = (base_reward * time_factor * confidence_bonus * streak_bonus) + 2*dd_penalty

        # Scale reward to be comparable to PnL
        return reward * 100  # Scaled to be in similar range as dollar values

    def _update_drawdown(self):
        """Track maximum drawdown"""
        self.peak_balance = max(self.peak_balance, self.balance)
        current_drawdown = (self.peak_balance - self.balance) / self.peak_balance
        self.max_drawdown = max(self.max_drawdown, current_drawdown)
        return current_drawdown

   # You would add this new helper method inside your environment class
    def _close_position(self, exit_price, exit_reason, current_datetime):
        """
        Helper method to close the current position and handle all bookkeeping.
        This avoids code duplication.
        """
        # REFACTORED: Centralized closing logic

        # Calculate PnL based on position type
        if self.position['type'] == 'long':
            pnl = (exit_price - self.position['entry_price']) * self.position['units']
        else: # Short position
            pnl = (self.position['entry_price'] - exit_price) * self.position['units']

        # Record trade details
        entry_time = pd.to_datetime(self.position['entry_time'])
        exit_time = pd.to_datetime(current_datetime)
        duration = (exit_time - entry_time).total_seconds() / 3600

        trade_details = {
            'trade_id': self.position['trade_id'],
            'entry_time': self.position['entry_time'],
            'exit_time': current_datetime,
            'duration_hours': duration,
            'direction': self.position['type'],
            'entry_price': self.position['entry_price'],
            'exit_price': exit_price,
            'exit_reason': exit_reason,
            'units': self.position['units'],
            'pnl': pnl,
            'risk_amount': self.position['risk_amount'],
            'confidence': self.position['confidence'],
            'entropy': self.position['entropy'],
            'max_dd_during_trade': self.position['max_dd_during_trade'],
            'stop_loss_pips': self.position['stop_loss_pips'],
            'take_profit_pips': self.position['take_profit_pips'],
            'rrr': self.position['rrr'],
            'volatility': self.position['volatility']
        }

        # Calculate sophisticated reward
        reward = self._calculate_reward(trade_details)
        trade_details['reward'] = reward

        # Update balance and clear position
        self.balance += pnl
        self.position = None
        self.trade_history.append(trade_details)

        # Apply trade cooldown
        self.trade_cooldown = 3 # 3 steps cooldown

        if self.verbose:
            print(f"💰 Trade closed ({trade_details['direction']}) | PnL: ${pnl:.2f} | Reward: {reward:.4f} | Reason: {exit_reason}")

        return reward, trade_details


    def step(self, action, confidence=0.5, entropy=0.5):
        """Execute one step in the environment with confidence and entropy"""
        current_datetime = pd.to_datetime(self.datetime_index[self.current_step], errors='coerce')
        if pd.isna(current_datetime):
            raise ValueError(f"Invalid datetime at step {self.current_step}")
        # --- NEW: Regime Filter Implementation ---
        # 1. Determine the long-term market regime
        market_regime = self._calculate_regime()

        # 2. Apply the filter to the agent's proposed action
        if market_regime == "bullish" and action == 2: # It's a strong uptrend
            action = 0  # Block short trades
        elif market_regime == "bearish" and action == 1: # It's a strong downtrend
            action = 0  # Block long trades
        current_raw = self.raw_data[self.base_tf][self.current_step]
        current_close = current_raw[self.target_close_index]
        ask_price = current_close + self.spread / 2
        bid_price = current_close - self.spread / 2

        self.market_regime = self._detect_market_regime()

        reward = 0
        trade_details = None

        # Trade cooldown and frequency management
        if self.trade_cooldown > 0:
            self.trade_cooldown -= 1
            action = 0  # Skip trades during cooldown

        # Daily trade limit
        current_date = current_datetime.strftime('%Y-%m-%d')
        daily_trades = sum(
            1 for t in self.trade_history
            if pd.to_datetime(t['entry_time']).strftime('%Y-%m-%d') == current_date
        )
        if daily_trades >= self.max_daily_trades:
            action = 0  # Block trading

        # === UPDATE OPEN POSITION (TRAILING STOPS, ETC.) ===
        if self.position:
            if self.position['type'] == 'long':
                if bid_price > self.position['highest_bid']:
                    self.position['highest_bid'] = bid_price

                    new_trailing_stop = self.position['highest_bid'] - (self.position['stop_loss_pips'] * 0.0001)
                    if new_trailing_stop > self.position['stop_loss']:
                        self.position['stop_loss'] = new_trailing_stop

                self.position['stop_loss'] = self._check_breakeven(bid_price, self.position)

            elif self.position['type'] == 'short':
                if ask_price < self.position['lowest_ask']:
                    self.position['lowest_ask'] = ask_price

                    new_trailing_stop = self.position['lowest_ask'] + (self.position['stop_loss_pips'] * 0.0001)
                    if new_trailing_stop < self.position['stop_loss']:
                        self.position['stop_loss'] = new_trailing_stop

                self.position['stop_loss'] = self._check_breakeven(ask_price, self.position)

        # === CHECK FOR POSITION EXIT (SL/TP/DURATION) ===
        if self.position:
            exit_reason = None
            exit_price = None

            if self.position['type'] == 'long':
                if bid_price >= self.position['take_profit']:
                    exit_price = self.position['take_profit']
                    exit_reason = 'take_profit'
                elif bid_price <= self.position['stop_loss']:
                    exit_price = self.position['stop_loss']
                    exit_reason = 'stop_loss'

            elif self.position['type'] == 'short':
                if ask_price <= self.position['take_profit']:
                    exit_price = self.position['take_profit']
                    exit_reason = 'take_profit'
                elif ask_price >= self.position['stop_loss']:
                    exit_price = self.position['stop_loss']
                    exit_reason = 'stop_loss'

            if not exit_reason and self._check_trade_duration(self.position['entry_time'], current_datetime):
                exit_price = bid_price if self.position['type'] == 'long' else ask_price
                exit_reason = 'max_duration'

            if exit_reason:
                reward, trade_details = self._close_position(exit_price, exit_reason, current_datetime)

        # === EXECUTE ACTION (OPEN POSITION) ===
        if self.position is None:
            if action == 1:  # Buy
                entry_price = ask_price
                stop_loss_price = self._calculate_dynamic_stop(entry_price, 'long')
                stop_loss_pips = (entry_price - stop_loss_price) / 0.0001

                if stop_loss_pips > 0:
                    dynamic_rrr = self._calculate_dynamic_rrr(confidence, self.market_regime)
                    take_profit_price = entry_price + (entry_price - stop_loss_price) * dynamic_rrr
                    rrr = (take_profit_price - entry_price) / (entry_price - stop_loss_price)

                    # FIX: Calculate and add missing 'take_profit_pips'
                    take_profit_pips = (take_profit_price - entry_price) / 0.0001

                    if rrr >= self.min_rrr:
                        _, units, risk_amount, _ = self._calculate_position_size(entry_price, stop_loss_price, confidence, entropy)
                        if units > 0:
                            self.position = {
                                'type': 'long',
                                'entry_price': entry_price,
                                'entry_time': current_datetime,
                                'units': units,
                                'stop_loss': stop_loss_price,
                                'take_profit': take_profit_price,
                                'stop_loss_pips': stop_loss_pips,
                                'take_profit_pips': take_profit_pips, # <-- FIX
                                'rrr': rrr,
                                'risk_amount': risk_amount,
                                'confidence': confidence,
                                'entropy': entropy,
                                'highest_bid': bid_price,
                                'lowest_ask': ask_price,
                                'max_dd_during_trade': 0,
                                'trade_id': self.trade_counter,
                                'volatility': self._calculate_volatility(),
                                'breakeven_activated': False # <-- FIX
                            }
                            self.trade_counter += 1
                            if self.verbose: print(f"🟢 BUY | Entry: {entry_price:.5f} | SL: {stop_loss_price:.5f} | TP: {take_profit_price:.5f} | RRR: {rrr:.2f}")

            elif action == 2:  # Sell (Short)
                entry_price = bid_price
                stop_loss_price = self._calculate_dynamic_stop(entry_price, 'short')
                stop_loss_pips = (stop_loss_price - entry_price) / 0.0001

                if stop_loss_pips > 0:
                    dynamic_rrr = self._calculate_dynamic_rrr(confidence, self.market_regime)
                    take_profit_price = entry_price - (stop_loss_price - entry_price) * dynamic_rrr
                    rrr = (entry_price - take_profit_price) / (stop_loss_price - entry_price)

                    # FIX: Calculate and add missing 'take_profit_pips'
                    take_profit_pips = (entry_price - take_profit_price) / 0.0001

                    if rrr >= self.min_rrr:
                        _, units, risk_amount, _ = self._calculate_position_size(entry_price, stop_loss_price, confidence, entropy)
                        if units > 0:
                            self.position = {
                                'type': 'short',
                                'entry_price': entry_price,
                                'entry_time': current_datetime,
                                'units': units,
                                'stop_loss': stop_loss_price,
                                'take_profit': take_profit_price,
                                'stop_loss_pips': stop_loss_pips,
                                'take_profit_pips': take_profit_pips, # <-- FIX
                                'rrr': rrr,
                                'risk_amount': risk_amount,
                                'confidence': confidence,
                                'entropy': entropy,
                                'highest_bid': bid_price,
                                'lowest_ask': ask_price,
                                'max_dd_during_trade': 0,
                                'trade_id': self.trade_counter,
                                'volatility': self._calculate_volatility(),
                                'breakeven_activated': False # <-- FIX
                            }
                            self.trade_counter += 1
                            if self.verbose: print(f"🔴 SELL (SHORT) | Entry: {entry_price:.5f} | SL: {stop_loss_price:.5f} | TP: {take_profit_price:.5f} | RRR: {rrr:.2f}")

        # === UPDATE EQUITY AND DRAWDOWN ===
        if self.position:
            if self.position['type'] == 'long':
                open_pnl = (bid_price - self.position['entry_price']) * self.position['units']
            else:
                open_pnl = (self.position['entry_price'] - ask_price) * self.position['units']
            self.equity = self.balance + open_pnl
        else:
            self.equity = self.balance

        self._update_drawdown()

        # === FINALIZE AND RETURN ===
        self.equity_curve.append(self.equity)
        self.current_step += 1
        done = self.current_step >= self.max_steps

        info = {
            'balance': self.balance,
            'equity': self.equity,
            'position': self.position,
            'trade_closed': trade_details is not None,
            'trade_details': trade_details,
        }

        next_state = self._get_norm_state() if not done else None

        return next_state, reward, done, info