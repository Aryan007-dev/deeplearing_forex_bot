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

# Replace your current SAFE_COLUMNS list with this one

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
# ============================================
# 📦 Dataset with Regime Labels
# ============================================
# Modified ForexMultiTimeframeDataset class
class ForexMultiTimeframeDataset(Dataset):
    def __init__(self, csv_path, seq_len=48, forecast_horizon=4, threshold=0.00005):
        df = pd.read_csv(csv_path, index_col=0)

        # Filter to only safe columns
        df = df[[col for col in SAFE_COLUMNS if col in df.columns]]


        self.timeframes = ['15min','1h','4h']
        self.tf_columns = {tf: [col for col in df.columns if col.endswith(f"_{tf}")] for tf in self.timeframes}
        self.data = {tf: df[self.tf_columns[tf]].values.astype(np.float32) for tf in self.timeframes}
        # --- FIX: Find the close index dynamically ---
        self.base_tf = self.timeframes[0]
        try:
            # Find the column name for the base timeframe's close price
            close_col_name = f"close_{self.base_tf}"
            self.target_close_index = self.tf_columns[self.base_tf].index(close_col_name)
        except ValueError:
            # Handle case where the close column isn't found
            raise ValueError(f"'{close_col_name}' not found in the provided CSV columns.")
        # Rest of the initialization remains the same...
        self.seq_len = seq_len
        self.forecast_horizon = forecast_horizon
        self.threshold = threshold
        self.base_tf = self.timeframes[0]
        self.target_close_index = 0
        self.datetime_index = df.index

        self.x, self.y_dir, self.y_reg = [], [], []
        num_samples = len(df) - seq_len - forecast_horizon

        for i in range(num_samples):
            sample = {tf: self.data[tf][i:i+seq_len] for tf in self.timeframes}
            self.x.append(sample)

            # Price direction label
            close_now = self.data[self.base_tf][i+seq_len-1][self.target_close_index]
            close_future = self.data[self.base_tf][i+seq_len+forecast_horizon-1][self.target_close_index]
            delta = close_future - close_now

            if delta > self.threshold:
                y_dir = 2  # UP
            elif delta < -self.threshold:
                y_dir = 0  # DOWN
            else:
                y_dir = 1  # FLAT
            self.y_dir.append(y_dir)

            # Market regime label (0: Range, 1: Uptrend, 2: Downtrend)
            closes = self.data[self.base_tf][i:i+seq_len, self.target_close_index]
            x = np.arange(len(closes))
            slope, _ = np.polyfit(x, closes, 1)
            volatility = np.std(closes[-20:])/np.mean(closes[-20:])

            if abs(slope) > 0.0005 and volatility > 0.0002:
                y_reg = 1 if slope > 0 else 2
            else:
                y_reg = 0
            self.y_reg.append(y_reg)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        x_dict = {tf: torch.tensor(self.x[idx][tf]) for tf in self.timeframes}
        return x_dict, (torch.tensor(self.y_dir[idx], dtype=torch.long),
                        torch.tensor(self.y_reg[idx], dtype=torch.long))

# ============================================
# 🧠 Enhanced Hybrid Model with Regularization
# ============================================
# ============================================
# 🧠 Enhanced Hybrid Model with Regularization
# ============================================
class PriceLSTMEncoder(nn.Module):
    def __init__(self, input_dim, hidden_size=128, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        lstm_out = self.layer_norm(lstm_out[:, -1, :])
        return self.dropout(lstm_out)

class TimeframeTransformerEncoder(nn.Module):
    def __init__(self, input_dim, d_model=64, nhead=4, num_layers=2, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.register_buffer('pos_embedding', self._init_positional_embeddings(48, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)

    def _init_positional_embeddings(self, max_len, d_model):
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)

    def forward(self, x):
        x = self.input_proj(x)
        seq_len = x.size(1)
        x = x + self.pos_embedding[:, :seq_len]
        x = self.transformer(x)[:, -1]
        return self.dropout(x)

class HybridForexModel(nn.Module):
    def __init__(self, input_dims_per_tf, lstm_hidden=128, trans_hidden=64,
                 fusion_dim=128, action_size=3, dropout_rate=0.3):
        super().__init__()
        self.timeframes = list(input_dims_per_tf.keys())
        self.price_encoder = PriceLSTMEncoder(
            input_dim=input_dims_per_tf[self.timeframes[0]],
            hidden_size=lstm_hidden,
            dropout=dropout_rate
        )
        self.tf_encoders = nn.ModuleDict({
            tf: TimeframeTransformerEncoder(
                input_dim=input_dims_per_tf[tf],
                d_model=trans_hidden,
                dropout=dropout_rate
            ) for tf in self.timeframes[1:]
        })
        self.fusion_attention = nn.MultiheadAttention(
            embed_dim=lstm_hidden + trans_hidden * (len(self.timeframes)-1),
            num_heads=4,
            batch_first=True,
            dropout=dropout_rate
        )
        self.fusion_norm = nn.LayerNorm(lstm_hidden + trans_hidden * (len(self.timeframes)-1))
        self.dropout = nn.Dropout(dropout_rate)

        self.direction_head = nn.Sequential(
            nn.Linear(lstm_hidden + trans_hidden * (len(self.timeframes)-1), fusion_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(fusion_dim, 3)
        )
        self.regime_head = nn.Sequential(
            nn.Linear(lstm_hidden + trans_hidden * (len(self.timeframes)-1), fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(fusion_dim, 3)
        )
        self.output_dim = lstm_hidden + trans_hidden * (len(self.timeframes)-1)

    def forward(self, x_dict):
        base_features = self.price_encoder(x_dict[self.timeframes[0]])
        tf_features = [base_features]
        for tf in self.timeframes[1:]:
            tf_features.append(self.tf_encoders[tf](x_dict[tf]))
        all_features = torch.cat(tf_features, dim=-1)
        attn_output, _ = self.fusion_attention(all_features.unsqueeze(1),
                                            all_features.unsqueeze(1),
                                            all_features.unsqueeze(1))
        fused_features = self.fusion_norm(attn_output.squeeze(1))
        fused_features = self.dropout(fused_features)
        return (self.direction_head(fused_features),
                self.regime_head(fused_features),
                fused_features)