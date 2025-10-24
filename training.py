
import os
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
from ForexTradingEnvironment import ForexTradingEnvironment
from transformer import ForexMultiTimeframeDataset
from overfitdetector import OverfitDetector
from transformer import HybridForexModel
from ForexTradingEnvironment import ForexTradingEnvironment
from ppoagent import train_hybrid_model,create_test_split
from ppoagent import PPOAgent
if __name__ == "__main__":
    # Configuration
    RAW_MAIN_PATH = "/Users/aryanmaurya/Desktop/DEEP_learinig_trading_bot/JPY_multi_tf_rawx.csv"
    NORM_MAIN_PATH = "/Users/aryanmaurya/Desktop/DEEP_learinig_trading_bot/JPY_multi_tf_normalizedx.csv"
    MODEL_PATH = "/Users/aryanmaurya/Desktop/DEEP_learinig_trading_bot/hybridmodels/model_1"
    LOG_DIR = "DEEP_learinig_trading_bot/logs"
    CHECKPOINT_PATH = None

    # Step 0: Create train/test split
    print("✂️ Creating train/test split...")
    raw_train, norm_train, raw_test, norm_test = create_test_split(
        RAW_MAIN_PATH, NORM_MAIN_PATH, test_size=0.3
    )

    # Step 1: Train or load hybrid model
    if not os.path.exists(MODEL_PATH):
        print("🚂 Training hybrid model with overfit detection...")
        hybrid_model = train_hybrid_model("GBPUSD_train_normalized.csv", MODEL_PATH)
    else:
        print("💾 Loading pretrained hybrid model...",MODEL_PATH)
        dataset = ForexMultiTimeframeDataset("GBPUSD_train_normalized.csv")
        input_dims_per_tf = {tf: dataset.x[0][tf].shape[1] for tf in dataset.timeframes}

        print(f"Input dimensions: {input_dims_per_tf}")

        hybrid_model = HybridForexModel(input_dims_per_tf, dropout_rate=0.3)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        hybrid_model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        hybrid_model.eval()

    # Step 2: Set up trading environment (USE TRAINING DATA ONLY)
    print("🏟️ Creating trading environment...")
    env = ForexTradingEnvironment(
        raw_csv_path="GBPUSD_train.csv",  # Training data
        norm_csv_path="GBPUSD_train_normalized.csv",  # Training data
        seq_len=48,
        initial_balance=10000,
        spread=0.0002,
        base_risk_per_trade=0.01,
        volatility_factor=0.7,
        confidence_threshold=0.65,
        min_rrr=2.0,
        max_rrr=7.0,
        trailing_tp_factor=0.3,
        breakeven_at_rrr=1.5,
        max_trade_duration=48,
        verbose=False
    )

    # Step 3: Create and train PPO agent
    print("🤖 Initializing PPO agent with entropy head...")
    agent = PPOAgent(env, MODEL_PATH, LOG_DIR)

    print("🚀 Starting PPO training with overfit prevention...")
    print(f"📂 Logging to: {os.path.abspath(LOG_DIR)}")
    metrics_history = agent.train(num_episodes=100, checkpoint_path=CHECKPOINT_PATH)
    print( "="*60)

    final_balance = metrics_history[-1]["final_balance"]
    net_profit = final_balance - env.initial_balance
    print("\n" + "="*60)
    print("✅ Training Complete!")
    print("="*60)
    print(f"💰 Final Balance: ${final_balance:.2f}")
    print(f"📈 Net Profit: ${net_profit:.2f} ({net_profit/env.initial_balance:.2%})")
    print(f"🏆 Best Episode: {max(m['net_profit'] for m in metrics_history):.2f}")
    print(f"📂 Results saved to: {os.path.abspath(LOG_DIR)}")
    print("="*60)