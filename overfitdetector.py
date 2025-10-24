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

class OverfitDetector:
    def __init__(self, log_dir="overfit_checks", max_performance_drop=0.3):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.max_performance_drop = max_performance_drop
        self.reset()

    def reset(self):
        self.train_losses = []
        self.val_losses = []
        self.train_accs = []
        self.val_accs = []
        self.entropies = []
        self.regime_metrics = defaultdict(lambda: {
            'win_rate': [], 'profit_factor': [], 'sharpe': []
        })

    def record_hybrid_metrics(self, epoch, train_loss, val_loss, train_acc, val_acc):
        self.train_losses.append(train_loss)
        self.val_losses.append(val_loss)
        self.train_accs.append(train_acc)
        self.val_accs.append(val_acc)

        # Plot loss and accuracy
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.plot(self.train_losses, label='Train')
        plt.plot(self.val_losses, label='Validation')
        plt.title(f'Epoch {epoch} Loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)

        plt.subplot(1, 2, 2)
        plt.plot(self.train_accs, label='Train')
        plt.plot(self.val_accs, label='Validation')
        plt.title(f'Epoch {epoch} Accuracy')
        plt.xlabel('Epochs')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.grid(True)

        plt.savefig(os.path.join(self.log_dir, f"hybrid_training_epoch_{epoch}.png"))
        plt.close()

        # Detect divergence
        if len(self.val_losses) > 5:
            last_val = np.array(self.val_losses[-5:])
            last_train = np.array(self.train_losses[-5:])
            if np.mean(last_val) > np.mean(last_train) * 1.2:
                print(f"⚠️ OVERFIT ALERT: Validation loss ({np.mean(last_val):.4f}) "
                      f"is 20% higher than training loss ({np.mean(last_train):.4f})")
                return True
        return False

    def record_entropy(self, entropy):
        self.entropies.append(entropy)

    def plot_entropy_trend(self, episode):
        if len(self.entropies) < 10:
            return

        plt.figure(figsize=(10, 5))
        plt.plot(self.entropies)
        plt.title(f"Policy Entropy Trend (Episode {episode})")
        plt.xlabel("Update Step")
        plt.ylabel("Entropy")
        plt.grid(True)
        plt.savefig(os.path.join(self.log_dir, f"entropy_ep_{episode}.png"))
        plt.close()

        # Check for policy collapse
        if np.mean(self.entropies[-20:]) < 0.02:
            print(f"⚠️ POLICY COLLAPSE: Entropy dropped to {np.mean(self.entropies[-20:]):.4f}")

    def record_regime_metrics(self, regime, metrics):
        self.regime_metrics[regime]['win_rate'].append(metrics['win_rate'])
        self.regime_metrics[regime]['profit_factor'].append(metrics['profit_factor'])
        self.regime_metrics[regime]['sharpe'].append(metrics['sharpe_ratio'])

    def plot_regime_performance(self, episode):
        plt.figure(figsize=(15, 10))
        regimes = sorted(self.regime_metrics.keys())
        metrics = ['win_rate', 'profit_factor', 'sharpe']

        for i, metric in enumerate(metrics):
            plt.subplot(3, 1, i+1)
            for regime in regimes:
                values = self.regime_metrics[regime][metric]
                plt.plot(values, label=f"Regime {regime}")
            plt.title(f"{metric.capitalize()} by Market Regime")
            plt.xlabel("Episode")
            plt.ylabel(metric.capitalize())
            plt.legend()
            plt.grid(True)

        plt.tight_layout()
        plt.savefig(os.path.join(self.log_dir, f"regime_metrics_ep_{episode}.png"))
        plt.close()

        # Check for regime overfitting
        for regime in regimes:
            regime_vals = np.array(self.regime_metrics[regime]['win_rate'][-10:])
            other_vals = []
            for r in regimes:
                if r != regime:
                    other_vals.extend(self.regime_metrics[r]['win_rate'][-10:])

            if len(other_vals) > 5 and len(regime_vals) > 5:
                t_stat, p_val = stats.ttest_ind(regime_vals, other_vals)
                if p_val < 0.05 and np.mean(regime_vals) > np.mean(other_vals) * 1.5:
                    print(f"⚠️ REGIME OVERFIT: Regime {regime} performance is "
                          f"significantly better ({np.mean(regime_vals):.2%}) "
                          f"than other regimes ({np.mean(other_vals):.2%})")

    def robustness_check(self, model, test_loader, noise_level=0.05):
        """Test model robustness by adding noise to inputs"""
        device = next(model.parameters()).device
        model.eval()
        clean_acc, noisy_acc = 0, 0
        total = 0

        with torch.no_grad():
            for x_dict, (y_dir, y_reg) in test_loader:
                # Clean accuracy
                x_dict_clean = {tf: x.to(device) for tf, x in x_dict.items()}
                pred_dir, pred_reg, _ = model(x_dict_clean)
                clean_acc += ((pred_dir.argmax(1)) == y_dir.to(device)).sum().item()

                # Noisy accuracy
                x_dict_noisy = {}
                for tf, x in x_dict.items():
                    noise = torch.randn_like(x) * noise_level
                    x_dict_noisy[tf] = (x.to(device) + noise.to(device))
                pred_dir, pred_reg, _ = model(x_dict_noisy)
                noisy_acc += ((pred_dir.argmax(1)) == y_dir.to(device)).sum().item()

                total += y_dir.size(0)

        clean_acc /= total
        noisy_acc /= total
        diff = clean_acc - noisy_acc

        print(f"🧪 Robustness Check: Clean Acc: {clean_acc:.2%} | "
              f"Noisy Acc: {noisy_acc:.2%} | Drop: {diff:.2%}")

        if diff > 0.15:
            print(f"⚠️ ROBUSTNESS ALERT: Performance dropped {diff:.2%} with noise")
            return False
        return True

    def check_train_test_discrepancy(self, train_metrics, test_metrics):
        """Check for significant performance drop using robust, compounding-invariant metrics"""
        discrepancies = {}
        significant_drop = False

        # 1. Risk-adjusted returns (Sharpe ratio drop)
        sharpe_drop = train_metrics['sharpe_ratio'] - test_metrics['sharpe_ratio']
        discrepancies['sharpe_drop'] = sharpe_drop

        # 2. Win rate consistency
        win_rate_drop = train_metrics['win_rate'] - test_metrics['win_rate']
        discrepancies['win_rate_drop'] = win_rate_drop

        # 3. Profit efficiency (Profit factor drop)
        profit_factor_drop = train_metrics['profit_factor'] - test_metrics['profit_factor']
        discrepancies['profit_factor_drop'] = profit_factor_drop

        # 4. Trade quality index - new compounding-invariant metric
        train_tqi = self.calculate_trade_quality_index(train_metrics)
        test_tqi = self.calculate_trade_quality_index(test_metrics)
        tqi_drop = train_tqi - test_tqi
        discrepancies['tqi_drop'] = tqi_drop

        # Check if any drop exceeds threshold
        # Check if any drop exceeds threshold
        if (abs(sharpe_drop) > 0.3 or
            abs(win_rate_drop) > 0.15 or
            abs(profit_factor_drop) > 0.5 or
            abs(tqi_drop) > 0.25):
            significant_drop = True

        return discrepancies, significant_drop



    def calculate_trade_quality_index(self, metrics):
        """
        Compute Trade Quality Index (TQI) - a compounding-invariant metric
        that evaluates strategy quality independent of position sizing
        """
        win_quality = metrics['avg_profit'] / abs(metrics['avg_loss']) if metrics['avg_loss'] != 0 else 1
        risk_efficiency = 1 - metrics['max_drawdown']
        consistency = metrics['win_rate']

        # Geometric mean of components
        tqi = (win_quality * risk_efficiency * consistency) ** (1/3)
        return tqi






