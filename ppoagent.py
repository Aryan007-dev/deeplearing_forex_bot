# ============================================
#  PPO Agent with Entropy Awareness
# ============================================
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
# ============================================
# 🤖 Enhanced PPO Network with Entropy Head
# ============================================
class PPONetwork(nn.Module):
    def __init__(self, input_dim, action_size=3):
        super().__init__()
        self.shared_layers = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU()
        )
        self.actor = nn.Linear(128, action_size)
        self.critic = nn.Linear(128, 1)

        # Entropy head to estimate policy uncertainty
        self.entropy_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()  # Output between 0-1
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        features = self.shared_layers(x)
        action_logits = self.actor(features)
        action_probs = torch.softmax(action_logits, dim=-1)
        state_value = self.critic(features)
        entropy_estimate = self.entropy_head(features)
        return action_probs, state_value, entropy_estimate

class PPOMemory:
    def __init__(self, batch_size):
        self.batch_size = batch_size
        self.clear()

    def store(self, state_features, action, logprob, reward, done, entropy):
        self.state_features.append(state_features)
        self.actions.append(action)
        self.logprobs.append(logprob)
        self.rewards.append(reward)
        self.is_terminals.append(done)
        self.entropies.append(entropy)

    def clear(self):
        self.state_features = []
        self.actions = []
        self.logprobs = []
        self.rewards = []
        self.is_terminals = []
        self.entropies = []

    def sample(self):
        n = len(self.state_features)
        indices = np.random.permutation(n)
        return [(
            torch.stack([self.state_features[i] for i in indices[k:k+self.batch_size]]),
            torch.LongTensor([self.actions[i] for i in indices[k:k+self.batch_size]]),
            torch.FloatTensor([self.logprobs[i] for i in indices[k:k+self.batch_size]]),
            torch.FloatTensor([self.rewards[i] for i in indices[k:k+self.batch_size]]),
            torch.FloatTensor([[d, e] for d, e in zip(
                [self.is_terminals[i] for i in indices[k:k+self.batch_size]],
                [self.entropies[i] for i in indices[k:k+self.batch_size]]
            )])
        ) for k in range(0, n, self.batch_size)]

class PPOAgent:
    def __init__(self, env, model_path=None, log_dir="trading_logs"):
        self.env = env
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(os.path.join(log_dir, "trades"), exist_ok=True)
        os.makedirs(os.path.join(log_dir, "steps"), exist_ok=True)
        os.makedirs(os.path.join(log_dir, "metrics"), exist_ok=True)
        os.makedirs(os.path.join(log_dir, "equity_curves"), exist_ok=True)
        os.makedirs(os.path.join(log_dir, "checkpoints"), exist_ok=True)

        self.hybrid_model = self._create_hybrid_model()
        self.hybrid_model.to(self.device)

        if model_path and os.path.exists(model_path):
            self.hybrid_model.load_state_dict(torch.load(model_path, map_location=self.device))
            print("💾 Loaded pretrained hybrid model")

        for param in self.hybrid_model.parameters():
            param.requires_grad = False

        self.ppo_net = PPONetwork(
            input_dim=self.hybrid_model.output_dim,
            action_size=3
        ).to(self.device)

        self.memory = PPOMemory(batch_size=64)
        self.optimizer = optim.Adam(self.ppo_net.parameters(), lr=0.0003)
        self.gamma = 0.99
        self.eps_clip = 0.2
        self.K_epochs = 1
        self.gae_lambda = 0.95
        self.entropy_coef = 0.3

        # Real-time monitoring variables
        self.current_episode = 0
        self.metrics_history = []
        self.last_save_time = time.time()
        self.save_interval = 60  # Save every 60 seconds

        # Overfit detection
        self.overfit_detector = OverfitDetector(os.path.join(log_dir, "overfit_checks"))

    def _create_hybrid_model(self):
        dummy_dataset = ForexMultiTimeframeDataset("GBPUSD_train_normalized.csv", seq_len=48)
        input_dims_per_tf = {tf: dummy_dataset.x[0][tf].shape[1] for tf in dummy_dataset.timeframes}
        print(f"Using input dimensions: {input_dims_per_tf}")
        return HybridForexModel(input_dims_per_tf, dropout_rate=0.3)

    def _create_test_environment(self):
        """Create environment with unseen test data"""
        return ForexTradingEnvironment(
            raw_csv_path="GBPUSD_test.csv",
            norm_csv_path="GBPUSD_test_normalized.csv",
            seq_len=self.env.seq_len,
            initial_balance=self.env.initial_balance,
            spread=self.env.spread,
            base_risk_per_trade=0.005,  # Reduced risk for test
            max_daily_trades=6  # Stricter trade limit
        )

    def _create_test_loader(self):
        """Create dataloader for test data"""
        test_dataset = ForexMultiTimeframeDataset("GBPUSD_test_normalized.csv")
        test_dataset = ForexMultiTimeframeDataset()
        return DataLoader(test_dataset, batch_size=32, collate_fn=custom_collate)

    def save_checkpoint(self, ep):
        """Save training state for resuming later"""
        checkpoint = {
            'episode': ep,
            'ppo_net_state_dict': self.ppo_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics_history': self.metrics_history,
            'hybrid_model_state_dict': self.hybrid_model.state_dict(),
            'memory': {
                'state_features': self.memory.state_features,
                'actions': self.memory.actions,
                'logprobs': self.memory.logprobs,
                'rewards': self.memory.rewards,
                'is_terminals': self.memory.is_terminals,
                'entropies': self.memory.entropies
            }
        }
        checkpoint_path = os.path.join(self.log_dir, "checkpoints", f"checkpoint_ep_{ep}.pth")
        torch.save(checkpoint, checkpoint_path)
        print(f"💾 Saved checkpoint for episode {ep} at {checkpoint_path}")
        return checkpoint_path

    def load_checkpoint(self, checkpoint_path):
        """Load training state from checkpoint"""
        if not os.path.exists(checkpoint_path):
            print(f"⚠️ Checkpoint not found: {checkpoint_path}")
            return 0

        checkpoint = torch.load(checkpoint_path, map_location=self.device,weights_only=False)

        # Load model states
        self.ppo_net.load_state_dict(checkpoint['ppo_net_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.hybrid_model.load_state_dict(checkpoint['hybrid_model_state_dict'])

        # Load metrics history
        self.metrics_history = checkpoint['metrics_history']

        # Load memory
        mem = checkpoint['memory']
        self.memory.state_features = mem['state_features']
        self.memory.actions = mem['actions']
        self.memory.logprobs = mem['logprobs']
        self.memory.rewards = mem['rewards']
        self.memory.is_terminals = mem['is_terminals']
        self.memory.entropies = mem['entropies']

        start_ep = checkpoint['episode'] + 1  # Start from next episode
        print(f"🔁 Loaded checkpoint from {checkpoint_path}, resuming from episode {start_ep}")
        return start_ep

    def get_action(self, state):
        x_dict = {tf: torch.FloatTensor(state[tf]).unsqueeze(0).to(self.device)
                 for tf in state}

        with torch.no_grad():
            # Get direction and regime predictions
            direction_logits, regime_logits, state_features = self.hybrid_model(x_dict)

            # Calculate confidence from direction prediction
            direction_probs = torch.softmax(direction_logits, dim=-1)
            confidence = direction_probs.max(dim=-1).values.item()

            # Get PPO action with entropy estimate
            action_probs, value, entropy_estimate = self.ppo_net(state_features)

        dist = Categorical(action_probs)
        action = dist.sample()

        return (
            action.item(),
            dist.log_prob(action),
            value.item(),
            state_features,
            confidence,
            entropy_estimate.item()  # Return entropy estimate
        )

    def update(self):
        batches = self.memory.sample()
        entropy_values = []

        for batch in batches:
            state_features, old_actions, old_logprobs, rewards, dones_entropies = batch

            # Split dones and entropies
            dones = dones_entropies[:, 0]
            stored_entropies = dones_entropies[:, 1]

            state_features = state_features.to(self.device)
            old_actions = old_actions.to(self.device)
            old_logprobs = old_logprobs.to(self.device)
            rewards = rewards.to(self.device)
            dones = dones.to(self.device)
            stored_entropies = stored_entropies.to(self.device)

            # --- GAE (Generalized Advantage Estimation) Calculation ---
            with torch.no_grad():
                # Get the state-values (V) from the critic for the whole batch
                _, values, _ = self.ppo_net(state_features)
                values = values.squeeze()

            advantages = []
            last_advantage = 0
            last_value = 0
            # Iterate backwards through the batch to calculate advantages
            for i in reversed(range(len(rewards))):
                if dones[i]:
                    last_value = 0
                    last_advantage = 0

                # Calculate the TD-error (delta) for the current step
                delta = rewards[i] + self.gamma * last_value - values[i]

                # Calculate the advantage using the GAE formula
                # A(t) = delta(t) + gamma * lambda * A(t+1)
                advantage = delta + self.gamma * self.gae_lambda * last_advantage
                advantages.insert(0, advantage)

                # Update the values for the next iteration (moving backwards)
                last_value = values[i]
                last_advantage = advantage

            # Convert advantages list to a tensor
            advantages = torch.tensor(advantages, dtype=torch.float32).to(self.device)

            # The returns for the critic are the advantages plus the state-values
            returns = advantages + values.detach()

            # Normalize advantages (optional but highly recommended for stability)
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            # --- End of GAE Calculation ---

            for _ in range(self.K_epochs):
                # Get current predictions
                action_probs, values, current_entropy = self.ppo_net(state_features)
                dist = Categorical(action_probs)
                entropy = dist.entropy().mean()
                entropy_values.append(entropy.item())
                new_logprobs = dist.log_prob(old_actions)

                ratios = torch.exp(new_logprobs - old_logprobs)
                surr1 = ratios * advantages
                surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages

                actor_loss = -torch.min(surr1, surr2).mean()
                # Note: The critic loss now uses the GAE-based returns
                critic_loss = 0.5 * (returns - values.squeeze()).pow(2).mean()

                # Entropy consistency loss
                entropy_loss = F.mse_loss(current_entropy.squeeze(), stored_entropies)

                # Combine losses
                loss = actor_loss + critic_loss + entropy_loss - self.entropy_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.ppo_net.parameters(), 0.5)
                self.optimizer.step()



        self.memory.clear()
    def test_on_unseen_data(self, episode):
        """Evaluate agent on unseen test environment using robust metrics"""
        print(f"\n🧪 Testing on unseen data (Episode {episode})...")
        test_env = self._create_test_environment()
        test_agent = PPOAgent(test_env, log_dir=os.path.join(self.log_dir, "test_results"))
        test_agent.ppo_net.load_state_dict(self.ppo_net.state_dict())

        # Run one episode on test data
        state = test_agent.env.reset()
        done = False
        while not done:
            action, _, _, _, _, _ = test_agent.get_action(state)
            state, _, done, _ = test_agent.env.step(action, confidence=0.5, entropy=0.5)

        # Calculate normalized metrics for both environments
        train_metrics = self.calculate_normalized_metrics(
            self.env.equity_curve,
            self.env.trade_history
        )
        test_metrics = self.calculate_normalized_metrics(
            test_agent.env.equity_curve,
            test_agent.env.trade_history
        )

        # Enhanced discrepancy check with robust metrics
        discrepancies, significant_drop = self.overfit_detector.check_train_test_discrepancy(
            train_metrics, test_metrics
        )

        print("\n📊 Train vs Test Performance (Robust Metrics):")
        print("="*80)
        print(f"Sharpe Ratio   | Train: {train_metrics['sharpe_ratio']:.4f} | Test: {test_metrics['sharpe_ratio']:.4f} | Drop: {discrepancies['sharpe_drop']:.4f}")
        print(f"Win Rate       | Train: {train_metrics['win_rate']:.2%} | Test: {test_metrics['win_rate']:.2%} | Drop: {discrepancies['win_rate_drop']:.4f}")
        print(f"Profit Factor  | Train: {train_metrics['profit_factor']:.2f} | Test: {test_metrics['profit_factor']:.2f} | Drop: {discrepancies['profit_factor_drop']:.4f}")
        print(f"Trade Quality  | Train: {train_metrics['tqi']:.3f} | Test: {test_metrics['tqi']:.3f} | Drop: {discrepancies['tqi_drop']:.4f}")

        if significant_drop:
            print("⚠️ SIGNIFICANT OVERFITTING DETECTED!")
            self._apply_overfit_corrections()
        else:
            print("✅ Model generalizing well to unseen data")

        return test_metrics

    def calculate_normalized_metrics(self, equity_curve, trades):
        """Calculate compounding-invariant metrics"""
        if len(equity_curve) < 2:
            return {
                'sharpe_ratio': 0,
                'win_rate': 0,
                'profit_factor': 0,
                'tqi': 0
            }

        # Calculate returns
        returns = np.diff(equity_curve) / equity_curve[:-1]

        # Basic metrics
        winning_trades = [t for t in trades if t['pnl'] > 0]
        losing_trades = [t for t in trades if t['pnl'] < 0]
        win_rate = len(winning_trades) / len(trades) if trades else 0

        # Profit factor (handle division by zero)
        gross_profit = sum(t['pnl'] for t in winning_trades) if winning_trades else 0
        gross_loss = abs(sum(t['pnl'] for t in losing_trades)) if losing_trades else 1
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

        # Drawdown calculation
        peak = equity_curve[0]
        max_dd = 0
        for value in equity_curve:
            if value > peak:
                peak = value
            dd = (peak - value) / peak
            if dd > max_dd:
                max_dd = dd

        # Average profit/loss
        avg_profit = np.mean([t['pnl'] for t in winning_trades]) if winning_trades else 0
        avg_loss = np.mean([t['pnl'] for t in losing_trades]) if losing_trades else 0

        # Sharpe ratio
        sharpe = np.mean(returns) / (np.std(returns) + 1e-7) * np.sqrt(252)

        # Trade Quality Index (TQI)
        win_quality = avg_profit / abs(avg_loss) if avg_loss != 0 else 1
        risk_efficiency = 1 - max_dd
        tqi = (win_quality * risk_efficiency * win_rate) ** (1/3)

        return {
            'sharpe_ratio': sharpe,
            'win_rate': win_rate,
            'profit_factor': profit_factor,
            'tqi': tqi,
            'max_drawdown': max_dd,
            'avg_profit': avg_profit,
            'avg_loss': avg_loss
        }

    def _apply_overfit_corrections(self):
        """Apply corrections when overfitting is detected"""
        print("🛠️ Applying overfit corrections:")

        # 1. Increase model regularization
        for module in self.hybrid_model.modules():
            if isinstance(module, nn.Dropout):
                new_p = min(module.p + 0.05, 0.6)  # Max 60% dropout
                module.p = new_p
                print(f"  - Increased dropout to {new_p:.2f}")

        # Add Gaussian noise to inputs
        self.env.add_input_noise = True
        print("  - Added Gaussian noise to environment inputs")

        # 2. Reduce position size
        self.env.base_risk_per_trade = max(
            self.env.base_risk_per_trade * 0.8,
            0.002  # Minimum 0.2% risk
        )
        print(f"  - Reduced risk per trade to {self.env.base_risk_per_trade:.3f}")

        # 3. Add trade cooldown
        self.env.trade_cooldown = min(self.env.trade_cooldown + 1, 5)
        print(f"  - Added trade cooldown: {self.env.trade_cooldown} steps")

        # 4. Regime diversification
        self.env.regime_diversification = True
        print("  - Enabled regime-based trade diversification")



    def train(self, num_episodes, checkpoint_path=None):
        self.metrics_history = []
        start_ep = 0

        # Load checkpoint if provided
        if checkpoint_path:
            start_ep = self.load_checkpoint(checkpoint_path)

        for ep in range(start_ep, num_episodes):
            self.current_episode = ep
            state = self.env.reset()
            episode_reward = 0
            done = False
            last_balance = self.env.balance
            last_update_step = 0
            position_status = "None"

            # Initialize progress bar for this episode
            total_steps = self.env.max_steps - self.env.seq_len

            pbar = tqdm(total=total_steps, desc=f"Episode {ep+1}/{num_episodes}",
                       unit="step", leave=False, mininterval=1.0, maxinterval=5.0,
                       bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]')

            while not done:
                # Get action with entropy estimate
                action, logprob, value, state_features, confidence, entropy = self.get_action(state)

                # Pass confidence and entropy to environment
                next_state, reward, done, info = self.env.step(action, confidence, entropy)

                self.memory.store(
                    state_features=state_features.squeeze(0).detach().cpu(),
                    action=action,
                    logprob=logprob.detach().cpu(),
                    reward=reward,
                    done=done,
                    entropy=entropy
                )

                state = next_state
                episode_reward += reward

                # Get current step count
                current_step = self.env.current_step - self.env.seq_len

                # Update progress bar periodically
                update_threshold = 2000  # Update every 100 steps
                steps_since_update = current_step - last_update_step

                if steps_since_update >= update_threshold or done:
                    # Update position status
                    if self.env.position:
                        position_status = self.position_status()

                    # Only update balance if it changed significantly
                    if abs(self.env.balance - last_balance) > 1:
                        last_balance = self.env.balance

                    # Update progress bar
                    pbar.update(steps_since_update)
                    pbar.set_postfix({
                        'Balance': f"${self.env.balance:.2f}",
                        'Position': position_status,
                        'Reward': f"{episode_reward:.2f}",
                        'Entropy': f"{entropy:.2f}"
                    }, refresh=False)

                    last_update_step = current_step

                if len(self.memory.state_features) >= self.memory.batch_size:
                    self.update()

                # Save real-time data
                if time.time() - self.last_save_time > self.save_interval:
                    self.save_real_time_data()
                    self.last_save_time = time.time()

            # Final update for the episode
            remaining_steps = total_steps - last_update_step
            if remaining_steps > 0:
                pbar.update(remaining_steps)

            pbar.set_postfix({
                'Balance': f"${self.env.balance:.2f}",
                'Position': position_status,
                'Reward': f"{episode_reward:.2f}"
            })
            pbar.close()

            # Calculate and save metrics after each episode
            metrics = self.calculate_metrics(ep, self.env.equity_curve, self.env.trade_history)
            self.metrics_history.append(metrics)
            self.save_episode_data(ep)

            # Overfit detection
            self.overfit_detector.plot_entropy_trend(ep)
            self.overfit_detector.plot_regime_performance(ep)

            # Every 5 episodes, test on unseen data
            if ep % 1 == 0:
                self.test_on_unseen_data(ep)

            # Save checkpoint every 5 episodes
            if (ep + 1) % 2 == 0:
                self.save_checkpoint(ep)

            # Dynamic risk adjustment based on performance
            if ep > 5 and self.metrics_history:
                last_profit = self.metrics_history[-1]['net_profit']
                if last_profit < 0:
                    self.env.base_risk_per_trade = max(self.env.base_risk_per_trade * 0.9, 0.002)
                elif last_profit > self.env.initial_balance * 0.05:
                    self.env.base_risk_per_trade = min(self.env.base_risk_per_trade * 1.05, 0.02)

            # Print episode stats
            self.print_episode_stats(ep, metrics)

        # Final robustness check
        print("\n🔍 Running final robustness check...")
        self.overfit_detector.robustness_check(
            self.hybrid_model,
            self._create_test_loader()
        )

        # Final save
        self.save_final_results()
        return self.metrics_history

    def position_status(self):
        """Helper function to show current position status"""
        if self.env.position is None:
            return "None"
        pos = self.env.position
        return f"{pos['type']}@{pos['entry_price']:.5f}"

    def print_episode_stats(self, ep, metrics):
        """Print detailed statistics after each episode"""
        print("\n" + "="*60)
        print(f"📊 Episode {ep+1} Summary:")
        print("-"*60)
        print(f"💰 Balance: ${metrics['final_balance']:.2f} "
              f"(Profit: ${metrics['net_profit']:.2f} / {metrics['net_profit']/self.env.initial_balance:.2%})")
        print(f"📈 Win Rate: {metrics['win_rate']:.1%} "
              f"(Trades: {metrics['num_trades']} | "
              f"Wins: {int(metrics['win_rate']*metrics['num_trades'])} | "
              f"Losses: {metrics['num_trades']-int(metrics['win_rate']*metrics['num_trades'])})")
        print(f"📉 Max Drawdown: {metrics['max_drawdown']:.2%}")
        print(f"🎯 Profit Factor: {metrics['profit_factor']:.2f}")
        print(f"📊 Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
        print(f"📦 Avg Profit: ${metrics['avg_profit']:.2f} | "
              f"Avg Loss: ${metrics['avg_loss']:.2f}")
        print("="*60 + "\n")

    def save_real_time_data(self):
        """Save data at regular intervals during training"""
        # Save current metrics
        metrics_file = os.path.join(self.log_dir, "metrics", "current_metrics.json")
        with open(metrics_file, "w") as f:
            json.dump(self.metrics_history, f, indent=2)

        # Save current episode data if available
        if hasattr(self.env, 'trade_history') and hasattr(self.env, 'step_history'):
            trade_df = pd.DataFrame(self.env.trade_history)
            trade_file = os.path.join(self.log_dir, "trades", "current_trades.csv")
            if not trade_df.empty:
                trade_df.to_csv(trade_file, index=False)

            step_df = pd.DataFrame(self.env.step_history)
            step_file = os.path.join(self.log_dir, "steps", "current_steps.csv")
            step_df.to_csv(step_file, index=False)

            # Save equity curve plot
            if hasattr(self.env, 'equity_curve'):
                plt.figure(figsize=(12, 6))
                plt.plot(self.env.equity_curve)
                plt.title(f"Current Equity Curve (Episode {self.current_episode})")
                plt.xlabel("Step")
                plt.ylabel("Balance")
                plt.grid(True)
                plot_file = os.path.join(self.log_dir, "equity_curves", "current_equity.png")
                plt.savefig(plot_file)
                plt.close()

    def save_episode_data(self, ep):
        """Save complete data for an episode"""
        # Save trades
        trade_df = pd.DataFrame(self.env.trade_history)
        trade_file = os.path.join(self.log_dir, "trades", f"episode_{ep}_trades.csv")
        if not trade_df.empty:
            trade_df.to_csv(trade_file, index=False)

        # Save steps
        step_df = pd.DataFrame(self.env.step_history)
        step_file = os.path.join(self.log_dir, "steps", f"episode_{ep}_steps.csv")
        step_df.to_csv(step_file, index=False)

        # Save environment state
        env_file = os.path.join(self.log_dir, "steps", f"episode_{ep}_env.pkl")
        with open(env_file, 'wb') as f:
            pickle.dump({
                'trade_history': self.env.trade_history,
                'step_history': self.env.step_history,
                'equity_curve': self.env.equity_curve
            }, f)

        # Save equity curve plot
        self.plot_equity_curve(ep, self.env.equity_curve)

        # Save metrics
        metrics_file = os.path.join(self.log_dir, "metrics", f"episode_{ep}_metrics.json")
        with open(metrics_file, "w") as f:
            json.dump(self.metrics_history[ep], f, indent=2)

    def save_final_results(self):
        """Save all final results after training completes"""
        # Save complete metrics history
        metrics_file = os.path.join(self.log_dir, "final_metrics.json")
        with open(metrics_file, "w") as f:
            json.dump(self.metrics_history, f, indent=2)

        # Save final model
        model_file = os.path.join(self.log_dir, "final_ppo_model.pth")
        torch.save(self.ppo_net.state_dict(), model_file)

    def _calculate_trade_metrics(self, trades, equity_curve):
        """Calculate metrics for a subset of trades"""
        if not trades:
            return {}

        winning_trades = [t for t in trades if t['pnl'] > 0]
        losing_trades = [t for t in trades if t['pnl'] < 0]

        win_rate = len(winning_trades) / len(trades)
        profit_factor = abs(sum(t['pnl'] for t in winning_trades) /
                          sum(t['pnl'] for t in losing_trades)) if losing_trades else float('inf')

        # Simplified equity curve for these trades
        trade_equity = [self.env.initial_balance]
        for trade in trades:
            trade_equity.append(trade_equity[-1] + trade['pnl'])

        returns = np.diff(trade_equity) / trade_equity[:-1]
        sharpe = np.mean(returns) / (np.std(returns) + 1e-7) * np.sqrt(252) if len(returns) > 1 else 0

        return {
            'num_trades': len(trades),
            'win_rate': float(win_rate),
            'profit_factor': float(profit_factor),
            'sharpe_ratio': float(sharpe) # <-- FIX
        }

    def calculate_metrics(self, ep, equity_curve, trades):
        final_balance = equity_curve[-1]
        net_profit = final_balance - self.env.initial_balance

        # Drawdown calculation
        peak = self.env.initial_balance
        max_drawdown = 0
        for value in equity_curve:
            if value > peak:
                peak = value
            dd = (peak - value) / peak
            if dd > max_drawdown:
                max_drawdown = dd

        # Win/loss metrics
        winning_trades = [t for t in trades if t['pnl'] > 0]
        losing_trades = [t for t in trades if t['pnl'] < 0]
        win_rate = len(winning_trades) / len(trades) if trades else 0
        avg_profit = np.mean([t['pnl'] for t in winning_trades]) if winning_trades else 0
        avg_loss = np.mean([t['pnl'] for t in losing_trades]) if losing_trades else 0
        profit_factor = abs(sum(t['pnl'] for t in winning_trades) /
                         sum(t['pnl'] for t in losing_trades)) if losing_trades else float('inf')

        # Sharpe ratio
        returns = np.diff(equity_curve) / equity_curve[:-1]
        sharpe = np.mean(returns) / (np.std(returns) + 1e-7) * np.sqrt(252) if len(returns) > 1 else 0

        metrics = {
            "episode": ep,
            "final_balance": float(final_balance),
            "net_profit": float(net_profit),
            "max_drawdown": float(max_drawdown),
            "sharpe_ratio": float(sharpe),
            "win_rate": float(win_rate),
            "num_trades": len(trades),
            "avg_profit": float(avg_profit),
            "avg_loss": float(avg_loss),
            "profit_factor": float(profit_factor),
            "equity_curve": [float(x) for x in equity_curve] # Ensure list items are standard floats
        }

        # Add regime-specific metrics
        for regime in range(3):  # 0=Range, 1=Uptrend, 2=Downtrend
            regime_trades = [t for t in trades if t.get('regime', -1) == regime]
            if regime_trades:
                regime_metrics = self._calculate_trade_metrics(regime_trades, equity_curve)
                for key, value in regime_metrics.items():
                    metrics[f"regime{regime}_{key}"] = value
                self.overfit_detector.record_regime_metrics(regime, regime_metrics)

        return metrics

    def plot_equity_curve(self, ep, equity_curve):
        plt.figure(figsize=(12, 6))
        plt.plot(equity_curve)
        plt.title(f"Episode {ep} Equity Curve")
        plt.xlabel("Step")
        plt.ylabel("Balance")
        plt.grid(True)
        plot_file = os.path.join(self.log_dir, "equity_curves", f"episode_{ep}_equity.png")
        plt.savefig(plot_file)
        plt.close()

# ============================================
# 🛠️ Training Utilities
# ============================================

def custom_collate(batch):
    x_dicts = []
    y_dirs = []
    y_regs = []

    for item in batch:
        x_dict, (y_dir, y_reg) = item
        x_dicts.append(x_dict)
        y_dirs.append(y_dir)
        y_regs.append(y_reg)

    batched_x = {}
    for tf in x_dicts[0].keys():
        batched_x[tf] = torch.stack([x[tf] for x in x_dicts])

    return batched_x, (torch.stack(y_dirs), torch.stack(y_regs))

def create_test_split(raw_path, norm_path, test_size=0.2):
    """Split dataset into train/test sets"""
    # Load raw data
    raw_df = pd.read_csv(raw_path, index_col=0)

    # Load normalized data
    norm_df = pd.read_csv(norm_path, index_col=0)

    # Create a time-based split (maintain chronological order)
    test_rows = int(len(raw_df) * test_size)

    # Split raw data
    raw_test = raw_df.iloc[-test_rows:]
    raw_train = raw_df.iloc[:-test_rows]

    # Split normalized data
    norm_test = norm_df.iloc[-test_rows:]
    norm_train = norm_df.iloc[:-test_rows]

    # Save test sets
    raw_test.to_csv("GBPUSD_test.csv")
    norm_test.to_csv("GBPUSD_test_normalized.csv")

    # Save train sets
    raw_train.to_csv("GBPUSD_train.csv")
    norm_train.to_csv("GBPUSD_train_normalized.csv")

    print(f"✅ Created train/test split: {len(raw_train)} train rows, {len(raw_test)} test rows")
    return raw_train, norm_train, raw_test, norm_test

def train_hybrid_model(csv_path, model_save_path="hybrid_model_best.pth"):
    dataset = ForexMultiTimeframeDataset(csv_path)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, collate_fn=custom_collate)
    val_loader = DataLoader(val_dataset, batch_size=32, collate_fn=custom_collate)

    input_dims_per_tf = {tf: dataset.x[0][tf].shape[1] for tf in dataset.timeframes}
    model = HybridForexModel(input_dims_per_tf, dropout_rate=0.3)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    criterion_dir = nn.CrossEntropyLoss()
    criterion_reg = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=1e-3,
                                           steps_per_epoch=len(train_loader),
                                           epochs=50)

    best_val_loss = float("inf")
    detector = OverfitDetector()
    overfit_detected = False
    patience = 3
    patience_counter = 0

    for epoch in range(20):  # More epochs with early stopping
        model.train()
        train_loss = 0.0
        dir_acc, reg_acc = 0.0, 0.0

        for x_dict, (y_dir, y_reg) in tqdm(train_loader, desc=f"Epoch {epoch+1}/50"):
            x_dict = {tf: x.to(device) for tf, x in x_dict.items()}
            y_dir, y_reg = y_dir.to(device), y_reg.to(device)

            optimizer.zero_grad()
            pred_dir, pred_reg, _ = model(x_dict)

            loss_dir = criterion_dir(pred_dir, y_dir)
            loss_reg = criterion_reg(pred_reg, y_reg)
            loss = loss_dir + loss_reg * 0.7

            loss.backward()
            optimizer.step()
            scheduler.step()

            train_loss += loss.item()
            dir_acc += (pred_dir.argmax(1) == y_dir).float().mean().item()
            reg_acc += (pred_reg.argmax(1) == y_reg).float().mean().item()

        # Validation
        model.eval()
        val_loss = 0.0
        val_dir_acc, val_reg_acc = 0.0, 0.0
        with torch.no_grad():
            for x_dict, (y_dir, y_reg) in val_loader:
                x_dict = {tf: x.to(device) for tf, x in x_dict.items()}
                y_dir, y_reg = y_dir.to(device), y_reg.to(device)

                pred_dir, pred_reg, _ = model(x_dict)
                loss = criterion_dir(pred_dir, y_dir) + criterion_reg(pred_reg, y_reg) * 0.7

                val_loss += loss.item()
                val_dir_acc += (pred_dir.argmax(1) == y_dir).float().mean().item()
                val_reg_acc += (pred_reg.argmax(1) == y_reg).float().mean().item()

        # Metrics
        train_loss /= len(train_loader)
        dir_acc /= len(train_loader)
        reg_acc /= len(train_loader)
        val_loss /= len(val_loader)
        val_dir_acc /= len(val_loader)
        val_reg_acc /= len(val_loader)

        print(f"\nEpoch {epoch+1}")
        print(f"Train Loss: {train_loss:.4f} | Dir Acc: {dir_acc:.2%} | Reg Acc: {reg_acc:.2%}")
        print(f"Val Loss: {val_loss:.4f} | Dir Acc: {val_dir_acc:.2%} | Reg Acc: {val_reg_acc:.2%}")

        # Overfit detection
        if detector.record_hybrid_metrics(
            epoch,
            train_loss,
            val_loss,
            (dir_acc + reg_acc)/2,
            (val_dir_acc + val_reg_acc)/2
        ):
            overfit_detected = True

        # Early stopping with patience
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), model_save_path)
            patience_counter = 3
            print("💾 Saved best model")
        else:
            patience_counter += 10
            if patience_counter >= patience:
                print(f"🛑 Early stopping at epoch {epoch+1}")
                break

        # Early stopping if overfit detected
        if overfit_detected and epoch > 5:
            print("🛑 Stopping early due to overfitting")
            break

    # Final robustness check
    print("\n🔍 Running final robustness check...")
    detector.robustness_check(model, val_loader)

    print("✅ Training complete")
    return model

