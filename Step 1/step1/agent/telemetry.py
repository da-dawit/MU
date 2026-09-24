"""The old hand-computed affect (8 optimizer-telemetry signals), ported from
igen_ppo/igen_agents/affective/state.py. Baseline arm 'telemetry' only."""
from __future__ import annotations
import numpy as np

AFFECT_DIM = 8


class AffectiveTracker:
    def __init__(self, window: int = 10, lag: int = 5, eps: float = 1e-6):
        self.window, self.lag, self.eps = window, lag, eps
        self._returns = []; self._prev_entropy = None; self._best_mean = -1e30; self._vl_ema = None

    def update_returns(self, rs):
        self._returns.extend(float(r) for r in rs)

    def _mean(self, end):
        seg = self._returns[max(0, end - self.window):end]; return float(np.mean(seg)) if seg else 0.0

    def _std(self, end):
        seg = self._returns[max(0, end - self.window):end]; return float(np.std(seg)) if len(seg) > 1 else 0.0

    def compute(self, policy_entropy, n_actions, value_loss=0.0, return_scale=1.0):
        n = len(self._returns)
        mean_now, mean_prev, mean_long = self._mean(n), self._mean(max(0, n - self.lag)), self._mean(max(0, n - 2 * self.lag))
        d, d_long, std = mean_now - mean_prev, mean_now - mean_long, self._std(n)
        curiosity = float(np.clip(d / (std + self.eps), -5, 5))
        frustration = (1.0 if d < 0 else 0.0) * abs(d)
        max_ent = float(np.log(n_actions))
        confidence = float(np.clip(1.0 - policy_entropy / max_ent, 0, 1))
        progress_long = float(np.clip(d_long / (std + self.eps), -5, 5))
        volatility = float(np.clip(std / (abs(mean_now) + self.eps), 0, 5))
        entropy_trend = 0.0 if self._prev_entropy is None else float(np.clip((policy_entropy - self._prev_entropy) / (max_ent + self.eps), -1, 1))
        self._prev_entropy = policy_entropy
        self._vl_ema = value_loss if self._vl_ema is None else 0.99 * self._vl_ema + 0.01 * value_loss
        value_error = float(np.clip(value_loss / (self._vl_ema + self.eps) - 1.0, -1, 3))
        self._best_mean = max(self._best_mean, mean_now)
        plateau = float(np.clip((self._best_mean - mean_now) / (abs(self._best_mean) + self.eps), 0, 1))
        return np.array([curiosity, frustration, confidence, progress_long, volatility, entropy_trend, value_error, plateau], dtype=np.float32)
