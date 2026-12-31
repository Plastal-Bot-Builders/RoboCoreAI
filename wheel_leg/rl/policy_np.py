"""Run an exported policy (policy.npz from train.py / export_policy.py) with numpy only, no torch.

This is the same arithmetic the ESP32-S3 firmware will do: a few small matrix-vector products with an activation in
between, then a clip to -1..1. The observation must be built exactly as in wheel_leg_env.py (meta['obs_names']).
"""
import json

import numpy as np


class NumpyPolicy:
    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        n = int(z['n_layers'])
        self.layers = [(z['W%d' % i].astype(np.float32), z['b%d' % i].astype(np.float32)) for i in range(n)]
        self.activation = str(z['activation'])
        self.meta = json.loads(str(z['meta']))
        if self.activation not in ('elu', 'tanh', 'relu'):
            raise ValueError('unknown activation ' + self.activation)

    def _act(self, h):
        if self.activation == 'elu':
            return np.where(h > 0, h, np.expm1(np.minimum(h, 0)))
        if self.activation == 'tanh':
            return np.tanh(h)
        return np.maximum(h, 0)

    def __call__(self, obs):
        h = np.asarray(obs, dtype=np.float32)
        for i, (W, b) in enumerate(self.layers):
            h = W @ h + b
            if i < len(self.layers) - 1:
                h = self._act(h)
        return np.clip(h, -1.0, 1.0)

    def macs(self):
        """Multiply-accumulates per call (for the microcontroller budget)."""
        return int(sum(W.size for W, _ in self.layers))
