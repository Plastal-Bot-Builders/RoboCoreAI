"""Export a Stable-Baselines3 PPO model (.zip) to policy.npz: plain weight matrices plus the observation recipe.

    uv run --no-project --python 3.12 --with-requirements requirements.txt python export_policy.py runs/<run>/model.zip
    (a checkpoint works too: runs/<run>/checkpoints/ppo_<steps>_steps.zip)

policy.npz holds W0, b0, W1, b1, ... (float32), the activation name and a JSON 'meta' string with everything needed to
build the observation (names, scales, history, rates). policy_np.py runs it; the firmware will do the same sums.
The export is checked against the torch model on random observations.
"""
import json
import os
import sys

import numpy as np

import wheel_leg_env as W


def practice_meta(cfg: dict) -> dict:
    """Practice-robot settings that differ from the defaults (empty for runs a to c), so config_from_meta can rebuild
    the environment the policy trained in."""
    base = W.config_dict(W.EnvConfig())
    on = cfg.get('legs_fixed') or any(k in cfg and cfg[k] != base[k] for k in (
        'gear_play_deg', 'wheel_kt', 'wheel_w0', 'imu_delay_ms', 'motor_lag_ms', 'w_shake'))
    return {k: cfg[k] for k in W.PRACTICE_KEYS if k in cfg and cfg[k] != base[k]} if on else {}


def policy_meta(cfg: dict) -> dict:
    model = cfg.get('model', 'v2')
    extra = {'practice': practice_meta(cfg)} if practice_meta(cfg) else {}
    if cfg.get('legs_fixed'):
        extra['hips'] = 'unused: legs held level (hip 0); the board ignores the two hip outputs'
    return {**extra,
        'robot': 'RoboCore wheel-leg bot (parallelogram legs), model %s (%s)' % (model, W.MODELS[model]),
        'model': model, 'duty_filter': cfg.get('duty_filter', 0.0), 'hip_stand': cfg['hip_stand'],
        'obs_names': W.OBS_NAMES, 'frame_dim': W.FRAME_DIM, 'history': cfg['history'],
        'history_order': 'oldest frame first, newest last: [frame t-%d, ..., frame t]' % (cfg['history'] - 1),
        'scales': {'hip_mid': cfg.get('hip_mid', 0.30), 'hip_span': cfg.get('hip_span', 0.60), 'gyro': W.GYRO_SCALE,
                   'wheel_speed': W.WHEEL_SCALE,
                   'x_err_max': cfg['x_err_max'], 'yaw_err_max': cfg['yaw_err_max'], 'vx_max': cfg['vx_max'],
                   'wz_max': cfg['wz_max']},
        'obs_recipe': {
            'grav': 'unit gravity vector in the body frame (x forward, y left, z up), from the attitude filter',
            'gyro': 'body rates rad/s * gyro scale',
            'hip_sent': '(servo angle sent, rad, + = body up) - hip_mid, / hip_span',
            'wheel_speed': 'encoder speed rad/s (+ = forward) * wheel_speed scale, differenced over enc_window steps',
            'travel_err': 'clip(integral of (r*(mean wheel speed + gyro_y) - ref_speed) dt, +-x_err_max) / x_err_max',
            'heading_err': 'clip(integral of (yaw rate - ref_turn) dt, +-yaw_err_max) / yaw_err_max',
            'prev': 'previous hip action (-1..1), then the wheel duty actually sent after the duty filter',
            'ref': 'ref_speed / vx_max, ref_turn / wz_max, (ref leg angle - hip_mid) / hip_span'},
        'action': ['hip_r offset', 'hip_l offset', 'duty_r', 'duty_l'],
        'action_recipe': 'hip target = clip(ref leg angle + a * hip_residual, hip_low, hip_high), rate-limited, sent at '
                         'servo_hz; duty = duty_filter * duty + (1 - duty_filter) * a every step (PWM, -1..1, + = forward)',
        'control_hz': cfg['control_hz'], 'servo_hz': cfg['servo_hz'], 'hip_residual': cfg['hip_residual'],
        'hip_rate': cfg['hip_rate'], 'hip_low': cfg['hip_low'], 'hip_high': cfg['hip_high'],
        'ref_rates': {'speed': cfg['vx_accel'], 'turn': cfg['wz_accel'], 'leg': cfg['hip_ref_rate']},
        'encoder_counts': W.ENC_COUNTS, 'enc_window': cfg['enc_window'], 'wheel_radius': W.R_W,
    }


def export_npz(model, path, cfg: dict):
    import torch.nn as nn
    pol = model.policy
    linears = [mod for mod in pol.mlp_extractor.policy_net if isinstance(mod, nn.Linear)] + [pol.action_net]
    acts = [type(mod).__name__.lower() for mod in pol.mlp_extractor.policy_net if not isinstance(mod, nn.Linear)]
    arrays = {}
    for i, lin in enumerate(linears):
        arrays['W%d' % i] = lin.weight.detach().cpu().numpy().astype(np.float32)
        arrays['b%d' % i] = lin.bias.detach().cpu().numpy().astype(np.float32)
    np.savez(path, n_layers=len(linears), activation=acts[0] if acts else 'elu',
             meta=json.dumps(policy_meta(cfg)), **arrays)
    # check against torch
    from policy_np import NumpyPolicy
    p = NumpyPolicy(path)
    rng = np.random.default_rng(0)
    obs = rng.normal(0, 1, (200, linears[0].in_features)).astype(np.float32)
    ref, _ = model.predict(obs, deterministic=True)
    err = float(np.max(np.abs(np.stack([p(o) for o in obs]) - ref)))
    rel = os.path.relpath(os.path.abspath(path), os.path.dirname(os.path.abspath(__file__)))   # no local paths in shared files
    return {'path': rel, 'layers': [list(a.shape) for k, a in arrays.items() if k.startswith('W')],
            'macs': p.macs(), 'max_diff_vs_torch': err}


def main():
    from stable_baselines3 import PPO
    zp = sys.argv[1]
    run_dir = os.path.dirname(zp) if os.path.basename(os.path.dirname(zp)) != 'checkpoints' else os.path.dirname(os.path.dirname(zp))
    cfg_path = os.path.join(run_dir, 'config.json')
    cfg = json.load(open(cfg_path))['env'] if os.path.exists(cfg_path) else W.config_dict(W.EnvConfig())
    model = PPO.load(zp, device='cpu')
    out = os.path.splitext(zp)[0] + '.npz' if 'checkpoints' in zp else os.path.join(run_dir, 'policy.npz')
    print(export_npz(model, out, cfg))


if __name__ == '__main__':
    main()
