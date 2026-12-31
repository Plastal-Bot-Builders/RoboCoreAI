"""Train a PPO policy for the wheel-leg bot v2: balance, and track speed, turn-rate and leg-angle commands.

    uv run --no-project --python 3.12 --with-requirements requirements.txt python train.py --name ppo_v2_a --steps 30e6
    uv run --no-project --python 3.12 --with-requirements requirements.txt python train.py --name smoke --steps 3e5

Writes runs/<name>/:
  config.json        environment and PPO settings
  progress.csv       training log (episode reward and length, tracking errors, curriculum level, losses)
  checkpoints/       model snapshots every --ckpt steps (export one with export_policy.py)
  model.zip          the final Stable-Baselines3 model
  policy.npz         the final policy as plain matrices, for policy_np.py, play.py and the firmware

The environment's difficulty (randomisation width, command ranges, pushes) ramps from 0 to 1 over the first
--ramp fraction of the steps. Policy network: 57 -> 64 -> 64 -> 4 (ELU), small enough for the ESP32-S3.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import VecMonitor, VecNormalize

from export_policy import export_npz
from vec_batched import BatchedSubprocVecEnv
from wheel_leg_env import EnvConfig, WheelLegEnv, config_dict, practice_real1, practice_real2, scene_path

HERE = os.path.dirname(os.path.abspath(__file__))


def make_env(rank, seed, difficulty, cfg):
    def _init():
        env = WheelLegEnv(cfg)
        env.set_difficulty(difficulty)
        env.reset(seed=seed + rank)
        return env
    return _init


class Curriculum(BaseCallback):
    """Ramps the environments' difficulty and logs the tracking quality of each rollout."""
    KEYS = ('err_vx', 'err_wz', 'err_hip', 'tau_hip', 'current', 'foot', 'eq_err', 'pitch_rate', 'fast_pitch', 'fast_yaw')

    def __init__(self, total, ramp, std_min=0.0):
        super().__init__()
        self.total, self.ramp, self.std_min = total, ramp, std_min
        self.buf = {k: [] for k in self.KEYS}
        self.t0 = time.time()

    def _level(self):
        return 1.0 if self.ramp <= 0 else min(1.0, self.num_timesteps / (self.ramp * self.total))

    def _on_rollout_start(self):
        self.training_env.env_method('set_difficulty', self._level())
        if self.std_min > 0:              # exploration floor: run a's std had collapsed to 0.033, which stalled fine-tuning
            with torch.no_grad():
                self.model.policy.log_std.clamp_(min=float(np.log(self.std_min)))

    def _on_step(self):
        for info in self.locals['infos']:
            for k in self.KEYS:
                self.buf[k].append(float(info[k]))
        return True

    def _on_rollout_end(self):
        self.logger.record('curriculum/difficulty', self._level())
        for k, v in self.buf.items():
            if v:
                v = np.asarray(v)
                rms = k.startswith('err') or k in ('pitch_rate', 'fast_pitch', 'fast_yaw')
                self.logger.record('track/' + k, float(np.sqrt(np.mean(v ** 2))) if rms else float(np.mean(v)))
            self.buf[k] = []
        self.logger.record('time/wall_min', (time.time() - self.t0) / 60.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default='ppo_v2')
    ap.add_argument('--steps', type=float, default=30e6)
    ap.add_argument('--envs', type=int, default=24)
    ap.add_argument('--workers', type=int, default=6, help='worker processes (6 = the M1 Pro performance cores)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--ramp', type=float, default=0.4, help='fraction of the steps over which difficulty goes 0 -> 1')
    ap.add_argument('--ckpt', type=float, default=2e6)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--resume', help='continue from a model.zip or checkpoint .zip (difficulty stays at 1)')
    ap.add_argument('--model', default=None, choices=['v2', 'v3', 'v4'], help='robot model (default: v4, the robot as built, for real2; v3 for the others)')
    ap.add_argument('--std-min', type=float, default=0.08, help='floor on the policy action std (0 = off; runs a/b: off)')
    ap.add_argument('--robot', default='model', choices=['model', 'real1', 'real2'],
                    help='model = the CAD model\'s motors (runs a to c); real1 = practice robots fitted to the real '
                         'robot, legs held level (run d); real2 = the same robots, scored for smooth driving too '
                         '(wheel_leg_env.practice_real1 / practice_real2)')
    ap.add_argument('--kt', type=float, help='real1/real2: measured motor strength N m (trains on it +-20 %%; default: the '
                                             'unmeasured range 0.10..0.45)')
    ap.add_argument('--play-max', type=float, help='real1/real2: most play per wheel, deg (default 9 for real1, 6 for real2)')
    ap.add_argument('--mass', type=float, help='real1/real2: weighed robot ready to run, kg (trains on it +-30 g; '
                                               'default: the model + 0..100 g)')
    ap.add_argument('--init-std', type=float, help='with --resume: reset the action std to this (re-open '
                                                   'exploration on new robots)')
    ap.add_argument('--dry-run', action='store_true', help='print the settings and stop (no training)')
    a = ap.parse_args()
    if a.resume:
        a.ramp = 0.0
    a.model = a.model or ('v4' if a.robot == 'real2' else 'v3')
    if a.robot in ('real1', 'real2'):
        kw = {}
        if a.kt:
            kw['wheel_kt'] = (0.8 * a.kt, 1.2 * a.kt)
        if a.play_max is not None:
            kw['gear_play_deg'] = (0.0, a.play_max)
        if a.mass:
            import mujoco
            extra = a.mass - float(mujoco.MjModel.from_xml_path(scene_path(a.model)).body_mass.sum())
            kw['extra_mass_kg'] = (extra - 0.03, extra + 0.03)
        cfg = (practice_real2 if a.robot == 'real2' else practice_real1)(model=a.model, **kw)
    else:
        cfg = EnvConfig(model=a.model)
    total = int(a.steps)
    run_dir = os.path.join(HERE, 'runs', a.name)
    if a.dry_run:                         # show the settings and stop: nothing is trained or written
        print(json.dumps({'run': os.path.relpath(run_dir, HERE), 'steps': total, 'robot': a.robot,
                          'env': config_dict(cfg)}, indent=1))
        return
    if os.path.exists(os.path.join(run_dir, 'policy.npz')) or os.path.exists(os.path.join(run_dir, 'model.zip')):
        raise SystemExit('runs/%s already holds a trained policy; pick another --name' % a.name)
    os.makedirs(os.path.join(run_dir, 'checkpoints'), exist_ok=True)
    torch.set_num_threads(a.threads)

    ppo_kw = dict(n_steps=1024, batch_size=4096, n_epochs=5, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
                  ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5, target_kl=0.03)
    policy_kw = dict(net_arch=dict(pi=[64, 64], vf=[256, 256]), activation_fn=torch.nn.ELU, log_std_init=-1.0)
    env_cfg = config_dict(cfg)
    json.dump({'env': env_cfg, 'ppo': ppo_kw, 'policy': {'pi': [64, 64], 'vf': [256, 256], 'activation': 'elu',
               'log_std_init': -1.0}, 'lr': '3e-4 -> 1e-4 linear', 'steps': total, 'envs': a.envs,
               'workers': a.workers, 'seed': a.seed, 'ramp': a.ramp, 'resume': a.resume, 'std_min': a.std_min,
               'robot': a.robot, 'init_std': a.init_std},
              open(os.path.join(run_dir, 'config.json'), 'w'), indent=1)

    venv = BatchedSubprocVecEnv([make_env(i, a.seed * 1000, 0.0 if a.ramp > 0 else 1.0, cfg) for i in range(a.envs)],
                                a.workers)
    venv = VecMonitor(venv)
    venv = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=ppo_kw['gamma'])
    if a.resume:
        stats = a.resume.replace('ppo_', 'ppo_vecnormalize_').replace('.zip', '.pkl') if 'checkpoints' in a.resume \
            else os.path.join(os.path.dirname(a.resume), 'vecnormalize.pkl')
        if os.path.exists(stats):
            old = VecNormalize.load(stats, venv.venv)
            venv.ret_rms = old.ret_rms
        model = PPO.load(a.resume, env=venv, device='cpu')
        if a.init_std:
            with torch.no_grad():
                model.policy.log_std.fill_(float(np.log(a.init_std)))
    else:
        model = PPO('MlpPolicy', venv, learning_rate=lambda p: 1e-4 + 2e-4 * p, policy_kwargs=policy_kw, seed=a.seed,
                    device='cpu', verbose=1, **ppo_kw)
    model.set_logger(configure(run_dir, ['stdout', 'csv']))
    cbs = CallbackList([Curriculum(total, a.ramp, a.std_min),
                        CheckpointCallback(max(1, int(a.ckpt) // a.envs), os.path.join(run_dir, 'checkpoints'), 'ppo',
                                           save_vecnormalize=True)])
    t0 = time.time()
    model.learn(total_timesteps=total, callback=cbs, progress_bar=False)
    minutes = (time.time() - t0) / 60.0
    model.save(os.path.join(run_dir, 'model.zip'))
    venv.save(os.path.join(run_dir, 'vecnormalize.pkl'))
    info = export_npz(model, os.path.join(run_dir, 'policy.npz'), env_cfg)
    info.update({'steps': total, 'minutes': round(minutes, 1), 'steps_per_s': round(total / (minutes * 60.0))})
    json.dump(info, open(os.path.join(run_dir, 'export.json'), 'w'), indent=1)
    print('done:', info)
    venv.close()


if __name__ == '__main__':
    main()
