"""Compare a trained PPO policy with the reference LQR controller (urdf/view.py's Driver) on the same scenarios.

    uv run --no-project --python 3.12 --with-requirements requirements.txt python evaluate.py --policy runs/<run>/policy.npz
    uv run --no-project --python 3.12 --with-requirements requirements.txt python evaluate.py --lqr-only

Both controllers drive the same MuJoCo model (wheel_leg_env.py), first with nominal parameters, then over --seeds
domain-randomised robots. Errors are measured from the simulation's ground truth against each controller's own ramped
references (both ramp the commands at 0.5 m/s^2, 5 rad/s^2 and 0.6 rad/s).

The comparison is not like for like, in the LQR's favour:
  - The LQR runs at 1 kHz and reads the true state, including the true centre of mass of a randomised robot and its
    true motor constants, with no delay, noise, servo centring error or encoder quantisation.
  - The policy runs at 100 Hz on noisy, quantised, delayed measurements, as it would on the real board.
"""
import argparse
import json
import math
import os
import sys

import mujoco
import numpy as np

from dataclasses import replace

from wheel_leg_env import DEG, EnvConfig, WheelLegEnv, config_from_meta, gains_path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, '..', 'urdf')))
import view  # noqa: E402  (the reference LQR Driver; its gains are set per model in run_lqr)

# name, segments: (seconds, speed m/s, turn rad/s, leg angle, push N 1.0 s into the segment, along the heading).
# Leg angle: 'S' = the model's standing pose, 'L' / 'H' = the bottom / top of its driving range, or degrees.
SCENARIOS = [
    ('stand', [(5, 0.0, 0.0, 'S', 0)]),
    ('push 1.5 N', [(4, 0.0, 0.0, 'S', 1.5)]),
    ('push 2.0 N', [(4, 0.0, 0.0, 'S', 2.0)]),
    ('push 2.5 N', [(4, 0.0, 0.0, 'S', 2.5)]),
    ('push 3.0 N', [(4, 0.0, 0.0, 'S', 3.0)]),
    ('drive 0.30', [(6, 0.30, 0.0, 'S', 0)]),
    ('reverse 0.30', [(6, -0.30, 0.0, 'S', 0)]),
    ('spin 2.0', [(5, 0.0, 2.0, 'S', 0)]),
    ('drive 0.30 + turn 2.0', [(6, 0.30, 2.0, 'S', 0)]),
    ('stop from 0.30', [(3, 0.30, 0.0, 'S', 0), (3, 0.0, 0.0, 'S', 0)]),
    ('low {L} + drive 0.20', [(3, 0.0, 0.0, 'L', 0), (5, 0.20, 0.0, 'L', 0)]),
    ('low {L} drive, then stop and rise', [(3, 0.0, 0.0, 'L', 0), (4, 0.20, 0.0, 'L', 0), (4, 0.0, 0.0, 'H', 0)]),
    ('high {H} + drive 0.30', [(2, 0.0, 0.0, 'H', 0), (5, 0.30, 0.0, 'H', 0)]),
    ('height sweep', [(3, 0.0, 0.0, 'L', 0), (3, 0.0, 0.0, 'H', 0), (2, 0.0, 0.0, 'S', 0)]),
    ('push 1.5 N driving + turning', [(3, 0.30, 2.0, 'S', 0), (4, 0.30, 2.0, 'S', 1.5)]),
]
SKIP_S = 0.5      # seconds after each command change left out of the RMS errors


def scenarios(cfg):
    """SCENARIOS with names and leg angles (rad) for this config's model and range."""
    leg = {'S': cfg.hip_stand, 'L': cfg.hip_low, 'H': cfg.hip_high}
    fmt = {'L': '%+.0f' % math.degrees(cfg.hip_low), 'H': '%+.0f' % math.degrees(cfg.hip_high)}
    return [(name.format(**fmt), [(d, vx, wz, leg[h] if isinstance(h, str) else h * DEG, p) for d, vx, wz, h, p in segs])
            for name, segs in SCENARIOS]


def eval_config(randomize, base=None):
    return replace(base or EnvConfig(), randomize=randomize, obs_noise=True, pushes=False, p_random_start=0.0,
                   episode_s=math.inf, foot_terminates=False)   # a fall = tilt or body contact, as for the LQR


class Recorder:
    def __init__(self):
        self.ev, self.ew, self.tilt, self.tau, self.duty, self.cur2, self.dduty = [], [], [], [], [], [], []
        self.foot_s, self.eq, self.last_v, self.last_w, self.prev_duty = 0.0, 0.0, [], [], None

    def new_segment(self):                 # 'last 1 s' figures describe the final segment only
        self.last_v, self.last_w = [], []

    def add(self, s, ref_v, ref_w, t_seg, seg_len, dt):
        if t_seg >= SKIP_S:
            self.ev.append(s['vx'] - ref_v)
            self.ew.append(s['wz'] - ref_w)
        if t_seg >= seg_len - 1.0:
            self.last_v.append(s['vx']); self.last_w.append(s['wz'])
        self.tilt.append(s['tilt']); self.tau.append(float(np.max(np.abs(s['tau']))))
        self.duty.append(float(np.max(np.abs(s['duty'])))); self.cur2.append(float(np.mean(s['current'] ** 2)))
        if self.prev_duty is not None:     # duty change per 10 ms step: chatter that heats motors and wears gearboxes
            self.dduty.append(float(np.mean(np.abs(s['duty'] - self.prev_duty))))
        self.prev_duty = s['duty'].copy()
        self.foot_s += dt * s['foot']; self.eq = max(self.eq, s['eq_err'])

    def result(self, fell, segs):
        rms = lambda e: float(np.sqrt(np.mean(np.square(e)))) if e else float('nan')
        return {'fell': fell, 'rms_v': rms(self.ev), 'rms_w': rms(self.ew),
                'last_v': float(np.mean(self.last_v)) if self.last_v else float('nan'),
                'last_w': float(np.mean(self.last_w)) if self.last_w else float('nan'),
                'set_v': segs[-1][1], 'set_w': segs[-1][2],
                'max_tilt_deg': math.degrees(max(self.tilt)), 'max_tau': max(self.tau), 'max_duty': max(self.duty),
                'mean_current2': float(np.mean(self.cur2)), 'duty_change': float(np.mean(self.dduty)) if self.dduty else 0.0,
                'foot_s': self.foot_s, 'eq_err': self.eq}


def run_policy(policy, env, segs, seed):
    env.external_force = np.zeros(3)
    obs, _ = env.reset(seed=seed)
    rec = Recorder()
    for dur, vx, wz, hip, push in segs:
        env.set_commands(vx, wz, hip)
        rec.new_segment()
        for k in range(int(round(dur / env.dt))):
            t_seg = k * env.dt
            head = env.truth()['heading']
            env.external_force = push * head if push and 1.0 <= t_seg < 1.1 else np.zeros(3)
            obs, _, term, _, info = env.step(policy(obs))
            rec.add(env.truth(), env.ref[0], env.ref[1], t_seg, dur, env.dt)
            if term:
                return rec.result(True, segs)
    return rec.result(False, segs)


def run_lqr(env, segs, seed):
    env.external_force = None
    env.reset(seed=seed)
    m, d = env.model, env.data
    view.GAINS = gains_path(env.cfg.model)  # the reference gains of the model being driven
    drv = view.Driver(m)                    # reads the (randomised) motor constants from the model
    rec = Recorder()
    for dur, vx, wz, hip, push in segs:
        drv.v_cmd, drv.w_cmd, drv.h_cmd = vx, wz, hip
        rec.new_segment()
        for k in range(int(round(dur / env.dt))):
            t_seg = k * env.dt
            head = env.truth()['heading']
            d.xfrc_applied[env.base, :3] = push * head if push and 1.0 <= t_seg < 1.1 else 0.0
            for _ in range(env.n_sub):
                drv(m, d)
                mujoco.mj_step(m, d)
            s = env.truth()
            rec.add(s, drv.v_ref, drv.w_ref, t_seg, dur, env.dt)
            if s['tilt'] > env.cfg.tilt_limit or s['bad']:
                return rec.result(True, segs)
    return rec.result(False, segs)


def evaluate(policy=None, seeds=20, lqr=True, base=None):
    controllers = (['LQR'] if lqr else []) + (['PPO'] if policy is not None else [])
    out = {'nominal': {}, 'randomised': {}, 'seeds': seeds}
    env_nom, env_dr = WheelLegEnv(eval_config(False, base)), WheelLegEnv(eval_config(True, base))
    out['model'] = env_nom.cfg.model
    for name, segs in scenarios(env_nom.cfg):
        for ctl in controllers:
            run = (lambda e, s, sd: run_lqr(e, s, sd)) if ctl == 'LQR' else (lambda e, s, sd: run_policy(policy, e, s, sd))
            out['nominal'].setdefault(name, {})[ctl] = run(env_nom, segs, 0)
            res = [run(env_dr, segs, 1000 + i) for i in range(seeds)]
            ok = [r for r in res if not r['fell']]
            agg = {'survival': len(ok) / len(res)}
            for k in ('rms_v', 'rms_w', 'max_tau', 'max_duty', 'mean_current2', 'duty_change', 'foot_s'):
                agg[k] = float(np.mean([r[k] for r in ok])) if ok else float('nan')
            out['randomised'].setdefault(name, {})[ctl] = agg
            print('%-30s %-3s nominal fell %-5s rms v %.3f w %.3f | randomised survival %3.0f %%' % (
                name, ctl, out['nominal'][name][ctl]['fell'], out['nominal'][name][ctl]['rms_v'],
                out['nominal'][name][ctl]['rms_w'], 100 * agg['survival']), flush=True)
    return out


def markdown(out, title):
    L = ['# %s' % title, '']
    L += ['## Nominal robot', '',
          '| Scenario | Ctrl | Stays up | Speed RMS err (m/s) | Turn RMS err (rad/s) | Last 1 s speed / set | '
          'Last 1 s turn / set | Max tilt (deg) | Max hip torque (N·m) | Max duty | Mean (I/I_stall)² | Duty change / step | '
          'Foot on floor (s) |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for name, per in out['nominal'].items():
        for ctl, r in per.items():
            L.append('| %s | %s | %s | %.3f | %.2f | %+.2f / %+.2f | %+.2f / %+.1f | %.1f | %.3f | %.2f | %.3f | %.3f | %.2f |' % (
                name, ctl, 'no' if r['fell'] else 'yes', r['rms_v'], r['rms_w'], r['last_v'], r['set_v'], r['last_w'],
                r['set_w'], r['max_tilt_deg'], r['max_tau'], r['max_duty'], r['mean_current2'], r['duty_change'], r['foot_s']))
    L += ['', '## %d randomised robots (masses, centre of mass, motors, servos, friction, delays, sensor bias)' % out['seeds'], '',
          '| Scenario | Ctrl | Survival | Speed RMS err (m/s) | Turn RMS err (rad/s) | Max hip torque (N·m) | Max duty | '
          'Mean (I/I_stall)² | Duty change / step | Foot on floor (s) |', '|---|---|---|---|---|---|---|---|---|---|']
    for name, per in out['randomised'].items():
        for ctl, r in per.items():
            L.append('| %s | %s | %.0f %% | %.3f | %.2f | %.3f | %.2f | %.3f | %.3f | %.2f |' % (
                name, ctl, 100 * r['survival'], r['rms_v'], r['rms_w'], r['max_tau'], r['max_duty'],
                r['mean_current2'], r['duty_change'], r['foot_s']))
    L += ['', 'LQR: 1 kHz, true state (privileged). PPO: 100 Hz, noisy, quantised and delayed measurements. '
          'Errors leave out the first %.1f s after each command change.' % SKIP_S, '']
    return '\n'.join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--policy', help='policy.npz exported by train.py')
    ap.add_argument('--lqr-only', action='store_true')
    ap.add_argument('--no-lqr', action='store_true')
    ap.add_argument('--seeds', type=int, default=20)
    ap.add_argument('--out', help='markdown report path (default: next to the policy)')
    ap.add_argument('--model', default='v3', help='robot model for --lqr-only (a policy brings its own)')
    a = ap.parse_args()
    policy = None
    if not a.lqr_only:
        if not a.policy:
            ap.error('--policy or --lqr-only')
        from policy_np import NumpyPolicy
        policy = NumpyPolicy(a.policy)
    base = config_from_meta(policy.meta) if policy else EnvConfig(model=a.model)
    out = evaluate(policy, a.seeds, lqr=not a.no_lqr, base=base)
    title = ('Wheel-leg %s: PPO policy vs reference LQR' % base.model if policy
             else 'Wheel-leg %s: reference LQR in the RL environment' % base.model)
    md = markdown(out, title)
    path = a.out or (os.path.join(os.path.dirname(a.policy), 'eval.md') if a.policy
                     else os.path.join(HERE, 'runs', 'lqr_eval_%s.md' % base.model))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, 'w').write(md)
    json.dump(out, open(os.path.splitext(path)[0] + '.json', 'w'), indent=1)
    print('\nwrote', os.path.relpath(path, HERE))


if __name__ == '__main__':
    main()
