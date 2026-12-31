"""Drive a trained wheel-leg policy in the MuJoCo viewer from the keyboard (v3 or v2: the policy file says which).

    uv run --no-project --python 3.12 --with mujoco --with numpy --with gymnasium mjpython play.py runs/ppo_v3_c/policy.npz
    (run it from a normal terminal, such as the app's Terminal panel: a background shell has no display, and GLFW
    crashes in glfwGetVideoMode)
    ... play.py <policy.npz> --dr        a randomised robot (a new one on every reset)

On macOS the viewer needs mjpython (it comes with the mujoco package). No torch needed: the policy runs in numpy
(policy_np.py), on the same noisy, delayed, quantised measurements it was trained on, at 100 Hz.

Keys (click the 3D view first so it has the keyboard):
  Up / Down      faster forward / backward, in steps of 0.05 m/s (up to 0.30 m/s)
  Left / Right   turn left / right, in steps of 0.5 rad/s (up to 2 rad/s)
  = / -          body taller / lower (leg angle in 5 deg steps, within the policy's driving range)
                 (no effect on a policy trained with the legs held level, such as ppo_real1_d)
  Space          stop
  Backspace      put the robot back at the start (a new random robot with --dr)
Mouse: push it by double-clicking the body, then holding Ctrl and dragging with the right mouse button.
"""
import argparse
import math
import sys
import time

import mujoco
import numpy as np

from policy_np import NumpyPolicy
from wheel_leg_env import DEG, WheelLegEnv, config_from_meta

KEY_SPACE, KEY_BACKSPACE, KEY_RIGHT, KEY_LEFT, KEY_DOWN, KEY_UP = 32, 259, 262, 263, 264, 265
KEY_MINUS, KEY_EQUAL, KEY_KP_SUB, KEY_KP_ADD = 45, 61, 333, 334
V_STEP, V_MAX, W_STEP, W_MAX = 0.05, 0.30, 0.5, 2.0
H_STEP = 5 * DEG


class Keys:
    def __init__(self, stand, low, high):
        self.stand, self.low, self.high = stand, low, high
        self.v = self.w = 0.0
        self.h = stand
        self.reset = False

    def __call__(self, code):          # runs on the viewer's thread: only set numbers
        if code == KEY_UP:
            self.v = min(round(self.v + V_STEP, 2), V_MAX)
        elif code == KEY_DOWN:
            self.v = max(round(self.v - V_STEP, 2), -V_MAX)
        elif code == KEY_LEFT:
            self.w = min(round(self.w + W_STEP, 2), W_MAX)
        elif code == KEY_RIGHT:
            self.w = max(round(self.w - W_STEP, 2), -W_MAX)
        elif code in (KEY_EQUAL, KEY_KP_ADD):
            self.h = min(self.h + H_STEP, self.high)
        elif code in (KEY_MINUS, KEY_KP_SUB):
            self.h = max(self.h - H_STEP, self.low)
        elif code == KEY_SPACE:
            self.v = self.w = 0.0
        elif code == KEY_BACKSPACE:
            self.reset = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('policy')
    ap.add_argument('--dr', action='store_true', help='randomised robot')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    import mujoco.viewer
    pol = NumpyPolicy(a.policy)
    env = WheelLegEnv(config_from_meta(pol.meta, randomize=a.dr, obs_noise=True, pushes=False, p_random_start=0.0,
                                       episode_s=math.inf, foot_terminates=False))
    low, high = (env.cfg.hip_stand,) * 2 if env.cfg.legs_fixed else (env.cfg.hip_low, env.cfg.hip_high)
    keys, seed = Keys(env.cfg.hip_stand, low, high), a.seed      # legs held level: the height keys do nothing
    obs, _ = env.reset(seed=seed)
    env.set_commands(0.0, 0.0, keys.h)
    m, d = env.model, env.data
    try:
        viewer = mujoco.viewer.launch_passive(m, d, key_callback=keys)
    except RuntimeError as e:
        sys.exit('%s\nStart it with mjpython instead of python (see the top of play.py).' % e)
    print(__doc__)
    fell, info = False, {'vx': 0.0, 'wz': 0.0, 'hip': keys.stand, 'tilt': 0.0, 'tau_hip': 0.0}
    with viewer as v:
        v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        v.cam.trackbodyid = env.base
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 0.75, 140.0, -15.0
        wall0, sim0 = time.perf_counter(), d.time
        while v.is_running():
            with v.lock():
                if keys.reset:
                    keys.reset, seed = False, seed + 1
                    keys.v = keys.w = 0.0
                    keys.h = keys.stand
                    obs, _ = env.reset(seed=seed)
                    fell = False
                    wall0, sim0 = time.perf_counter(), d.time
                env.set_commands(keys.v, keys.w, keys.h)
                target = sim0 + (time.perf_counter() - wall0)
                n = 0
                while d.time < target and n < 5:
                    obs, _, term, _, info = env.step(pol(obs))
                    fell |= term
                    n += 1
                if d.time < target - 0.05:            # cannot keep up: run slower than real time
                    wall0, sim0 = time.perf_counter(), d.time
            v.sync()
            state = ('FALLEN - Backspace resets\n' if fell else '') + (
                'speed  %+.2f m/s  (set %+.2f)\nturn   %+.1f rad/s (set %+.1f)\nlegs   %+.0f deg (set %+.0f)\n'
                'tilt   %.0f deg   hip torque %.2f N m' % (info['vx'], keys.v, info['wz'], keys.w,
                                                         math.degrees(info['hip']), math.degrees(keys.h),
                                                         math.degrees(info['tilt']), info['tau_hip']))
            v.set_texts([(None, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, state,
                          'Up/Down speed   Left/Right turn\n= / - height   Space stop\nBackspace reset%s'
                          % ('  (new random robot)' if a.dr else ''))])
            time.sleep(0.002)


if __name__ == '__main__':
    main()
