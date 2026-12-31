"""Render a captioned demo video of a trained policy driving a scripted course (needs ffmpeg on the PATH).

    uv run --no-project --python 3.12 --with mujoco --with numpy --with gymnasium --with pillow python demo_video.py runs/ppo_v2_a/policy.npz
    ... --dr --seed 3        a randomised robot instead of the nominal one
    ... --out path.mp4       default: demo.mp4 (or demo_dr.mp4) next to the policy

The policy runs exactly as in training and play.py: 100 Hz, noisy, delayed and quantised measurements. 1280x720, 50 fps.
"""
import argparse
import math
import os
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from policy_np import NumpyPolicy
from wheel_leg_env import WheelLegEnv, config_from_meta

# seconds, speed m/s, turn rad/s, leg angle ('S' stand, 'L' / 'H' bottom / top of the driving range), push N (1 s
# into the segment, along the heading), caption ({S} {L} {H} = those angles in degrees)
COURSE = [
    (3, 0.0, 0.0, 'S', 0.0, 'Balancing, legs at {S} deg'),
    (4, 0.0, 0.0, 'S', 2.0, 'A 2 N push for 0.1 s'),
    (4, 0.30, 0.0, 'S', 0.0, 'Forward at 0.30 m/s'),
    (4, 0.30, 2.0, 'S', 0.0, 'Forward 0.30 m/s while turning 2 rad/s'),
    (3, 0.0, 0.0, 'L', 0.0, 'Lowering the body (legs {L} deg)'),
    (4, 0.20, 0.0, 'L', 0.0, 'Driving low at 0.20 m/s'),
    (3, 0.0, 0.0, 'H', 0.0, 'Standing tall (legs {H} deg)'),
    (4, 0.0, 2.0, 'H', 0.0, 'Spinning on the spot, tall'),
    (3, -0.30, 0.0, 'S', 0.0, 'Reverse at 0.30 m/s'),
    (3, 0.0, 0.0, 'S', 0.0, 'Stop'),
]
W, H, FPS = 1280, 720, 50


def font(size):
    for f in ('/System/Library/Fonts/Helvetica.ttc', '/System/Library/Fonts/SFNS.ttf'):
        if os.path.exists(f):
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('policy')
    ap.add_argument('--dr', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out')
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(a.policy), 'demo_dr.mp4' if a.dr else 'demo.mp4')
    pol = NumpyPolicy(a.policy)
    env = WheelLegEnv(config_from_meta(pol.meta, randomize=a.dr, obs_noise=True, pushes=False, p_random_start=0.0,
                                       episode_s=math.inf, foot_terminates=False))
    leg = {'S': env.cfg.hip_stand, 'L': env.cfg.hip_low, 'H': env.cfg.hip_high}
    deg = {k: '%+.0f' % math.degrees(v) for k, v in leg.items()}
    env.external_force = np.zeros(3)
    obs, _ = env.reset(seed=a.seed)
    import mujoco
    renderer = mujoco.Renderer(env.model, H, W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = env.base
    cam.distance, cam.azimuth, cam.elevation = 0.65, 135.0, -14.0
    big, small = font(34), font(24)
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (W, H),
                           '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', out],
                          stdin=subprocess.PIPE)
    every = int(round(1.0 / (FPS * env.dt)))
    fell, info, frames = False, {}, 0
    for dur, vx, wz, hip, push, caption in COURSE:
        caption = caption.format(**deg)
        env.set_commands(vx, wz, leg[hip])
        for k in range(int(round(dur / env.dt))):
            t_seg = k * env.dt
            env.external_force = push * env.truth()['heading'] if push and 1.0 <= t_seg < 1.1 else np.zeros(3)
            obs, _, term, _, info = env.step(pol(obs))
            fell |= term
            if k % every:
                continue
            cam.azimuth += 0.04                          # slow orbit
            renderer.update_scene(env.data, camera=cam)
            img = Image.fromarray(renderer.render())
            dr = ImageDraw.Draw(img)
            dr.rectangle([0, 0, W, 64], fill=(20, 22, 26))
            dr.text((24, 14), caption + ('   (pushing)' if push and 1.0 <= t_seg < 1.1 else ''), font=big, fill=(240, 240, 240))
            dr.text((W - 330, 20), 'RoboCore wheel-leg %s - PPO' % env.cfg.model, font=small, fill=(232, 135, 41))
            tele = ('speed %+.2f m/s (set %+.2f)   turn %+.1f rad/s (set %+.1f)   legs %+.0f deg   tilt %.0f deg   '
                    'hip torque %.2f N m%s' % (info['vx'], vx, info['wz'], wz, math.degrees(info['hip']),
                                               math.degrees(info['tilt']), info['tau_hip'], '   FALLEN' if fell else ''))
            dr.rectangle([0, H - 48, W, H], fill=(20, 22, 26))
            dr.text((24, H - 38), tele, font=small, fill=(220, 220, 220))
            ff.stdin.write(np.asarray(img.convert('RGB')).tobytes())
            frames += 1
    ff.stdin.close()
    ff.wait()
    renderer.close()
    print('wrote %s: %d frames, %.0f s, fell during the course: %s' % (out, frames, frames / FPS, fell))


if __name__ == '__main__':
    main()
