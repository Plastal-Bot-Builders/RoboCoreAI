"""Make the documentation media in rl/media/ from trained policies (all simulation, studio look from render_kit).

    uv run --no-project --python 3.12 --with mujoco --with numpy --with gymnasium --with pillow python tools/make_media.py all
    ... make_media.py hero | as_built | push | turn | height | poses | anatomy | learning | failures | controller

Needs ffmpeg on the PATH. The policies run exactly as in training: 100 Hz, noisy, delayed, quantised sensing.
"""
import argparse
import glob
import math
import os
import shutil
import sys

import mujoco
import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
RL = os.path.dirname(HERE)
sys.path.insert(0, RL)
sys.path.insert(0, HERE)
from policy_np import NumpyPolicy  # noqa: E402
from render_kit import INK, ORANGE, RED, GREEN, Studio, add_arrow, add_geom, font, label, write_gif  # noqa: E402
from wheel_leg_env import WheelLegEnv, config_from_meta  # noqa: E402

MEDIA = os.path.join(RL, 'media')
BEST = os.path.join(RL, 'runs', 'ppo_v3_c', 'policy.npz')
THIRD = os.path.join(RL, 'runs', 'ppo_real2_e', 'best_policy.npz')
CONTROLLER_RENDER = os.path.expanduser('~/RoboCoreProjects/RoboCore/hardware/controller_v2/renders/web/robocore-controller-hero-front-white.jpg')


# ------------------------------------------------------------------------------------------------ simulation
def make_env(pol, randomize=False):
    env = WheelLegEnv(config_from_meta(pol.meta, randomize=randomize, obs_noise=True, pushes=False, p_random_start=0.0,
                                       episode_s=math.inf, foot_terminates=False))
    env.external_force = np.zeros(3)
    return env


def reset(env, seed=0, yaw_deg=0.0):
    """Reset, then turn the robot to a known heading (the observation does not depend on heading)."""
    obs, _ = env.reset(seed=seed)
    R = env.data.xmat[env.base].reshape(3, 3)
    pitch = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    env._set_attitude(pitch, math.radians(yaw_deg))
    mujoco.mj_forward(env.model, env.data)
    return obs


def leg(env, h):
    return {'S': env.cfg.hip_stand, 'L': env.cfg.hip_low, 'H': env.cfg.hip_high}[h] if isinstance(h, str) else math.radians(h)


def simulate(pol, env, obs, segments, push_t=1.0, push_len=0.1, after_fall_s=0.6):
    """Yield (t, segment index, info, qpos copy, push vector or None, fell) every control step.
    segments: (seconds, speed, turn rate, leg angle 'S'/'L'/'H'/deg, push N)."""
    t, fell_t = 0.0, None
    for i, (dur, vx, wz, h, push) in enumerate(segments):
        env.set_commands(vx, wz, leg(env, h))
        for k in range(int(round(dur / env.dt))):
            ts = k * env.dt
            f = None
            if push and push_t <= ts < push_t + push_len:
                f = push * env.truth()['heading']
            env.external_force = f if f is not None else np.zeros(3)
            act = pol(obs) if fell_t is None else np.zeros(4)
            obs, _, term, _, info = env.step(act)
            t += env.dt
            if term and fell_t is None:
                fell_t = t
            yield t, i, info, env.data.qpos.copy(), f, fell_t
            if fell_t is not None and t - fell_t >= after_fall_s:
                return


# ------------------------------------------------------------------------------------------------ overlays
def caption_bar(img, left, right=None, h=40, size=20):
    img = img.convert('RGBA')
    ov = Image.new('RGBA', img.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    dr.rectangle([0, img.size[1] - h, img.size[0], img.size[1]], fill=(255, 255, 255, 225))
    dr.text((14, img.size[1] - h / 2), left, font=font(size, True), fill=INK, anchor='lm')
    if right:
        dr.text((img.size[0] - 14, img.size[1] - h / 2), right, font=font(size - 3), fill=(90, 96, 108), anchor='rm')
    return Image.alpha_composite(img, ov)


def push_arrow(qpos_xyz, f, scale=0.05):
    def extra(scene):
        if f is not None:
            tip = np.array(qpos_xyz) + np.array([0, 0, 0.02])
            tail = tip - np.asarray(f) * scale
            add_arrow(scene, tail, tip, rgba=(0.9, 0.12, 0.12, 1.0), width=0.014)
    return extra


# ------------------------------------------------------------------------------------------------ scenes
def hero(pol):
    env = make_env(pol)
    obs = reset(env, 0, yaw_deg=0)
    st = Studio(env.cfg.model, 960, 540)
    segs = [(1.5, 0.0, 0.0, 'S', 0), (3.0, 0.30, 1.2, 'S', 0), (2.6, 0.12, 0.0, 'L', 0), (2.6, 0.0, 2.0, 'H', 0), (1.4, 0.0, 0.0, 'S', 0)]
    caps = ['Balancing on two wheels', 'Driving at 0.3 m/s and turning', 'Lowering the body while driving',
            'Standing tall and spinning on the spot', 'Back to the standing pose']
    frames, az = [], 120.0
    for t, i, info, q, f, fell in simulate(pol, env, obs, segs):
        if int(round(t / env.dt)) % 10:
            continue                                       # 10 fps
        az += 0.9
        st.follow(q, height=0.1, distance=0.46, azimuth=az, elevation=-11)
        img = Image.fromarray(st.render(q))
        img = caption_bar(img, caps[i], 'RoboCore wheel-leg robot  ·  learned controller (PPO)  ·  simulation')
        frames.append(np.asarray(img.convert('RGB')))
    n = write_gif(frames, os.path.join(MEDIA, 'hero.gif'), fps=10, width=600, colors=112)
    print('hero.gif', len(frames), 'frames', n // 1024, 'KB')


def as_built(pol, play=3.0, robot=5, start=100):
    """The third network on the robot as built: a practice robot matched to the real one, with 3 degrees of play."""
    import pass_test as P
    pol = NumpyPolicy(THIRD)
    opts = dict(mass=.595, kt=None, armature='scene', docs_setup=False, play=play, model='v4')
    env = P.make_env(pol.meta, robot, start, opts, P.PL_COPY, opts['mass'])
    env.external_force = np.zeros(3)
    obs, st = reset(env, start, yaw_deg=0), Studio('v4', 960, 540)
    jq = lambda m, n: int(m.joint(n).qposadr[0])
    names = [st.m.joint(i).name for i in range(st.m.njnt)]
    segs = [(1.6, 0, 0, 0, 0), (3.0, 0.20, 0, 0, 0), (1.4, 0, 0, 0, 0), (3.0, 0, 1.2, 0, 0), (3.0, 0.20, -0.8, 0, 0), (1.4, 0, 0, 0, 0)]
    caps = ['Standing', 'Driving at 0.20 m/s', 'Stopping', 'Turning on the spot', 'Driving a curve', 'Stopping']
    frames, az = [], 122.0
    for t, i, info, q, f, fell in simulate(pol, env, obs, segs):
        if int(round(t / env.dt)) % 10:
            continue                                       # 10 fps
        s = np.zeros(st.m.nq)                              # the studio copy has no play joints: add the play to the wheel's angle
        for n in names:
            w = 7 if st.m.joint(n).type[0] == mujoco.mjtJoint.mjJNT_FREE else 1
            s[jq(st.m, n):jq(st.m, n) + w] = q[jq(env.model, n):jq(env.model, n) + w]
        for side in 'rl':
            s[jq(st.m, 'wheel_%s_joint' % side)] += q[jq(env.model, 'play_' + side)]
        az += 0.35
        st.follow(s, height=0.085, distance=0.44, azimuth=az, elevation=-10)
        img = caption_bar(Image.fromarray(st.render(s)), caps[i], 'RoboCore wheel-leg robot as built  ·  third network  ·  simulation')
        frames.append(np.asarray(img.convert('RGB')))
    n = write_gif(frames, os.path.join(MEDIA, 'as_built.gif'), fps=10, width=600, colors=112)
    print('as_built.gif', len(frames), 'frames', n // 1024, 'KB', 'fell' if fell else 'stayed up')


def push(pol):
    env = make_env(pol)
    obs = reset(env, 0, yaw_deg=0)
    st = Studio(env.cfg.model, 640, 480)
    frames, q0 = [], env.data.qpos.copy()
    for t, i, info, q, f, fell in simulate(pol, env, obs, [(4.0, 0.0, 0.0, 'S', 2.0)]):
        if int(round(t / env.dt)) % 5:
            continue                                       # 20 fps
        st.look([q0[0] + 0.05, q0[1], 0.1], distance=0.55, azimuth=90, elevation=-6)   # fixed side view: it rolls, then returns
        st.sync(q)
        img = Image.fromarray(st.render(q, push_arrow(st.d.xpos[st.base].copy(), f)))
        txt = '2 N push for 0.1 s' if f is not None else ('Recovering' if 1.1 <= t < 2.2 else 'Standing')
        frames.append(np.asarray(caption_bar(img, txt, 'push recovery').convert('RGB')))
    n = write_gif(frames, os.path.join(MEDIA, 'push.gif'), fps=20, width=480, colors=128)
    print('push.gif', len(frames), 'frames', n // 1024, 'KB')


def turn(pol):
    env = make_env(pol)
    obs = reset(env, 0, yaw_deg=0)
    st = Studio(env.cfg.model, 640, 480)
    trail, frames = [], []
    for t, i, info, q, f, fell in simulate(pol, env, obs, [(1.0, 0.0, 0.0, 'S', 0), (6.0, 0.30, 2.0, 'S', 0)]):
        if int(round(t / env.dt)) % 2 == 0:
            trail.append(q[:2].copy())
        if int(round(t / env.dt)) % 5:
            continue

        def extra(scene, tr=list(trail)):
            for p in tr[-160:]:
                add_geom(scene, mujoco.mjtGeom.mjGEOM_SPHERE, [0.004, 0, 0], [p[0], p[1], 0.002], rgba=(0.91, 0.53, 0.16, 0.9))
        st.look([0.0, 0.15, 0.05], distance=0.85, azimuth=200, elevation=-48)
        img = Image.fromarray(st.render(q, extra))
        txt = 'Driving 0.3 m/s while turning 2 rad/s' if i == 1 else 'Standing'
        frames.append(np.asarray(caption_bar(img, txt, 'speed + turn tracking').convert('RGB')))
    n = write_gif(frames, os.path.join(MEDIA, 'turn.gif'), fps=20, width=480, colors=128)
    print('turn.gif', len(frames), 'frames', n // 1024, 'KB')


def height(pol):
    env = make_env(pol)
    obs = reset(env, 0, yaw_deg=0)
    st = Studio(env.cfg.model, 640, 480)
    frames = []
    for t, i, info, q, f, fell in simulate(pol, env, obs, [(2.6, 0.0, 0.0, 'L', 0), (3.0, 0.0, 0.0, 'H', 0), (1.6, 0.0, 0.0, 'S', 0)]):
        if int(round(t / env.dt)) % 8:
            continue
        st.look([q[0], q[1], 0.1], distance=0.46, azimuth=90, elevation=-4)
        img = Image.fromarray(st.render(q))
        frames.append(np.asarray(caption_bar(img, 'Legs at %+.0f°' % math.degrees(info['hip']), 'body height while balancing').convert('RGB')))
    n = write_gif(frames, os.path.join(MEDIA, 'height.gif'), fps=12.5, width=480, colors=112)
    print('height.gif', len(frames), 'frames', n // 1024, 'KB')


def settle(pol, env, h, seconds=2.5, seed=0, yaw_deg=0):
    obs = reset(env, seed, yaw_deg)
    q = None
    for t, i, info, q, f, fell in simulate(pol, env, obs, [(seconds, 0.0, 0.0, h, 0)]):
        pass
    return q, info


def poses(pol):
    env = make_env(pol)
    st = Studio(env.cfg.model, 520, 560)
    tiles = []
    for h, name in (('L', 'Low'), ('S', 'Standing'), ('H', 'Tall')):
        q, info = settle(pol, env, h, yaw_deg=0)
        st.look([q[0], q[1], 0.09], distance=0.4, azimuth=90, elevation=-3)
        img = Image.fromarray(st.render(q))
        img = label(img, '%s: legs %+.0f°' % (name, math.degrees(info['hip'])), (260, 525), size=24, bold=True, anchor='mm')
        tiles.append(img.convert('RGB'))
    out = Image.new('RGB', (sum(t.size[0] for t in tiles), tiles[0].size[1]), 'white')
    x = 0
    for t in tiles:
        out.paste(t, (x, 0))
        x += t.size[0]
    out.save(os.path.join(MEDIA, 'poses.png'), optimize=True)
    print('poses.png', out.size)


def anatomy(pol):
    env = make_env(pol)
    q, info = settle(pol, env, 'S', seconds=2.0, yaw_deg=0)
    st = Studio(env.cfg.model, 1600, 1000)
    st.look([q[0], q[1] - 0.005, 0.085], distance=0.42, azimuth=128, elevation=-16)
    img = Image.fromarray(st.render(q))
    m, d = st.m, st.d

    def at(body, local):
        return d.xpos[m.body(body).id] + d.xmat[m.body(body).id].reshape(3, 3) @ np.asarray(local)
    eye = 0.5 * (np.array(st.r.scene.camera[0].pos) + np.array(st.r.scene.camera[1].pos))
    side = min('rl', key=lambda s: np.linalg.norm(at('wheel_' + s, [0, 0, 0]) - eye))      # label the side nearer the camera
    sy = -1 if side == 'r' else 1
    pts = {
        'RoboCore V2 controller\nESP32-S3 + LSM6DSOX motion sensor': at('base_link', [0.0, 0.0, 0.052]),
        'MG90S hip servo\n(one per leg)': at('crank_' + side, [0, 0, 0]),
        'Parallelogram links (45 mm)\nkeep the motor box level': 0.5 * (at('crank_' + side, [0, 0, 0]) + at('shin_' + side, [0, 0, 0])),
        'DG01D-E gearmotor with encoder\nin the motor box': at('shin_' + side, [0.03, sy * 0.014, -0.02]),
        'Ø80 mm wheel': at('wheel_' + side, [0, sy * 0.006, 0.0]),
    }                                                       # (the tail skid is hidden from this side: see poses.png)
    uv = dict(zip(pts, st.project(list(pts.values()))))
    img = img.convert('RGBA')
    dr = ImageDraw.Draw(img)
    W, H = img.size
    places = {}                                             # labels in the side margins, level with their part
    cx = np.mean([u for u, v in uv.values()])
    left = sorted([k for k in uv if uv[k][0] <= cx], key=lambda k: uv[k][1])
    right = sorted([k for k in uv if uv[k][0] > cx], key=lambda k: uv[k][1])
    for col, x in ((left, 70), (right, W - 70)):
        y = 60.0
        for k in col:
            y = min(max(uv[k][1], y + 105), H - 80)
            places[k] = (x, y)
    f = font(30, True)
    for k, (u, v) in uv.items():
        lx, ly = places[k]
        anchor = 'lm' if lx < W / 2 else 'rm'
        lines = k.split('\n')
        tw = max(dr.textlength(s, font=f if n == 0 else font(25)) for n, s in enumerate(lines))
        edge = lx + tw + 16 if anchor == 'lm' else lx - tw - 16
        dr.line([(edge, ly), (u, v)], fill=(232, 135, 41, 255), width=4)
        dr.ellipse([u - 8, v - 8, u + 8, v + 8], fill=(232, 135, 41, 255), outline=(255, 255, 255, 255), width=3)
        img = label(img, lines[0], (lx, ly - (14 if len(lines) > 1 else 0)), size=30, bold=True, anchor=anchor)
        if len(lines) > 1:
            img = label(img, lines[1], (lx, ly + 22), size=25, fill=(70, 76, 88), bg=(255, 255, 255, 0), pad=0, anchor=anchor)
        dr = ImageDraw.Draw(img)
    img.convert('RGB').save(os.path.join(MEDIA, 'anatomy.png'), optimize=True)
    print('anatomy.png', img.size, 'side', side)


def panel_frames(pol, segments, seed, randomize, title, sub, size=(400, 330), yaw_deg=0, every=5, push_t=1.0):
    env = make_env(pol, randomize)
    obs = reset(env, seed, yaw_deg)
    st = Studio(env.cfg.model, *size)
    out = []
    for t, i, info, q, f, fell in simulate(pol, env, obs, segments, push_t=push_t):
        if int(round(t / env.dt)) % every:
            continue
        st.follow(q, height=0.09, distance=0.52, azimuth=60, elevation=-9)
        img = Image.fromarray(st.render(q, push_arrow(np.array([q[0], q[1], 0.12]), f)))
        img = label(img, title, (12, 14), size=19, bold=True)
        img = label(img, sub, (12, 46), size=15, fill=(80, 86, 98))
        if fell is not None:
            img = label(img, 'FELL', (size[0] - 14, 16), size=24, fill=(255, 255, 255), bg=(205, 45, 45, 235), bold=True, anchor='ra')
        out.append(np.asarray(img.convert('RGB')))
    return out


def tile(panel_lists, pad=6, cols=None):
    """Side by side (or a grid of `cols` columns); a panel that ended early holds its last frame."""
    cols = cols or len(panel_lists)
    n = max(len(p) for p in panel_lists)
    frames = []
    for k in range(n):
        cells = [p[min(k, len(p) - 1)] for p in panel_lists]
        h, w = cells[0].shape[:2]
        vgap, rows = np.full((h, pad, 3), 255, np.uint8), []
        for r in range(0, len(cells), cols):
            row = cells[r:r + cols] + [np.full((h, w, 3), 255, np.uint8)] * (cols - len(cells[r:r + cols]))
            rows.append(np.concatenate([x for c in row for x in (c, vgap)][:-1], axis=1))
        hgap = np.full((pad, rows[0].shape[1], 3), 255, np.uint8)
        frames.append(np.concatenate([x for r in rows for x in (r, hgap)][:-1], axis=0))
    return frames


def steps_of(path):
    return int(os.path.basename(path).split('_')[-2]) if 'checkpoints' in path else None


def learning(_pol):
    early = sorted(glob.glob(os.path.join(RL, 'runs', 'ppo_v3_early', 'checkpoints', 'ppo_*_steps.npz')), key=steps_of)
    # snapshots from runs/ppo_v3_early (same recipe as run c, checkpoints every 250k steps) plus run c's final policy;
    # on this scenario they fall at 0.6 s, 1.2 s and 3.7 s (after the push), and the final one completes it
    picks = [p for p in early if steps_of(p) in (249984, 1499904, 1999872)] or early[:3]
    picks = picks[:3] + [BEST]
    segs = [(2.0, 0.0, 0.0, 'S', 0), (2.5, 0.0, 0.0, 'S', 1.5), (3.0, 0.20, 0.0, 'S', 0)]
    panels = []
    for p in picks:
        pol = NumpyPolicy(p)
        steps = steps_of(p) or 40_000_000
        hours = steps * 0.01 / 3600
        title = 'After %s steps' % ('%.2g M' % (steps / 1e6))
        sub = '≈ %s of practice' % ('%.0f min' % (hours * 60) if hours < 1 else '%.0f h' % hours)
        panels.append(panel_frames(pol, segs, seed=3, randomize=False, title=title, sub=sub, size=(480, 340), push_t=1.0, every=10))
        print('  learning panel', title, len(panels[-1]), 'frames')
    frames = tile(panels, cols=2)
    n = write_gif(frames, os.path.join(MEDIA, 'learning.gif'), fps=10, colors=112)
    print('learning.gif', len(frames), 'frames', n // 1024, 'KB')


def find_failing_seed(pol, segments, seeds=range(1000, 1040)):
    for sd in seeds:
        env = make_env(pol, True)
        obs = reset(env, sd)
        fell = None
        for t, i, info, q, f, fell in simulate(pol, env, obs, segments, after_fall_s=0.0):
            pass
        if fell is not None:
            return sd
    return None


def failures(pol):
    a = [(1.0, 0.0, 0.0, 'S', 0), (3.0, 0.0, 0.0, 'S', 2.5)]
    b = [(2.0, 0.0, 0.0, 'H', 0), (6.0, 0.30, 0.0, 'H', 0)]
    sa, sb = find_failing_seed(pol, a), find_failing_seed(pol, b)
    print('  failing seeds: push 2.5 N ->', sa, '| tall drive ->', sb)
    pa = panel_frames(pol, a, sa, True, 'A 2.5 N push', 'too much for this policy (the LQR survives 80 %)', size=(480, 360), every=10)
    pb = panel_frames(pol, b, sb, True, 'Tall, driving at 0.3 m/s', 'centre of mass forward: speed creeps up, then it tips',
                      size=(480, 360), every=10)
    frames = tile([pa, pb])
    n = write_gif(frames, os.path.join(MEDIA, 'failures.gif'), fps=10, colors=112)
    print('failures.gif', len(frames), 'frames', n // 1024, 'KB')


def robot_cutout(pol):
    """The balancing robot on a transparent background, for banners and branding."""
    from render_kit import cutout
    env = make_env(pol)
    q, info = settle(pol, env, 28.0, seconds=3.0, yaw_deg=0)
    img = cutout(env.cfg.model, q, [q[0], q[1], 0.085], size=1400, distance=0.42, azimuth=128, elevation=-10)
    box = img.getbbox()
    pad = 30
    img = img.crop((max(0, box[0] - pad), max(0, box[1] - pad), min(img.width, box[2] + pad), min(img.height, box[3] + pad)))
    img.save(os.path.join(MEDIA, 'robot_cutout.png'), optimize=True)
    print('robot_cutout.png', img.size)


def controller(_pol):
    if os.path.exists(CONTROLLER_RENDER):
        img = Image.open(CONTROLLER_RENDER).convert('RGB')
        img.thumbnail((1000, 1000))
        img.save(os.path.join(MEDIA, 'controller.jpg'), quality=88, optimize=True)
        print('controller.jpg', img.size)
    else:
        print('controller render not found:', CONTROLLER_RENDER)


SCENES = {'hero': hero, 'as_built': as_built, 'push': push, 'turn': turn, 'height': height, 'poses': poses, 'anatomy': anatomy,
          'learning': learning, 'failures': failures, 'controller': controller, 'cutout': robot_cutout}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('scenes', nargs='+', help='all, or any of: ' + ' '.join(SCENES))
    ap.add_argument('--policy', default=BEST)
    a = ap.parse_args()
    os.makedirs(MEDIA, exist_ok=True)
    pol = NumpyPolicy(a.policy)
    for s in (list(SCENES) if a.scenes == ['all'] else a.scenes):
        SCENES[s](pol)


if __name__ == '__main__':
    main()
