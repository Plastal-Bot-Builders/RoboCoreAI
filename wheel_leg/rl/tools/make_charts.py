"""Charts for the documentation (rl/media/chart_*_{light,dark}.png): the first network (run c) from its training log and
evaluation, and the third network (run e) from its pass test (chart_shake, chart_play).

    uv run --no-project --python 3.12 --with-requirements requirements.txt --with matplotlib python tools/make_charts.py

Static PNGs for GitHub, each in a light and a dark version (the README swaps them with <picture>). Palette: categorical
slot 1 (blue) = the learned policy, slot 2 (orange) = the reference LQR, slot 3 (aqua, always labelled) = the robot's own
program; checked for colour-blind readers in both modes. The full numbers are in docs/results.md, so the charts label selectively.
"""
import csv
import json
import math
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RL = os.path.dirname(HERE)
sys.path.insert(0, RL)
MEDIA = os.path.join(RL, 'media')
RUN = os.path.join(RL, 'runs', 'ppo_v3_c')

THEMES = {
    'light': dict(surface='#fcfcfb', ink='#0b0b0b', ink2='#52514e', muted='#898781', grid='#e1e0d9', base='#c3c2b7',
                  ppo='#2a78d6', lqr='#eb6834', fw='#1baf7a'),
    'dark': dict(surface='#1a1a19', ink='#f0efec', ink2='#c3c2b7', muted='#898781', grid='#2c2c2a', base='#383835',
                 ppo='#3987e5', lqr='#d95926', fw='#199e70'),
}
plt.rcParams['font.family'] = ['Helvetica Neue', 'Helvetica', 'Arial', 'DejaVu Sans']
DPI = 200


def figure(t, w=8.0, h=4.2):
    fig = plt.figure(figsize=(w, h), dpi=DPI, facecolor=t['surface'])
    return fig


def style_axes(ax, t, xgrid=True, ygrid=False):
    ax.set_facecolor(t['surface'])
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(t['base'])
        ax.spines[s].set_linewidth(1)
    ax.tick_params(colors=t['muted'], labelsize=8, length=0, pad=6)
    if xgrid:
        ax.grid(axis='x', color=t['grid'], linewidth=0.6)
    if ygrid:
        ax.grid(axis='y', color=t['grid'], linewidth=0.6)
    ax.set_axisbelow(True)


def title(fig, t, text, sub=None, y=0.955):
    fig.text(0.035, y, text, color=t['ink'], fontsize=12.5, fontweight='bold', va='top')
    if sub:
        fig.text(0.035, y - 0.065, sub, color=t['ink2'], fontsize=8.5, va='top')


def legend(fig, t, items, x=0.965, y=0.955):
    """Right-aligned row of rounded swatches + labels at the title's height."""
    for label, color in reversed(items):
        txt = fig.text(x, y - 0.012, label, color=t['ink2'], fontsize=8.5, va='top', ha='right')
        fig.canvas.draw()
        bb = txt.get_window_extent().transformed(fig.transFigure.inverted())
        fw, fh = fig.get_figwidth(), fig.get_figheight()
        sw, sh = 0.11 / fw, 0.11 / fh                      # 0.11 in square swatch, whatever the figure's shape
        cy = 0.5 * (bb.y0 + bb.y1)
        fig.patches.append(FancyBboxPatch((bb.x0 - 0.06 / fw - sw, cy - sh / 2), sw, sh,
                                          boxstyle='round,pad=0,rounding_size=%g' % (0.02 / fw), mutation_aspect=fw / fh,
                                          transform=fig.transFigure, facecolor=color, edgecolor='none', figure=fig))
        x = bb.x0 - 0.06 / fw - sw - 0.22 / fw


def hbar(ax, y, value, height, color, t, r_px=4):
    """Horizontal bar from 0 with a rounded data end and a square baseline end."""
    if value <= 0:
        return
    fig = ax.figure
    fig.canvas.draw()
    bbox = ax.get_window_extent()
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    xpp, ypp = (x1 - x0) / bbox.width, abs(y1 - y0) / bbox.height
    r = min(r_px * xpp * DPI / 72 * 0.75, value / 2)
    ax.add_patch(FancyBboxPatch((0, y - height / 2), value, height, boxstyle='round,pad=0,rounding_size=%g' % r,
                                mutation_aspect=ypp / xpp, facecolor=color, edgecolor='none', zorder=3))
    ax.add_patch(Rectangle((0, y - height / 2), min(r, value), height, facecolor=color, edgecolor='none', zorder=3))


# ------------------------------------------------------------------------------------------------ 1. learning curve
def load_progress():
    rows = list(csv.DictReader(open(os.path.join(RUN, 'progress.csv'))))
    steps = np.array([float(r['time/total_timesteps']) for r in rows]) / 1e6
    ep = np.array([float(r['rollout/ep_len_mean']) for r in rows]) * 0.01        # seconds of a 10 s episode
    ev = np.array([float(r['track/err_vx']) for r in rows])
    return steps, ep, ev


def smooth(x, n=9):
    k = np.ones(n) / n
    pad = np.pad(x, (n // 2, n - 1 - n // 2), mode='edge')
    return np.convolve(pad, k, mode='valid')


def chart_learning(t, mode):
    steps, ep, ev = load_progress()
    fig = figure(t, 8.0, 3.9)
    title(fig, t, 'How the first network learned', 'Training on 24 randomised robots at once. Rolling average of 9 updates; '
          'commands, pushes and randomisation get harder until 12 M steps.')
    for k, (ys, lab, lim) in enumerate(((smooth(ep), 'Seconds it stays up, per 10 s attempt', (0, 10.4)),
                                        (smooth(ev), 'Speed error while training (m/s RMS)', (0, 0.32)))):
        ax = fig.add_axes([0.06 + k * 0.49, 0.14, 0.4, 0.58])
        style_axes(ax, t, xgrid=False, ygrid=True)
        ax.axvspan(0, 12, color=t['grid'], alpha=0.45, lw=0, zorder=0)
        ax.text(6, lim[1] * 0.03, 'curriculum ramp', color=t['muted'], fontsize=7.5, ha='center', va='bottom')
        ax.plot(steps, ys, color=t['ppo'], lw=2, solid_capstyle='round', zorder=3)
        ax.set_xlim(0, 40)
        ax.set_ylim(*lim)
        ax.set_xlabel('Training steps (millions)', color=t['muted'], fontsize=8)
        ax.set_title(lab, color=t['ink2'], fontsize=9, loc='left', pad=8)
        ax.scatter([steps[-1]], [ys[-1]], s=22, color=t['ppo'], edgecolor=t['surface'], linewidth=1.5, zorder=4)
        ax.annotate(('%.1f s' % ys[-1]) if k == 0 else ('%.2f m/s' % ys[-1]), (steps[-1], ys[-1]), xytext=(-8, -16),
                    textcoords='offset points', ha='right', color=t['ink'], fontsize=8)
    fig.savefig(os.path.join(MEDIA, 'chart_learning_%s.png' % mode), facecolor=t['surface'])
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ 2./3. bars
def load_eval():
    return json.load(open(os.path.join(RUN, 'eval.json')))['randomised']


def grouped_hbars(t, mode, name, rows, key, xlim, xlabel, ttl, sub, fmt, label_when, h=0.34):
    fig = figure(t, 8.0, 0.36 * len(rows) + 1.55)
    title(fig, t, ttl, sub, y=1 - 0.24 / fig.get_figheight())
    legend(fig, t, [('Learned policy (PPO)', t['ppo']), ('Reference LQR', t['lqr'])], y=1 - 0.24 / fig.get_figheight())
    top = 1 - 1.0 / fig.get_figheight()
    ax = fig.add_axes([0.30, 0.42 / fig.get_figheight(), 0.66, top - 0.42 / fig.get_figheight()])
    style_axes(ax, t)
    ax.set_xlim(*xlim)
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], color=t['ink2'], fontsize=8.5)
    ax.spines['left'].set_visible(False)
    ax.axvline(0, color=t['base'], lw=1, zorder=4)
    ax.set_xlabel(xlabel, color=t['muted'], fontsize=8)
    gap = 0.03                                             # ~2 px surface gap between the pair
    for i, (lab, ppo, lqr) in enumerate(rows):
        for v, dy, c in ((ppo, -(h / 2 + gap / 2), t['ppo']), (lqr, h / 2 + gap / 2, t['lqr'])):
            if v is None or (isinstance(v, float) and math.isnan(v)):
                ax.text(xlim[0] + 0.01 * (xlim[1] - xlim[0]), i + dy, 'fell on every robot', color=t['muted'], fontsize=7, va='center')
                continue
            hbar(ax, i + dy, v, h, c, t)
            if label_when(v, c == t['ppo']):
                ax.text(v + 0.012 * (xlim[1] - xlim[0]), i + dy, fmt(v), color=t['ink'], fontsize=7.5, va='center')
    fig.savefig(os.path.join(MEDIA, '%s_%s.png' % (name, mode)), facecolor=t['surface'])
    plt.close(fig)


def chart_survival(t, mode):
    e = load_eval()
    rows = [(k.replace('-38', '−38°').replace('+38', '+38°'), 100 * v['PPO']['survival'], 100 * v['LQR']['survival']) for k, v in e.items()]
    grouped_hbars(t, mode, 'chart_survival', rows, 'survival', (0, 108), 'Robots that stay up (%)',
                  'Stays up on 20 randomised robots', 'Masses, centre of mass, motors, servos, friction, delays and sensor '
                  'bias all vary. Labels show results under 100 %.', lambda v: '%.0f %%' % v, lambda v, is_ppo: v < 99.5)


def chart_tracking(t, mode):
    e = load_eval()
    keep = ['drive 0.30', 'reverse 0.30', 'drive 0.30 + turn 2.0', 'stop from 0.30', 'low -38 + drive 0.20',
            'low -38 drive, then stop and rise', 'high +38 + drive 0.30', 'height sweep']
    rows = [(k.replace('-38', '−38°').replace('+38', '+38°'), e[k]['PPO']['rms_v'], e[k]['LQR']['rms_v']) for k in keep if k in e]
    grouped_hbars(t, mode, 'chart_tracking', rows, 'rms_v', (0, 0.082), 'Speed error (m/s RMS, lower is better)',
                  'Follows the speed command more closely', 'Average over the 20 randomised robots that stayed up. '
                  'Labels show the learned policy.', lambda v: '%.3f' % v, lambda v, is_ppo: is_ppo)


# ------------------------------------------------------------------------------------------------ 4. speed trace
def trace_data():
    import mujoco
    import evaluate as E
    from policy_np import NumpyPolicy
    from wheel_leg_env import WheelLegEnv, config_from_meta
    pol = NumpyPolicy(os.path.join(RUN, 'policy.npz'))
    base = config_from_meta(pol.meta)
    segs = [(1.0, 0.0, 0.0), (3.5, 0.30, 0.0), (3.0, 0.0, 0.0)]
    env = WheelLegEnv(E.eval_config(False, base))
    env.external_force = np.zeros(3)
    obs, _ = env.reset(seed=0)
    T, ref, ppo = [], [], []
    t = 0.0
    for dur, vx, wz in segs:
        env.set_commands(vx, wz, base.hip_stand)
        for _ in range(int(round(dur / env.dt))):
            obs, _, _, _, info = env.step(pol(obs))
            t += env.dt
            T.append(t); ref.append(env.ref[0]); ppo.append(info['vx'])
    env.external_force = None
    env.reset(seed=0)
    m, d = env.model, env.data
    E.view.GAINS = E.gains_path(base.model)
    drv = E.view.Driver(m)
    lqr = []
    for dur, vx, wz in segs:
        drv.v_cmd, drv.w_cmd, drv.h_cmd = vx, wz, base.hip_stand
        for _ in range(int(round(dur / env.dt))):
            for _ in range(env.n_sub):
                drv(m, d)
                mujoco.mj_step(m, d)
            lqr.append(env.truth()['vx'])
    return np.array(T), np.array(ref), np.array(ppo), np.array(lqr)


def chart_trace(t, mode, data):
    T, ref, ppo, lqr = data
    fig = figure(t, 8.0, 3.6)
    title(fig, t, 'Speed command: 0.3 m/s, then stop', 'The nominal robot. Both controllers follow the same ramped '
          'command (0.5 m/s²); the learned policy holds it more tightly.')
    legend(fig, t, [('Learned policy (PPO)', t['ppo']), ('Reference LQR', t['lqr'])])
    ax = fig.add_axes([0.08, 0.15, 0.82, 0.58])
    style_axes(ax, t, xgrid=False, ygrid=True)
    ax.plot(T, ref, color=t['ink2'], lw=1.2, ls=(0, (4, 3)), zorder=2)
    ax.plot(T, lqr, color=t['lqr'], lw=2, zorder=3)
    ax.plot(T, ppo, color=t['ppo'], lw=2, zorder=4)
    ax.set_xlim(0, T[-1])
    ax.set_ylim(-0.06, 0.4)
    ax.set_xlabel('Time (s)', color=t['muted'], fontsize=8)
    ax.set_ylabel('Forward speed (m/s)', color=t['muted'], fontsize=8)
    k = int(np.searchsorted(T, 4.85))                      # direct labels in clear space beside each line
    ax.text(T[k] - 0.12, ref[k], 'command (ramped)', color=t['ink2'], fontsize=7.5, ha='right', va='center')
    j = int(np.argmax(lqr))
    ax.text(T[j], lqr[j] + 0.014, 'LQR', color=t['ink2'], fontsize=7.5, ha='center', va='bottom')
    ax.text(T[j], ppo[j] - 0.022, 'PPO', color=t['ink2'], fontsize=7.5, ha='center', va='top')
    fig.savefig(os.path.join(MEDIA, 'chart_trace_%s.png' % mode), facecolor=t['surface'])
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ 5./6. shake, third network
def verdict(name):
    return json.load(open(os.path.join(RL, 'pass_results', name)))['verdict']


MOVED = [('drive 0.20', 'Driving at 0.20 m/s'), ('turn 1.0', 'Turning at 1 rad/s'), ("recorded driving", 'Recorded driving')]


def chart_shake(t, mode):
    v = verdict('ppo_real2_e_check/e_play3.json')
    rows = [('Standing', v['ai_stand_shake_median'], v['firmware_stand_shake_median'])] + [
        (lab, v['moving'][k]['shake'], v['firmware_moving'][k]['shake']) for k, lab in MOVED]
    fig = figure(t, 8.0, 3.8)
    y = 1 - 0.24 / fig.get_figheight()
    title(fig, t, 'Calmer when it stands, rougher when it drives straight', y=y)
    fig.text(0.035, y - 0.075, 'Simulation: median of seven robots matched to the real one, with 3° of play at each wheel.', color=t['ink2'], fontsize=8.5, va='top')
    legend(fig, t, [('Third network', t['ppo']), ("Robot's own program", t['fw'])], y=y)
    ax = fig.add_axes([0.2, 0.14, 0.76, 0.62])
    style_axes(ax, t)
    ax.set_xlim(0, 24)
    at = [0, 1.35, 2.35, 3.35]                             # room for the limit's label above the moving tests
    ax.set_ylim(3.95, -0.55)
    ax.set_yticks(at)
    ax.set_yticklabels([r[0] for r in rows], color=t['ink2'], fontsize=8.5)
    ax.spines['left'].set_visible(False)
    ax.axvline(0, color=t['base'], lw=1, zorder=4)
    ax.set_xlabel('Front-to-back shake (degrees per second, lower is better)', color=t['muted'], fontsize=8)
    for i, (_, a, b) in zip(at, rows):
        for x, dy, c in ((a, -0.185, t['ppo']), (b, 0.185, t['fw'])):
            hbar(ax, i + dy, x, 0.34, c, t)
            ax.text(x + 0.28, i + dy, '%.0f' % x, color=t['ink'], fontsize=8, va='center')
    ax.plot([21, 21], [0.88, 3.78], color=t['ink'], lw=1.4, ls=(0, (4, 3)), zorder=5)
    ax.text(21, 0.8, 'limit while moving: 21', color=t['ink2'], fontsize=7.5, ha='center', va='bottom')
    fig.savefig(os.path.join(MEDIA, 'chart_shake_%s.png' % mode), facecolor=t['surface'])
    plt.close(fig)


def chart_play(t, mode):
    """Shake while driving against the play at each wheel: the second network (grey: replaced), the third, the program."""
    play = [0, 1.5, 3, 4.5]
    get = lambda run, k: [verdict('ppo_real2_e_check/%s_play%g.json' % (run, x))[k]['drive 0.20']['shake'] for x in play]
    lines = [('Second network', get('d', 'moving'), t['muted']), ('Third network', get('e', 'moving'), t['ppo']),
             ("Robot's own program", get('e', 'firmware_moving'), t['fw'])]
    fig = figure(t, 8.0, 3.8)
    y = 1 - 0.24 / fig.get_figheight()
    title(fig, t, 'The more play in the wheels, the more it shakes', y=y)
    fig.text(0.035, y - 0.075, 'Simulation: driving at 0.20 m/s, median of seven robots matched to the real one.', color=t['ink2'], fontsize=8.5, va='top')
    ax = fig.add_axes([0.08, 0.14, 0.68, 0.64])
    style_axes(ax, t, xgrid=False, ygrid=True)
    ax.set_xlim(0, 4.62)
    ax.set_ylim(0, 27)
    ax.axvspan(1.5, 4.5, color=t['grid'], alpha=0.45, lw=0, zorder=0)
    ax.text(3.0, 0.5, 'estimate for the real robot', color=t['ink2'], fontsize=7.5, ha='center', va='bottom')
    ax.axhline(21, color=t['ink'], lw=1.4, ls=(0, (4, 3)), zorder=2)
    ax.text(0.06, 21.4, 'limit: 21', color=t['ink2'], fontsize=7.5, va='bottom')
    for lab, ys, c in lines:
        ax.plot(play, ys, color=c, lw=2, solid_capstyle='round', zorder=3)
        ax.scatter(play, ys, s=34, color=c, edgecolor=t['surface'], linewidth=1.5, zorder=4, clip_on=False)
        ax.annotate('%s: %.0f' % (lab, ys[-1]), (play[-1], ys[-1]), xytext=(12, 0), textcoords='offset points',
                    color=t['ink'], fontsize=8.5, va='center', annotation_clip=False)
    ax.set_xticks(play)
    ax.set_xticklabels(['0°', '1.5°', '3°', '4.5°'])
    ax.set_xlabel('Play at each wheel', color=t['muted'], fontsize=8)
    ax.set_ylabel('Shake (degrees per second)', color=t['muted'], fontsize=8)
    fig.savefig(os.path.join(MEDIA, 'chart_play_%s.png' % mode), facecolor=t['surface'])
    plt.close(fig)


def main():
    os.makedirs(MEDIA, exist_ok=True)
    if sys.argv[1:] == ['shake']:                          # only the charts of the third network
        for mode, t in THEMES.items():
            chart_shake(t, mode)
            chart_play(t, mode)
        return
    data = trace_data()
    for mode, t in THEMES.items():
        chart_learning(t, mode)
        chart_survival(t, mode)
        chart_tracking(t, mode)
        chart_trace(t, mode, data)
        chart_shake(t, mode)
        chart_play(t, mode)
    print('charts written to', os.path.relpath(MEDIA, RL))


if __name__ == '__main__':
    main()
