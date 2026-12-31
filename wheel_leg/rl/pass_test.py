"""The test that a network has to pass before it may go on the real wheel-leg robot.

The seven simulated robots fitted to the real robot's logs (table PL in the firmware's test/pretend.h), 20 starts
each, five tests with the legs held level: stand 6 s, a 1 N push, drive at 0.20 m/s then stop, turn at 1.0 rad/s, and
12 s of driving commands recorded on the real robot (firmware/test/real_drive.txt).
Pass = all of these:
  1. no falls and no tail-skid touches in any test;
  2. standing: no more front-back shake and no more left-right wag than the robot's own program (the firmware) on the
     same robots and starts;
  3. moving (drive, turn, recorded driving, each on its own): front-back shake under 21 deg/s (worst robot under 33) and
     left-right wag under 15 deg/s, the numbers of the firmware's own drive_test, "drives quietly".
  4. it does what it is told: average speed and turn rate within 15 % of the command.
Rules 3 and 4 were added later: run d passed the first version of this test, which scored shake only while
standing, and drove badly. A pass is still not the last word: watch it drive (play.py) before calling it good.

Standing shake = the spread (standard deviation) of the body's front-back turning speed, deg/s, from 1 s to 6 s; wag =
the same for its left-right turning speed. Moving, what is faster than about 2 times a second counts, so the lean and the
turn that driving needs are not shake. (drive_test.cpp counts from 5 times a second; run d's body rocks mostly at 4 to 5
times a second, so that would miss the biggest part. Its measure is kept in the results as fast_shake / fast_wag, to
compare with the real robot: its own program scored 30 and 38 on the recorded driving.)

    uv run --no-project --python 3.12 --with-requirements requirements.txt python pass_test.py runs/ppo_v3_c/policy.npz
    ... --firmware            also run the robot's own firmware on the same robots (compiles the firmware's test/robot3d.cpp and
                              drives it with a pretend phone, tools/fw_phone.cpp). About a minute the first time, then
                              kept in pass_results/firmware/ until the robots, options or firmware change
    ... --model v4            test on another body than the policy trained on (v4 = the robot as built, Fusion v91)
    ... --mass 0.6            robot weight, kg (default: the estimate, 0.595 for v4 and 0.575 for v3, until it is weighed)
    ... --kt 0.25             use the measured motor strength instead of each fitted robot's own
    ... --armature fit        gearbox inertia from each robot's fitted motor lag instead of the scene's 3e-4
    ... --armature 0.00021    a measured gearbox inertia, kg m^2 at the wheel (from a spin-up test)
    ... --play 0              this much free play at each wheel, in deg, in place of each fitted robot's own 8 to 9
                              deg. Those come from an early fit and are too large: use 3 (the best estimate), or 1.5 to 4.5
    ... --docs-setup          the setup of an earlier, separate check (sim_check.py), to compare with its numbers

How each fitted robot is built (columns of PL): strength = column 1 for both motors; top speed 26 rad/s (as in
pretend.h); free play = column 3 at each wheel; friction = column 4 on the right wheel and column 4 x column 11 on the
left; IMU late by column 2 rounded, minus 1 ms (the firmware sees its readings that late in pretend.h and control.py);
motor command 5 ms late with a 5 ms lag (pretend.h's plant); gearbox inertia 3e-4 kg m^2, the scene's and the one
pretend.h uses while the gears are engaged (--armature fit: column 5 x strength / top speed, from the fitted motor lag,
which makes the firmware shake 58 deg/s instead of 34 against 23 in pretend.h, so it is kept as a stress test only).
The body is the CAD model with the extra weight on the body. Columns 6 to 10 (inertia, height of
the weight, turning inertia, tyre grip, turning drag) belong to pretend.h's flat model and are not used here.
Each start draws its own small unknowns, the same for the AI and the firmware: body centre of mass +-3 mm, IMU tilt
+-1 deg, gyro offset, where each gear sits in its free play, the starting lean and heading.
Writes pass_results/<run>.json. Nothing here trains or changes a policy.
"""
import argparse
import ctypes
import glob
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import wheel_leg_env as E
from policy_np import NumpyPolicy

HERE = os.path.dirname(os.path.abspath(__file__))
FW_TEST = os.environ.get('ROBOCORE_FW_TEST', os.path.expanduser(
    '~/RoboCoreProjects/RoboCore_Right_Leg_Panel/firmware/test'))
# a copy of pretend.h (used only if the firmware folder is not here): strength N m, late ms, gear play deg,
# friction (share of strength), motor lag s, inertia, height of the weight, turning inertia, tyre grip, turning drag,
# right/left friction
PL_COPY = [[0.368, 4.2, 8.74, 0.107, 0.0116, 0.00010, 0.094, 0.00082, 0.0022, 0.7, 1.41],
           [0.450, 7.0, 8.33, 0.090, 0.0091, 0.00053, 0.094, 0.00040, 0.0098, 0.0, 1.45],
           [0.229, 4.1, 8.03, 0.121, 0.0088, 0.00010, 0.110, 0.00103, 0.0006, 4.9, 0.61],
           [0.303, 5.1, 9.00, 0.133, 0.0065, 0.00013, 0.110, 0.00188, 0.0052, 3.1, 1.48],
           [0.293, 5.4, 9.00, 0.122, 0.0098, 0.00010, 0.103, 0.00210, 0.0014, 2.3, 1.43],
           [0.256, 6.4, 8.45, 0.133, 0.0084, 0.00026, 0.097, 0.00168, 0.0015, 1.3, 1.42],
           [0.184, 11.6, 8.90, 0.167, 0.0065, 0.00147, 0.083, 0.00269, 0.0000, 12.1, 0.60]]
W0 = 26.0
TESTS = [('stand', [(6.0, 0.0, 0.0)]), ('push 1 N', [(5.0, 0.0, 0.0)]),
         ('drive 0.20', [(5.0, 0.20, 0.0), (3.0, 0.0, 0.0)]), ('turn 1.0', [(5.0, 0.0, 1.0)]), ("recorded driving", None)]
MOVING = ('drive 0.20', 'turn 1.0', "recorded driving")
MOVES_S = 12.0               # s of recorded driving per start (each start and robot takes another piece)
LIMIT_SHAKE, LIMIT_SHAKE_WORST, LIMIT_WAG = 21.0, 33.0, 15.0     # deg/s, from firmware/test/drive_test.cpp
WEIGHT = {'v3': 0.575}       # kg: the estimate for the robot as drawn; v4 already weighs its own estimate, 0.595
LIMIT_TRACK = 0.15           # share of the commanded speed or turn rate
FW_VERSION = 4               # raise when run_firmware or run_phone changes: throws the kept firmware results away
FW_PHONE_STARTS = 6          # the phone-driven firmware runs are long: at most this many starts per robot
# without the firmware folder: a square at full stick
MOVES_FALLBACK = ([[0.2, 0.0]] * 15 + [[0.0, 1.2]] * 10 + [[-0.2, 0.0]] * 15 + [[0.0, -1.2]] * 10) * 4
SHAKE_FROM = 1.0             # s: the shake window starts after the first second of standing
TILT_LIMIT = 0.7             # rad, as in training


def fitted_robots():
    path = os.path.join(FW_TEST, 'pretend.h')
    if os.path.exists(path):
        txt = open(path).read()
        blk = re.search(r'const double PL\[(\d+)\]\[(\d+)\]\s*=\s*\{(.*?)\};', txt, re.S)
        if blk:
            rows = re.findall(r'\{([^{}]*)\}', blk.group(3))
            pl = [[float(x) for x in r.split(',')] for r in rows]
            if len(pl) == int(blk.group(1)) and all(len(r) == int(blk.group(2)) for r in pl):
                return pl, path
    return PL_COPY, 'built-in copy (pretend.h not found)'


def robot_values(row, opts, model_mass):
    kt, late, play, fr, tm, asy = row[0], row[1], row[2], row[3], row[4], row[10]
    if opts.get('play') is not None:
        play = opts['play']
    if opts['kt']:
        kt = opts['kt']
    if opts['docs_setup']:       # sim_check.py: same friction both wheels, motor late by the IMU delay (max 9.9 ms)
        return dict(kt=kt, w0=W0, fric=[fr, fr], play_deg=[play, play], armature=3e-4, extra_kg=0.100,
                    delay_wheel_ms=min(late, 9.9), imu_ms=0, lag_ms=1e-4)
    arm = 3e-4 if opts['armature'] == 'scene' else tm * kt / W0 if opts['armature'] == 'fit' else float(opts['armature'])
    return dict(kt=kt, w0=W0, fric=[fr, fr * asy], play_deg=[play, play], armature=arm,
                extra_kg=opts['mass'] - model_mass, delay_wheel_ms=5.0, imu_ms=max(0, round(late) - 1), lag_ms=5.0)


def start_values(robot, start):
    """The small unknowns of one start: the same for the AI and the firmware."""
    r = np.random.default_rng(1000 * robot + start)
    return dict(com=list(r.uniform(-1, 1, 3) * 0.003), tilt_bias=list(r.uniform(-1, 1, 2) * E.DEG),
                gyro_bias=list(r.uniform(-0.01, 0.01, 3)), enc_offset=list(r.uniform(0, 2 * math.pi / E.ENC_COUNTS, 2)),
                hip_offset=[0.0, 0.0], hip_stuck=True)


def test_config(meta):
    """The policy's own observation and action settings, on the practice robots with the legs level."""
    p = meta.get('practice', {})
    return E.config_from_meta(meta, randomize=False, pushes=False, p_random_start=0.0, episode_s=math.inf,
                              foot_terminates=False, hip_stand=0.0, legs_fixed=bool(p.get('legs_fixed', False)),
                              gear_play_deg=(0.0, 9.0), imu_delay_ms=(1.0, 13.0), motor_lag_ms=(5.0, 5.0),
                              wheel_kt=(0.1, 0.45), wheel_w0=W0, wheel_friction=(0.1, 0.1), wheel_armature=(1.0, 1.0),
                              extra_mass_kg=(0.0, 0.1))


def make_env(meta, robot, start, opts, pl, model_mass):
    env = E.WheelLegEnv(test_config({**meta, 'model': opts.get('model', meta.get('model', 'v2'))}))
    env.fixed = {**robot_values(pl[robot], opts, model_mass), **start_values(robot, start)}
    if opts['docs_setup']:
        env.has_imu_delay = False
    return env


def recorded_driving():
    path = os.path.join(FW_TEST, 'real_drive.txt')
    if os.path.exists(path):
        return np.loadtxt(path).tolist()                 # speed m/s, turn rad/s, 10 a second
    return MOVES_FALLBACK


def segments(name, segs, robot, start, moves):
    """(seconds, speed, turn) pieces of a test. The recorded driving: a piece of the log, as drive_test.cpp picks them."""
    if segs is not None:
        return segs
    n, r = int(MOVES_S * 10), robot + 7 * start
    return [(0.1, *moves[(r * 253 + i) % len(moves)]) for i in range(n)]


def fast(rates, dt, lo=13):
    """RMS of everything faster than lo * 0.39 times a second, deg/s (rates in rad/s): lo 13 = 5 a second =
    drive_test.cpp's fast(), lo 6 = 2.3 a second = the moving tests here."""
    x = np.degrees(np.asarray(rates)[::int(round(0.02 / dt))])
    L = 128
    if len(x) <= L:
        return float('nan')
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(L) / L)
    p = [2 * np.sum(np.abs(np.fft.rfft((x[i:i + L] - x[i:i + L].mean()) * w)[lo:L // 2]) ** 2) / (L * L * 0.375)
         for i in range(0, len(x) - L, 64)]
    return float(np.sqrt(np.mean(p)))


def moving(name, rates, yaws, dt):
    """Shake and wag of a moving test, deg/s. Drive and turn: at the steady command, from 1 s to 5 s."""
    part = slice(None) if name.startswith('recorded') else slice(int(round(1.0 / dt)), int(round(5.0 / dt)))
    return dict(move_shake=fast(rates[part], dt, 6), move_wag=fast(yaws[part], dt, 6),
                fast_shake=fast(rates, dt), fast_wag=fast(yaws, dt))


def shake_of(rates, dt, t0):
    a = np.asarray(rates[int(round(t0 / dt)):])
    return math.degrees(float(np.std(a))) if len(a) > 2 else float('nan')


def reached(name, got):
    """Average speed (or turn rate) from 2 s into the command, as a share of the command; None for other tests."""
    i = {'drive 0.20': 0, 'turn 1.0': 1}.get(name)
    if i is None:
        return None
    x = [g[i] / g[i + 2] for g in got if g[i + 2] and g[4] >= 2.0]
    return float(np.mean(x)) if x else 0.0


def run_policy(job):
    pol_path, robot, start, opts, pl, model_mass = job
    moves = recorded_driving()
    pol = NumpyPolicy(pol_path)
    env = make_env(pol.meta, robot, start, opts, pl, model_mass)
    out = {}
    for name, segs in TESTS:
        env.external_force = np.zeros(3)
        obs, _ = env.reset(seed=start)
        sign = 1.0 if start % 2 == 0 else -1.0           # pushes alternate forward and backward
        fell = foot = False
        t, rates, yaws, pos, ev, ew, got = 0.0, [], [], [], [], [], []
        for dur, v, w in segments(name, segs, robot, start, moves):
            env.set_commands(v, w, 0.0)
            for k in range(int(round(dur / env.dt))):
                ts = k * env.dt
                head = env.truth()['heading']
                env.external_force = sign * 1.0 * head if name.startswith('push') and 1.0 <= ts < 1.1 else np.zeros(3)
                obs, _, _, _, info = env.step(pol(obs))
                s = env.truth()
                t += env.dt
                rates.append(env.data.qvel[env.v_root + 4])
                yaws.append(env.data.qvel[env.v_root + 5])
                got.append((info['vx'], info['wz'], v, w, ts))
                pos.append(env.data.qpos[:2].copy())
                ev.append(info['err_vx'])
                ew.append(info['err_wz'])
                foot |= bool(s['foot'])
                if s['tilt'] > TILT_LIMIT or s['bad']:
                    fell = True
                    break
            if fell:
                break
        pos = np.asarray(pos)
        out[name] = dict(up=not fell, foot=foot, t=round(t, 2),
                         shake=shake_of(rates, env.dt, 0.0 if opts['docs_setup'] else SHAKE_FROM),
                         wag=shake_of(yaws, env.dt, SHAKE_FROM), **moving(name, rates, yaws, env.dt),
                         reached=reached(name, got), roam_cm=100 * float(np.max(np.hypot(*(pos - pos[0]).T))),
                         err_vx=float(np.sqrt(np.mean(np.square(ev)))), err_wz=float(np.sqrt(np.mean(np.square(ew)))))
    return robot, start, out


def compile_firmware():
    lib = os.path.join(tempfile.mkdtemp(prefix='robot3d_'), 'robot3d.dylib')
    subprocess.check_call(['c++', '-std=c++17', '-O2', '-w', '-shared', '-fPIC', '-I', FW_TEST,
                           os.path.join(HERE, 'tools', 'fw_phone.cpp'), '-o', lib])
    return lib


class Board:
    """The board's code around one simulated robot, 1 ms at a time: same conventions as that check's control.py."""

    def __init__(self, lib0, meta, robot, start, opts, pl, model_mass):
        self.lib = lib0.replace('.dylib', '_%d_%d_%d.dylib' % (os.getpid(), robot, start))
        shutil.copy(lib0, self.lib)                      # the firmware is one robot, so every run loads a fresh copy
        self.fw = ctypes.CDLL(self.lib)
        self.fw.fw_ms.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_double]
        self.fw.fw_phone_ms.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_double]
        self.fw.phone_stick.argtypes = [ctypes.c_int, ctypes.c_float, ctypes.c_float]
        self.fw.fw_tell.argtypes = [ctypes.c_char_p]
        self.env = env = make_env(meta, robot, start, opts, pl, model_mass)
        env.reset(seed=start)
        m = env.model
        assert list(env.a_wheel) == [2, 3] and list(env.a_hip) == [0, 1]
        self.late = max(1, round(pl[robot][1]))          # readings queue: the firmware sees them late - 1 ms late
        self.motor_q = [] if opts['docs_setup'] else [(0.0, 0.0)] * 5      # pretend.h: motor command 5 ms late
        self.home = env.data.qpos[:7].copy()
        self.out = (ctypes.c_float * 12)()
        self.g_adr, self.a_adr = int(m.sensor('imu_gyro').adr[0]), int(m.sensor('imu_accel').adr[0])
        self.readings, self.held = [], True

    def look(self):
        self.fw.fw_out(self.out)
        return (self.out[0], self.out[1]), int(self.out[5])

    def move(self, mot):
        """One millisecond of the robot, then what the board feels: accelerometer (g), gyro (deg/s), counters."""
        import mujoco
        env, d = self.env, self.env.data
        if self.held:
            d.qpos[:7] = self.home
            d.qpos[2] += 0.0005
            d.qvel[:6] = 0
        self.motor_q.append(mot)
        d.ctrl[env.a_hip] = env.hip_offset
        d.ctrl[2], d.ctrl[3] = self.motor_q.pop(0)       # motor 1 = right wheel, + = forward
        mujoco.mj_step(env.model, d)
        acc = d.sensordata[self.a_adr:self.a_adr + 3].copy()
        gyr = d.sensordata[self.g_adr:self.g_adr + 3].copy()
        if self.held:                                    # held still: only gravity
            acc, gyr = d.xmat[env.base].reshape(3, 3)[2] * 9.81, np.zeros(3)
        tx, ty = env.tilt_bias
        acc = acc + np.array([ty * acc[2], -tx * acc[2], tx * acc[1] - ty * acc[0]])   # same IMU tilt as the AI's
        gyr = gyr + env.gyro_bias
        self.readings.append((np.r_[-acc[0], -acc[1], acc[2]] / 9.81, np.degrees(np.r_[-gyr[0], -gyr[1], gyr[2]])))
        if len(self.readings) > self.late:
            self.readings.pop(0)
        qr, ql = env.q_wheel
        enc = np.array([-d.qpos[qr] * E.ENC_COUNTS / 2 / math.pi, d.qpos[ql] * E.ENC_COUNTS / 2 / math.pi]).round()
        return self.readings[0][0].astype(np.float32), self.readings[0][1].astype(np.float32), enc.astype(np.int32)

    def down(self, s):
        tr = self.env.truth()
        return tr['foot'], s == 4 or tr['tilt'] > TILT_LIMIT or tr['bad']

    def close(self):
        os.remove(self.lib)


def run_firmware(job):
    """The firmware standing on the same robot and start: held upright until it balances, then let go for 6 s."""
    robot, start, opts = job[2], job[3], job[4]
    b = Board(*job)
    b.fw.fw_start(start + 1)
    d, v = b.env.data, b.env.v_root
    state, t0, rates, yaws, xy = 0, None, [], [], []
    fell = foot = False
    for ms in range(40000):
        mot, step = b.look()
        if b.held and state == 2 and step == 3:
            t0 = ms
        A, G, En = b.move(mot)                           # (still held for this last millisecond)
        if t0 == ms:
            b.held = False
        state = s = b.fw.fw_ms(A.ctypes.data, G.ctypes.data, En.ctypes.data, int(300 < ms < 450), 4.0)
        if not b.held:
            f, fell = b.down(s)
            foot |= bool(f)
            if fell:
                break
            rates.append(d.qvel[v + 4])
            yaws.append(d.qvel[v + 5])
            xy.append(d.qpos[:2].copy())
            if ms - t0 >= 6000:
                break
    b.close()
    if t0 is None:
        return robot, start, dict(up=False, started=False, foot=False, shake=float('nan'), wag=float('nan'),
                                  roam_cm=float('nan'), t=0)
    xy, t1 = np.asarray(xy), 0.0 if opts['docs_setup'] else SHAKE_FROM
    return robot, start, dict(up=not fell, started=True, foot=foot, t=round((ms - t0) / 1000, 2),
                              shake=shake_of(rates, 0.001, t1), wag=shake_of(yaws, 0.001, SHAKE_FROM),
                              roam_cm=100 * float(np.max(np.hypot(*(xy - xy[0]).T))) if len(xy) else float('nan'))


def run_phone(job):
    """The firmware driven by a pretend phone through the moving tests, one after the other, 3 s of standing between."""
    robot, start = job[2], job[3]
    b = Board(*job)
    b.fw.fw_phone_start(start + 1)
    d, v, moves, state, ms = b.env.data, b.env.v_root, recorded_driving(), 0, 0
    fell, out = False, {}

    def tick():
        nonlocal state, ms, fell
        A, G, En = b.move(b.look()[0])
        state = b.fw.fw_phone_ms(A.ctypes.data, G.ctypes.data, En.ctypes.data, 4.0)
        ms += 1
        if not b.held:
            fell = bool(b.down(state)[1])

    for _ in range(100):
        tick()
    b.fw.fw_tell(b'balance on')
    while state != 2 and ms < 20000:                     # held until it takes over (about 2 s), then let go at once:
        tick()                                           # held longer, its wheels run away and it stops itself
    started = state == 2
    b.held = False
    for name in MOVING if started else ():
        b.fw.phone_stick(1, 0.0, 0.0)
        for _ in range(3000):
            if not fell:
                tick()
        rates, yaws, got = [], [], []
        for dur, vx, wz in segments(name, dict(TESTS)[name], robot, start, moves):
            b.fw.phone_stick(1, vx, wz)
            for k in range(int(round(dur * 1000))):
                if fell:
                    break
                tick()
                rates.append(d.qvel[v + 4])
                yaws.append(d.qvel[v + 5])
                if k % 20 == 0:
                    tr = b.env.truth()
                    got.append((tr['vx'], tr['wz'], vx, wz, k / 1000))
        out[name] = dict(up=not fell, **moving(name, rates, yaws, 0.001), reached=reached(name, got))
    b.close()
    return robot, start, dict(started=started, **out)


def firmware_results(ex, jobs, meta, opts, starts, first_start):
    """The firmware on these robots: kept in pass_results/firmware/, because it does not depend on the policy."""
    h = hashlib.sha256(json.dumps([FW_VERSION, opts, starts, first_start, FW_PHONE_STARTS, MOVES_S], sort_keys=True).encode())
    scene = E.scene_path(meta['model'])
    for f in [scene, os.path.join(HERE, 'tools', 'fw_phone.cpp')] + sorted(
            f for pat in ('*.h', '*.cpp', 'real_drive.txt', '../v2_bringup/*.h', '../v2_bringup/*.ino')
            for f in glob.glob(os.path.join(FW_TEST, pat))):
        h.update(open(f, 'rb').read())
    path = os.path.join(HERE, 'pass_results', 'firmware', h.hexdigest()[:16] + '.json')
    if os.path.exists(path):
        print('firmware: kept results', os.path.relpath(path, HERE))
        r = json.load(open(path))
        return r['stand'], r['phone']
    lib = compile_firmware()
    fj = [(lib, meta) + j[1:] for j in jobs]
    phone = [ex.submit(run_phone, j) for j in fj if j[3] - first_start < FW_PHONE_STARTS]     # (long ones first)
    stand = list(ex.map(run_firmware, fj, chunksize=2))
    phone = [f.result() for f in phone]
    shutil.rmtree(os.path.dirname(lib))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump({'options': opts, 'starts': starts, 'first_start': first_start, 'stand': stand, 'phone': phone},
              open(path, 'w'))
    return stand, phone


def moving_scores(rows):
    """{test: shake, worst robot's shake, wag, share of the command reached} from [(robot, {test: result})]."""
    rms = lambda x: float(np.sqrt(np.nanmean(np.square(x)))) if len(x) and not np.all(np.isnan(x)) else float('nan')
    res = {}
    for name in MOVING:
        X = [(r, o[name]) for r, o in rows if name in o]
        by = [rms([x['move_shake'] for rr, x in X if rr == r]) for r in sorted({r for r, _ in X})]
        got = [x['reached'] for _, x in X if x['reached'] is not None]
        res[name] = dict(shake=rms([x['move_shake'] for _, x in X]), shake_worst_robot=float(np.nanmax(by)) if by else float('nan'),
                         wag=rms([x['move_wag'] for _, x in X]),
                         fast_shake=rms([x['fast_shake'] for _, x in X]), fast_wag=rms([x['fast_wag'] for _, x in X]),
                         reached=float(np.median(got)) if got else None)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('policy', help='policy.npz')
    ap.add_argument('--starts', type=int, default=20)
    ap.add_argument('--first-start', type=int, default=0, help='first start number; 100 or more gives fresh starts, '
                                                                    'not the ones used to pick a checkpoint')
    ap.add_argument('--firmware', action='store_true', help='also run the firmware on the same robots')
    ap.add_argument('--model', choices=sorted(E.MODELS))
    ap.add_argument('--mass', type=float, default=None, help='robot weight ready to run, kg (estimate until weighed)')
    ap.add_argument('--kt', type=float, help='measured motor strength N m (default: each fitted robot\'s own)')
    ap.add_argument('--armature', default='scene', help='scene (3e-4), fit (from each robot\'s motor lag) or a '
                                                        'measured value in kg m^2')
    ap.add_argument('--play', type=float, help='free play at each wheel, deg (default: each fitted robot\'s own, 8 to 9); '
                    '0 = firm wheels')
    ap.add_argument('--docs-setup', action='store_true', help='the setup of the earlier separate check')
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--out', help='results file (default pass_results/<run>.json)')
    a = ap.parse_args()
    opts = dict(mass=a.mass, kt=a.kt, armature=a.armature, docs_setup=a.docs_setup)
    if a.play is not None:
        opts['play'] = a.play
    pl, src = fitted_robots()
    import mujoco
    pol_path = os.path.abspath(a.policy)
    meta = NumpyPolicy(pol_path).meta
    if a.model:
        meta['model'] = opts['model'] = a.model          # another body than the one it trained on
    model_mass = float(mujoco.MjModel.from_xml_path(E.scene_path(meta['model'])).body_mass.sum())
    if a.mass is None:
        a.mass = opts['mass'] = WEIGHT.get(meta['model'], model_mass)
    jobs = [(pol_path, r, s, opts, pl, model_mass) for r in range(len(pl)) for s in range(a.first_start, a.first_start + a.starts)]
    print('robots: %d from %s; %d starts each; weight %.3f kg (model %.3f); %s' % (
        len(pl), 'pretend.h' if 'pretend.h' in src else src, a.starts,
        model_mass + 0.1 if a.docs_setup else a.mass, model_mass,
        'setup of the separate check' if a.docs_setup else 'gearbox inertia: ' + a.armature))
    with ProcessPoolExecutor(a.workers) as ex:
        ai = [ex.submit(run_policy, j) for j in jobs]
        fw, phone = firmware_results(ex, jobs, meta, opts, a.starts, a.first_start) if a.firmware else ([], [])
        ai = [f.result() for f in ai]

    res = {'policy': os.path.relpath(pol_path, HERE), 'robots_from': 'pretend.h table PL' if 'pretend.h' in src else src,
           'starts': a.starts, 'first_start': a.first_start, 'options': opts, 'ai': [], 'firmware': [], 'firmware_driving': []}
    print('\n%-6s %-12s %7s %7s %10s %10s' % ('robot', 'test', 'falls', 'skid', 'shake med', 'shake max'))
    total_falls = total_foot = 0
    for name, _ in TESTS:
        for r in range(len(pl)):
            rows = [o[name] for rr, s, o in ai if rr == r]
            falls, foot = sum(not x['up'] for x in rows), sum(x['foot'] for x in rows)
            total_falls += falls
            total_foot += foot
            sh = [x['shake'] for x in rows] + [float('nan')]
            print('%-6s %-12s %4d/%-2d %4d/%-2d %10.1f %10.1f' % ('#%d' % (r + 1), name, falls, len(rows), foot,
                                                              len(rows), np.nanmedian(sh), np.nanmax(sh)))
    res['ai'] = [dict(robot=r + 1, start=s, **o) for r, s, o in ai]
    ai_shake = [o['stand']['shake'] for r, s, o in ai]
    per_robot = lambda rows: ' '.join('%.0f' % (np.nanmedian(x) if x else float('nan')) for x in rows)
    print('\nAI standing shake: median %.1f deg/s (robots 1 to %d: %s)' % (np.nanmedian(ai_shake), len(pl), per_robot(
        [[o['stand']['shake'] for rr, s, o in ai if rr == r] for r in range(len(pl))])))
    ai_wag = [o['stand']['wag'] for r, s, o in ai]
    mv = moving_scores([(r, o) for r, s, o in ai])
    stand_shake, stand_wag = float(np.nanmedian(ai_shake)), float(np.nanmedian(ai_wag))
    verdict = {'falls': total_falls, 'skid_touches': total_foot, 'ai_stand_shake_median': stand_shake,
               'ai_stand_wag_median': stand_wag, 'moving': mv}
    fmv, fw_shake, fw_wag = {}, float('nan'), float('nan')
    if fw:
        res['firmware'] = [dict(robot=r + 1, start=s, **o) for r, s, o in fw]
        res['firmware_driving'] = [dict(robot=r + 1, start=s, **o) for r, s, o in phone]
        ok = [o for r, s, o in fw if o['started'] and o['up']]
        fw_shake, fw_wag = float(np.nanmedian([o['shake'] for o in ok])), float(np.nanmedian([o['wag'] for o in ok]))
        fw_falls = sum(not o['up'] for r, s, o in fw if o['started'])
        fmv = moving_scores([(r, o) for r, s, o in phone])
        print('firmware standing shake: median %.1f deg/s (robots: %s); falls %d of %d; did not start %d' % (
            fw_shake, per_robot([[o['shake'] for rr, s, o in fw if rr == r and o['started'] and o['up']]
                                 for r in range(len(pl))]),
            fw_falls, len(fw), sum(not o['started'] for r, s, o in fw)))
        drops = sum(any(not o[t]['up'] for t in MOVING if t in o) for r, s, o in phone)
        print('firmware driven by phone: %d of %d fell, %d did not start' % (
            drops, len(phone), sum(not o['started'] for r, s, o in phone)))
        verdict.update(firmware_stand_shake_median=fw_shake, firmware_stand_wag_median=fw_wag, firmware_falls=fw_falls,
                       firmware_driving_falls=drops, firmware_moving=fmv)

    checks = [('no falls, no skid touches', total_falls + total_foot == 0)]
    print('\n%-13s %-22s %6s %9s %7s' % ('', 'deg/s', 'AI', 'firmware', 'limit'))

    def line(test, what, x, f, limit, fmt='%.0f'):
        good = None if math.isnan(limit) else bool(x <= limit)
        print('%-13s %-22s %6s %9s %7s  %s' % (test, what, fmt % x, '-' if f is None or math.isnan(f) else fmt % f,
              '-' if good is None else fmt % limit, '' if good is None else 'ok' if good else 'TOO HIGH'))
        if good is not None:
            checks.append(('%s: %s' % (test, what), good))
        return x / limit if good is not None else None

    ratios = [line('stand', 'front-back shake', stand_shake, fw_shake, fw_shake), line('stand', 'left-right wag', stand_wag, fw_wag, fw_wag)]
    for name in MOVING:
        x, f = mv[name], fmv.get(name, {})
        ratios += [line(name, 'front-back shake', x['shake'], f.get('shake'), LIMIT_SHAKE),
                   line(name, '  worst robot', x['shake_worst_robot'], f.get('shake_worst_robot'), LIMIT_SHAKE_WORST),
                   line(name, 'left-right wag', x['wag'], f.get('wag'), LIMIT_WAG)]
        if x['reached'] is not None:
            good = abs(x['reached'] - 1) <= LIMIT_TRACK
            checks.append(('%s: reaches the command' % name, good))
            print('%-13s %-22s %5.0f%% %8s%% %7s  %s' % (name, 'of the command reached', 100 * x['reached'],
                  '%.0f' % (100 * f['reached']) if f else '-', '+-15%', 'ok' if good else 'OFF'))
    verdict['score'] = float(np.mean([r for r in ratios if r is not None]))     # 1 = at the limits on average
    verdict['failed'] = [n for n, good in checks if not good]
    verdict['pass'] = not verdict['failed'] if fw else None
    res['verdict'] = verdict
    print('\nVERDICT:', 'PASS' if verdict['pass'] else 'not passed' if verdict['pass'] is False else
          'no firmware comparison (add --firmware)', '| falls+skid %d | score %.2f (1 = at the limits)%s' % (
              total_falls + total_foot, verdict['score'], ' | failed: ' + '; '.join(verdict['failed']) if verdict['failed'] else ''))
    tag = '_docs_setup' if a.docs_setup else '' if a.armature == 'scene' else '_armature_' + a.armature
    out = a.out or os.path.join(HERE, 'pass_results', '%s%s.json' % (os.path.basename(os.path.dirname(pol_path)), tag))
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    json.dump(res, open(out, 'w'), indent=1)
    print('wrote', os.path.relpath(out, HERE) if os.path.abspath(out).startswith(HERE) else out)


if __name__ == '__main__':
    main()
