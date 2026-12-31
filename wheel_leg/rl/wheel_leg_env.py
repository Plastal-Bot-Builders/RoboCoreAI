"""Gymnasium environment for the RoboCore wheel-leg bot (parallelogram legs), for PPO training.

The physics come unchanged from the robot's MuJoCo scenes in ../urdf/ (1 ms timestep):
EnvConfig.model 'v4' = robocore_wheel_leg_v4 (the robot as built; practice_real2's default, run e), 'v3' =
robocore_wheel_leg_v3 (rev 3, the robot as drawn, runs c and d) or 'v2' = robocore_wheel_leg_v2 (rev 1, runs a and b).
All use the same joint, actuator and sensor names.

The policy runs at 100 Hz and sees only what the real robot can measure (19 numbers per frame, last `history` frames
stacked):
  - IMU: the gravity direction in the body frame (what an attitude filter gives) and the gyro, with noise and a
    mounting bias;
  - the hip angles the firmware sent to the servos (an MG90S has no position feedback);
  - wheel speeds from the ~585-count encoders, quantised and differenced over 20 ms;
  - two firmware integrators, clipped: wheel-travel error against the commanded speed, and heading error against
    the commanded turn rate. A memoryless network needs them to cancel a centre-of-mass offset (5 mm ~ 6 deg of
    balance point) or a weak motor;
  - its previous hip action, the wheel duty actually sent, and the speed / turn-rate / leg-angle references.
Action (4 numbers, each -1..1): right and left hip offsets around the commanded leg angle (+-0.25 rad), then right and
left wheel PWM duty. The hips update at 50 Hz like a hobby-servo PWM signal, are rate-limited and kept in the model's
driving range (v3: -38..+38 deg; v2 rev 1: -30..+55). The wheel duty passes a first-order "firmware" filter
(duty_filter, run c on) and goes to the scene's DC-motor actuators.

Domain randomisation, delays, pushes and sensor noise follow urdf/README.md. `difficulty` (0..1) scales the
randomisation ranges, the command ranges and the pushes, for a training curriculum; it is 1 by default.

Practice robots for the real robot (`practice_real1()`, train.py --robot real1): measured top speed,
motor strength as a range until it is measured, friction per wheel, free play in each gearbox (an extra limited hinge
between the motor and the wheel; the encoder stays on the motor side, as on the robot), an IMU that reads late, a
motor delay and lag, extra body weight, and the legs held level with the hip outputs unused. All of it is off by
default, so runs a to c and their results reproduce unchanged. `practice_real2()` (--robot real2) is the same robots
with shake and left-right wag also costing while it drives and turns.

Self-test (API check, speed, a passive fall):
    uv run --no-project --python 3.12 --with-requirements requirements.txt python wheel_leg_env.py
"""
from __future__ import annotations

import math
import os
import time
from collections import deque
from dataclasses import asdict, dataclass

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

HERE = os.path.dirname(os.path.abspath(__file__))
URDF_DIR = os.path.normpath(os.path.join(HERE, '..', 'urdf'))
MODELS = {'v2': 'robocore_wheel_leg_v2', 'v3': 'robocore_wheel_leg_v3', 'v4': 'robocore_wheel_leg_v4'}
DEG = math.pi / 180.0
R_W = 0.040                    # wheel radius (m)
ENC_COUNTS = 585               # encoder counts per wheel turn (12 CPR x 48:1, x4 decoding; to confirm on the robot)
GYRO_SCALE, WHEEL_SCALE = 0.25, 0.1


def scene_path(model):
    return os.path.join(URDF_DIR, MODELS[model], MODELS[model] + '_scene.xml')


def gains_path(model):
    return os.path.join(URDF_DIR, MODELS[model], 'balance_lqr.txt')

def build_practice_model(path, play=True, lag=True):
    """The scene with (play) a limited hinge 'play_r' / 'play_l' between each wheel motor and its wheel, for the
    gearbox's free play (its range is set per episode; the motor joint keeps the actuator, the gearbox inertia and the
    friction, so the encoder, which is on the motor, reads the motor side), and (lag) a first-order filter on each
    wheel motor's duty (time constant in actuator_dynprm[:, 0], set per episode). The keyframes get zeros for the
    new joints. The scene files are not changed."""
    m0 = mujoco.MjModel.from_xml_path(path)
    s = mujoco.MjSpec.from_file(path)
    if play:
        qa = sorted((int(m0.jnt_qposadr[m0.joint(n).id]) for n in ('wheel_r_joint', 'wheel_l_joint')), reverse=True)
        va = sorted((int(m0.jnt_dofadr[m0.joint(n).id]) for n in ('wheel_r_joint', 'wheel_l_joint')), reverse=True)
        for side in 'rl':
            j = s.joint('wheel_%s_joint' % side)
            s.body('wheel_' + side).add_joint(name='play_' + side, type=mujoco.mjtJoint.mjJNT_HINGE, axis=list(j.axis),
                                              pos=list(j.pos), limited=mujoco.mjtLimited.mjLIMITED_TRUE,
                                              range=[-0.08, 0.08], solref_limit=[0.003, 1.0], damping=1e-5)
        for k in s.keys:                     # the new joints come right after each wheel joint
            q, v = list(k.qpos), list(k.qvel)
            for i in qa:
                q.insert(i + 1, 0.0)
            if v:
                for i in va:
                    v.insert(i + 1, 0.0)
                k.qvel = v
            k.qpos = q
    if lag:
        for n in ('wheel_r_motor', 'wheel_l_motor'):
            a = s.actuator(n)
            a.dyntype = mujoco.mjtDyn.mjDYN_FILTEREXACT
            a.dynprm = [0.005] + [0.0] * 9
    return s.compile()


FRAME_DIM = 19
OBS_NAMES = ['grav_x', 'grav_y', 'grav_z', 'gyro_x', 'gyro_y', 'gyro_z', 'hip_r_sent', 'hip_l_sent',
             'wheel_r_speed', 'wheel_l_speed', 'travel_err', 'heading_err',
             'prev_hip_r', 'prev_hip_l', 'prev_duty_r', 'prev_duty_l', 'ref_speed', 'ref_turn', 'ref_hip']


@dataclass
class EnvConfig:
    # robot model (see MODELS); the leg range, standing pose and hip scaling below are for v3
    model: str = 'v3'
    # timing
    control_hz: float = 100.0
    servo_hz: float = 50.0
    episode_s: float = 10.0
    # commands (the firmware ramps them into references; the policy sees and is rewarded against the references)
    vx_max: float = 0.30
    wz_max: float = 2.0
    hip_low: float = -38.0 * DEG   # v3 travel is +-40; 2 deg margin for servo centring (v2 rev 1: -30, run a: -20)
    hip_high: float = 38.0 * DEG   # (v2: +55)
    hip_stand: float = 20.0 * DEG  # v3 'stand' keyframe (v2: +40)
    cmd_hold_s: tuple = (2.0, 5.0)
    p_vx_zero: float = 0.25
    p_wz_zero: float = 0.30
    p_hip_stand: float = 0.30
    p_hard_cmd: float = 0.15       # fast driving AND fast turning together (|vx| >= 0.7 max, |wz| >= 0.7 max); run c on
    p_low_hip: float = 0.20        # leg angle within 15 deg of hip_low; run c on
    vx_accel: float = 0.5          # m/s^2   (same ramps as view.py's Driver)
    wz_accel: float = 5.0          # rad/s^2
    hip_ref_rate: float = 0.6      # rad/s
    # action
    hip_residual: float = 0.25     # rad, hip offset range around the reference
    hip_rate: float = 3.0          # rad/s, slew limit of the servo targets
    duty_filter: float = 0.5       # firmware low-pass on wheel duty: d = f*d + (1-f)*a per step (~11 Hz); runs a/b: 0
    # randomisation and disturbances
    randomize: bool = True
    obs_noise: bool = True
    pushes: bool = True
    push_max_n: float = 2.5        # run a: 2.0, run b: 3.0
    push_every_s: tuple = (1.5, 4.0)
    push_s: float = 0.1
    p_random_start: float = 0.3    # start at a random leg angle instead of the 'stand' keyframe
    # observation
    history: int = 5               # runs a/b: 3
    hip_mid: float = 0.0           # hip-angle observation = (angle - hip_mid) / hip_span; runs a/b (v2): 0.30, 0.60
    hip_span: float = 0.70
    enc_window: int = 2            # control steps the encoder speed is differenced over
    x_err_max: float = 0.05        # m
    yaw_err_max: float = 0.3       # rad
    # termination
    tilt_limit: float = 0.7        # rad between the body's up axis and the world's
    foot_terminates: bool = True   # a foot on the floor ends the episode like a fall (ppo_v2_a: False, penalty only)
    # reward
    w_vx: float = 1.0
    s_vx: float = 0.12             # m/s
    w_wz: float = 0.5
    s_wz: float = 0.4              # rad/s
    w_hip: float = 0.3
    s_hip: float = 0.10            # rad
    w_alive: float = 0.5
    w_hip_torque: float = 1.0
    hip_torque_free: float = 0.12  # N m; penalised above this, reaching 1 at the servo's 0.20 limit
    w_current: float = 0.1         # on (motor current / stall current)^2
    w_rate: float = 0.05           # on the action change, squared
    w_duty_change: float = 0.5     # on |wheel duty change| per step: against PWM chatter (ppo_v2_a: 0)
    w_roll: float = 1.0
    w_wobble: float = 0.01         # on body roll and pitch rate
    w_foot: float = 1.0            # per step with a foot on the floor
    w_fall: float = 10.0
    # practice robots fitted to the real robot (practice_real1). The defaults change nothing.
    wheel_delay_ms: tuple = (1.0, 6.0)   # motor command delay, uniform per episode (runs a to c: 1..6)
    legs_fixed: bool = False       # legs held level (hip 0) and stiff, hip outputs unused (the first legs jammed)
    gear_play_deg: tuple = (0.0, 0.0)    # free play at each wheel's gearbox, per wheel; max 0 = no play joint
    wheel_kt: tuple = ()           # motor strength at full duty, N m, log-uniform (motors differ +-5 %); () = scene's
    wheel_w0: float = 0.0          # no-load speed rad/s (+-10 %, motors +-3 %); 0 = scene's 18 +-15 %
    wheel_friction: tuple = ()     # gearbox friction as a share of strength, uniform per wheel; () = scene's x0.5..2
    wheel_armature: tuple = ()     # gearbox inertia factor on the scene's 3e-4 kg m^2, log-uniform; () = fixed
    imu_delay_ms: tuple = (0.0, 0.0)     # attitude and gyro read this late (whole ms); 0 = on time
    motor_lag_ms: tuple = (0.0, 0.0)     # first-order lag of each motor on its duty; max 0 = none
    extra_mass_kg: tuple = (0.0, 0.0)    # added to the body (cells, wires, screws, inserts), uniform
    com_z_mm: tuple = (0.0, 0.0)         # extra body centre-of-mass height offset, on top of the +-5 mm above
    # shake while standing (from run d): costs w_shake when the body pitch rate is s_shake, weighted by how still
    # the speed and turn references are; capped at shake_cap times w_shake
    w_shake: float = 0.0
    s_shake: float = 0.5           # rad/s (~29 deg/s)
    shake_cap: float = 4.0
    # smooth driving (practice_real2, because run d shook while it drove: the cost
    # above fades out as soon as it moves). These act on the fast part of the body rates (above shake_hz), so the
    # slow lean and turn that driving needs cost nothing. The defaults change nothing.
    shake_moving: float = 0.0      # share of w_shake that also applies while driving or turning (0..1)
    w_wag: float = 0.0             # left-right wag, always on: costs w_wag when the fast yaw rate is s_wag
    s_wag: float = 0.25            # rad/s (~14 deg/s)
    shake_hz: float = 2.0          # corner of the high-pass on the body rates
    w_drift: float = 0.0           # creeping while told to stand still: costs w_drift at a speed of s_drift
    s_drift: float = 0.03          # m/s


def practice_real1(**overrides) -> EnvConfig:
    """Practice robots for the real robot as first built (legs jammed, motors not yet measured).
    Sources: top speed 26.1 rad/s measured on the robot; the seven robots fitted to its logs (firmware/test/pretend.h,
    table PL: strength 0.18..0.45 N m, gear play 8.0..9.0 deg, which a later comparison corrected to 1.5..4.5, friction 7..20 % of strength per wheel, IMU 3..11 ms
    late, motor 5 ms late plus a 5 ms lag, motor lag 6.5..11.6 ms ~ gearbox inertia 0.15..0.55 x the scene's); weight
    estimated 575 g against the model's 521 g. Pass kt=(lo, hi) once the strength is measured (measured +-20 %)."""
    kw = dict(legs_fixed=True, hip_stand=0.0, p_random_start=0.0, p_hip_stand=1.0, p_low_hip=0.0, p_hard_cmd=0.0,
              gear_play_deg=(0.0, 9.0), wheel_kt=(0.10, 0.45), wheel_w0=26.0, wheel_friction=(0.06, 0.22),
              wheel_armature=(0.25, 2.0), wheel_delay_ms=(2.0, 8.0), imu_delay_ms=(1.0, 13.0), motor_lag_ms=(2.0, 7.0),
              extra_mass_kg=(0.0, 0.10), com_z_mm=(-3.0, 15.0), push_max_n=1.5, w_hip_torque=0.0, w_shake=0.3)
    kw.update(overrides)
    return EnvConfig(**kw)


def practice_real2(**overrides) -> EnvConfig:
    """practice_real1 with the current robot's body (v4) and scored for smooth driving too: shake costs as much while
    driving and turning as while standing, left-right wag always costs, and creeping on the spot costs a little.
    v4 is 595 g (estimate 545 to 640 g), so its weight goes both ways; its balance point is 3.5 mm lower than v3's, so the
    height range reaches 5 mm further to keep covering the fitted robots."""
    kw = dict(model='v4', shake_moving=1.0, w_wag=0.15, w_drift=0.1)
    if overrides.get('model', 'v4') == 'v4':
        kw.update(extra_mass_kg=(-0.05, 0.045), com_z_mm=(-3.0, 20.0))
    kw.update(overrides)
    return practice_real1(**kw)


class WheelLegEnv(gym.Env):
    metadata = {'render_modes': ['rgb_array'], 'render_fps': 50}

    def __init__(self, config: EnvConfig | None = None, render_mode: str | None = None):
        self.cfg = c = config or EnvConfig()
        self.render_mode = render_mode
        self.has_play = c.gear_play_deg[1] > 0
        self.has_lag = c.motor_lag_ms[1] > 0
        self.has_imu_delay = c.imu_delay_ms[1] > 0
        self.practice = bool(c.legs_fixed or self.has_play or self.has_lag or self.has_imu_delay or len(c.wheel_kt)
                             or c.wheel_w0 or len(c.wheel_friction) or len(c.wheel_armature) or any(c.extra_mass_kg)
                             or any(c.com_z_mm))
        if self.has_play or self.has_lag:
            self.model = m = build_practice_model(scene_path(c.model), self.has_play, self.has_lag)
        else:
            self.model = m = mujoco.MjModel.from_xml_path(scene_path(c.model))
        self.data = mujoco.MjData(m)
        self.fixed = {}                # practice-robot values to use instead of drawing them (pass_test.py)
        self.n_sub = int(round(1.0 / (c.control_hz * m.opt.timestep)))
        self.dt = self.n_sub * m.opt.timestep
        self.servo_div = max(1, int(round(c.control_hz / c.servo_hz)))
        self.max_steps = int(round(c.episode_s / self.dt)) if math.isfinite(c.episode_s) else None
        self.difficulty = 1.0

        self.base = m.body('base_link').id
        self.wheel_bodies = [m.body('wheel_r').id, m.body('wheel_l').id]
        jq = lambda n: int(m.joint(n).qposadr[0])
        jv = lambda n: int(m.joint(n).dofadr[0])
        self.q_hip = [jq('hip_r'), jq('hip_l')]
        self.q_knee = [jq('knee_r'), jq('knee_l')]
        self.q_rocker = [jq('rocker_r_joint'), jq('rocker_l_joint')]
        self.q_wheel = [jq('wheel_r_joint'), jq('wheel_l_joint')]
        self.v_hip = [jv('hip_r'), jv('hip_l')]
        self.v_wheel = [jv('wheel_r_joint'), jv('wheel_l_joint')]
        self.v_root = jv('root')
        self.j_hip = [m.joint('hip_r').id, m.joint('hip_l').id]
        self.j_wheel = [m.joint('wheel_r_joint').id, m.joint('wheel_l_joint').id]
        self.a_hip = [m.actuator('hip_r_servo').id, m.actuator('hip_l_servo').id]
        self.a_wheel = [m.actuator('wheel_r_motor').id, m.actuator('wheel_l_motor').id]
        self.key_stand = m.key('stand').id
        self.s_gyro = int(m.sensor('imu_gyro').adr[0])

        # contact classes: feet (penalised) and body/shin boxes (a fall); wheels are fine
        self.floor = m.geom('floor').id
        self.feet, self.bad = set(), set()
        for g in range(m.ngeom):
            if m.geom_contype[g] == 0 or g == self.floor:
                continue
            b = m.geom_bodyid[g]
            if b == self.base and m.geom_pos[g, 2] < -0.02:
                self.feet.add(g)
            elif b not in self.wheel_bodies:
                self.bad.add(g)

        self.kt_nom = float(m.actuator_gainprm[self.a_wheel[0], 0])
        self.w0_nom = self.kt_nom / float(-m.actuator_biasprm[self.a_wheel[0], 2])
        self.kp_nom = float(m.actuator_gainprm[self.a_hip[0], 0])
        keys = ['body_mass', 'body_inertia', 'body_ipos', 'actuator_gainprm', 'actuator_biasprm', 'actuator_forcerange',
                'jnt_actfrcrange', 'dof_damping', 'dof_frictionloss', 'geom_friction']
        if self.practice:
            keys += ['dof_armature', 'jnt_range', 'actuator_dynprm']
        self.nom = {k: getattr(m, k).copy() for k in keys}
        if self.has_play:
            self.j_play = [m.joint('play_r').id, m.joint('play_l').id]
            self.q_play = [jq('play_r'), jq('play_l')]
        self.imu_delay = 0.0
        self.motor_lag = 0.0
        self.slow_rates = np.zeros(2)  # low-passed pitch and yaw rate, for the shake and wag costs
        self.slow_k = 1.0 - math.exp(-2.0 * math.pi * c.shake_hz * self.dt)
        self.extra_mass = 0.0
        self.play = np.zeros(2)
        self.fric = np.zeros(2)

        self.observation_space = spaces.Box(-np.inf, np.inf, (FRAME_DIM * c.history,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (4,), np.float32)
        self.scripted = False
        self.external_force = None
        self._renderer = None
        self._cam = None

    # ---------------------------------------------------------------- curriculum and scripted control
    def set_difficulty(self, x: float):
        self.difficulty = float(np.clip(x, 0.0, 1.0))

    def set_commands(self, vx=None, wz=None, hip=None):
        """Take over the commands (evaluation, keyboard play); random resampling stops."""
        self.scripted = True
        for i, v in enumerate((vx, wz, hip)):
            if v is not None:
                self.cmd[i] = float(v)

    def _lvl(self):        # randomisation range factor
        return 0.3 + 0.7 * self.difficulty

    def _cmd_lvl(self):    # command range factor
        return 0.4 + 0.6 * self.difficulty

    def _hip_range(self):
        c, L = self.cfg, self._cmd_lvl()
        return c.hip_stand - (c.hip_stand - c.hip_low) * L, c.hip_stand + (c.hip_high - c.hip_stand) * L

    # ---------------------------------------------------------------- randomisation
    def _randomize(self):
        m, c, r = self.model, self.cfg, self.np_random
        for k, v in self.nom.items():
            getattr(m, k)[:] = v
        self.kt = np.full(2, self.kt_nom)
        self.w0 = np.full(2, self.w0_nom)
        self.hip_offset = np.zeros(2)
        self.tilt_bias = np.zeros(2)
        self.gyro_bias = np.zeros(3)
        self.delay_hip, self.delay_wheel = 0.020, 0.003
        self.enc_offset = np.zeros(2)
        if c.randomize:
            L = self._lvl()
            mul = lambda half, size=None: 1.0 + r.uniform(-half * L, half * L, size)
            logmul = lambda lo, hi, size=None: np.exp(r.uniform(math.log(lo) * L, math.log(hi) * L, size))
            f = mul(0.15, m.nbody)                                         # masses +-15 %
            m.body_mass[:] = self.nom['body_mass'] * f
            m.body_inertia[:] = self.nom['body_inertia'] * f[:, None]
            m.body_ipos[self.base] = self.nom['body_ipos'][self.base] + r.uniform(-1, 1, 3) * np.array([0.005, 0.003, 0.005]) * L
            kt = self.kt_nom * mul(0.20) * mul(0.05, 2)                    # stall torque +-20 %, motors differ +-5 %
            w0 = self.w0_nom * mul(0.15) * mul(0.03, 2)                    # no-load speed +-15 %
            for i, (a, j) in enumerate(zip(self.a_wheel, self.j_wheel)):
                m.actuator_gainprm[a, 0] = kt[i]
                m.actuator_biasprm[a, 2] = -kt[i] / w0[i]
                m.actuator_forcerange[a] = self.nom['actuator_forcerange'][a] * kt[i] / self.kt_nom
                m.jnt_actfrcrange[j] = self.nom['jnt_actfrcrange'][j] * kt[i] / self.kt_nom
            self.kt, self.w0 = kt, w0
            kp = self.kp_nom * mul(0.30, 2)                                # servo stiffness +-30 %
            tmax = mul(0.15, 2)                                            # servo torque +-15 %
            for i, (a, j) in enumerate(zip(self.a_hip, self.j_hip)):
                m.actuator_gainprm[a, 0] = kp[i]
                m.actuator_biasprm[a, 1] = -kp[i]
                m.actuator_biasprm[a, 2] = self.nom['actuator_biasprm'][a, 2] * logmul(0.5, 2.0)
                m.actuator_forcerange[a] = self.nom['actuator_forcerange'][a] * tmax[i]
                m.jnt_actfrcrange[j] = self.nom['jnt_actfrcrange'][j] * tmax[i]
            dofs = self.v_hip + self.v_wheel                               # joint friction and damping x0.5..2
            m.dof_damping[dofs] = self.nom['dof_damping'][dofs] * logmul(0.5, 2.0, len(dofs))
            m.dof_frictionloss[dofs] = self.nom['dof_frictionloss'][dofs] * logmul(0.5, 2.0, len(dofs))
            m.geom_friction[:, 0] = 0.85 + r.uniform(-0.35, 0.35) * L      # floor friction 0.5..1.2 (MuJoCo takes the max of a pair)
            self.hip_offset = r.uniform(-0.035, 0.035, 2) * L              # servo centring error +-2 deg
            self.tilt_bias = r.uniform(-1.5, 1.5, 2) * DEG * L             # IMU mounting / filter bias
            self.gyro_bias = r.uniform(-0.02, 0.02, 3) * L
            self.delay_hip = r.uniform(0.010, 0.030)                       # servo delay 10-30 ms (plus the 50 Hz PWM)
            self.delay_wheel = r.uniform(c.wheel_delay_ms[0] / 1000.0, c.wheel_delay_ms[1] / 1000.0)
            self.enc_offset = r.uniform(0.0, 2 * math.pi / ENC_COUNTS, 2)
        if self.practice:
            self._practice_robot()
        mujoco.mj_setConst(m, self.data)

    def _practice_robot(self):
        """The practice_real1 options: draw this episode's motors, free play, delays and weight (or take them from
        self.fixed). Runs after the standard randomisation and replaces its wheel-motor values."""
        m, c, r, fx = self.model, self.cfg, self.np_random, self.fixed
        L = self._lvl()

        def pick(lo, hi, easy=None, log=False, size=None):
            """Uniform (or log-uniform) in lo..hi, shrunk toward `easy` by the curriculum; `easy` when not random."""
            f, g = (math.log, math.exp) if log else ((lambda x: x), (lambda x: x))
            e = f(easy) if easy is not None else 0.5 * (f(lo) + f(hi))
            if not c.randomize:
                return np.full(size, g(e)) if size else g(e)
            x = r.uniform(e + (f(lo) - e) * L, e + (f(hi) - e) * L, size)
            return np.exp(x) if log else x

        two = lambda v: np.broadcast_to(np.asarray(v, dtype=float), (2,)).copy()
        motors = lambda: 1.0 + (r.uniform(-1, 1, 2) * L if c.randomize else 0.0)       # times a +-share
        if len(c.wheel_kt) or 'kt' in fx:
            self.kt = two(fx['kt'] if 'kt' in fx else pick(*c.wheel_kt, log=True) * (1.0 + 0.05 * (motors() - 1.0)))
        if c.wheel_w0 or 'w0' in fx:
            self.w0 = two(fx['w0'] if 'w0' in fx else c.wheel_w0 * pick(0.9, 1.1) * (1.0 + 0.03 * (motors() - 1.0)))
        for i, (a, j) in enumerate(zip(self.a_wheel, self.j_wheel)):
            m.actuator_gainprm[a, 0] = self.kt[i]
            m.actuator_biasprm[a, 2] = -self.kt[i] / self.w0[i]
            if len(c.wheel_kt) or 'kt' in fx:    # no current limit inside the normal range, like the fitted robots
                m.actuator_forcerange[a] = [-2.0 * self.kt[i], 2.0 * self.kt[i]]
                m.jnt_actfrcrange[j] = [-2.0 * self.kt[i], 2.0 * self.kt[i]]
        if len(c.wheel_friction) or 'fric' in fx:            # Coulomb friction in the gearbox, a share of strength
            self.fric = two(fx['fric'] if 'fric' in fx else pick(*c.wheel_friction, size=2))
            m.dof_frictionloss[self.v_wheel] = self.kt * self.fric
        if len(c.wheel_armature) or 'armature' in fx:        # gearbox inertia (kg m^2, at the wheel)
            arm = two(fx['armature']) if 'armature' in fx else \
                self.nom['dof_armature'][self.v_wheel] * pick(*c.wheel_armature, easy=1.0, log=True)
            m.dof_armature[self.v_wheel] = arm
        if self.has_play:                                    # free play: the play hinge's range, per wheel
            self.play = two(fx['play_deg']) * DEG if 'play_deg' in fx else \
                two(pick(*c.gear_play_deg, easy=c.gear_play_deg[0], size=2)) * DEG
            half = np.maximum(0.5 * self.play, 1e-4)
            m.jnt_range[self.j_play, 0], m.jnt_range[self.j_play, 1] = -half, half
        if 'delay_wheel_ms' in fx:
            self.delay_wheel = fx['delay_wheel_ms'] / 1000.0
        if self.has_imu_delay:
            ms = fx['imu_ms'] if 'imu_ms' in fx else pick(*c.imu_delay_ms, easy=c.imu_delay_ms[0])
            self.imu_delay = round(float(ms)) / 1000.0
        if self.has_lag:
            self.motor_lag = (fx['lag_ms'] if 'lag_ms' in fx else pick(*c.motor_lag_ms, easy=c.motor_lag_ms[0])) / 1000.0
            m.actuator_dynprm[self.a_wheel, 0] = max(self.motor_lag, 1e-4)
        if any(c.extra_mass_kg) or 'extra_kg' in fx:
            self.extra_mass = float(fx['extra_kg'] if 'extra_kg' in fx else pick(*c.extra_mass_kg))
            b = self.base
            m.body_inertia[b] *= (m.body_mass[b] + self.extra_mass) / m.body_mass[b]
            m.body_mass[b] += self.extra_mass
        if any(c.com_z_mm) and 'com' not in fx:
            m.body_ipos[self.base, 2] += pick(*c.com_z_mm, easy=0.0) / 1000.0
        if 'com' in fx:                                      # body centre-of-mass offset from the model's, m
            m.body_ipos[self.base] = self.nom['body_ipos'][self.base] + np.asarray(fx['com'])
        for k in ('tilt_bias', 'gyro_bias', 'enc_offset', 'hip_offset'):
            if k in fx:
                setattr(self, k, np.asarray(fx[k], dtype=float).copy())
        if c.legs_fixed or fx.get('hip_stuck'):              # jammed legs: they stay where the servo holds them
            m.dof_frictionloss[self.v_hip] = 5.0

    # ---------------------------------------------------------------- reset
    def _set_legs(self, hip):
        d = self.data
        for i in range(2):
            d.qpos[self.q_hip[i]] = hip
            d.qpos[self.q_rocker[i]] = hip
            d.qpos[self.q_knee[i]] = -hip

    def _set_attitude(self, pitch, yaw):
        quat = np.zeros(4)
        mujoco.mju_euler2Quat(quat, np.array([0.0, pitch, yaw]), 'XYZ')    # extrinsic: R = Rz(yaw) Ry(pitch)
        self.data.qpos[3:7] = quat

    def _balance_pitch(self, yaw):
        """Body pitch (+ = leaning forward) that puts the whole robot's centre of mass over the axle, for the current
        legs and (randomised) masses. Computed from the model, so it follows URDF rebuilds."""
        m, d = self.model, self.data
        pitch = 0.0
        for _ in range(4):
            self._set_attitude(pitch, yaw)
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            R = d.xmat[self.base].reshape(3, 3)
            head = np.array([R[0, 0], R[1, 0], 0.0])
            head /= np.linalg.norm(head)
            rel = d.subtree_com[self.base] - 0.5 * (d.xpos[self.wheel_bodies[0]] + d.xpos[self.wheel_bodies[1]])
            pitch -= math.atan2(float(rel @ head), float(rel[2]))
        return pitch

    def _drop_to_floor(self):
        m, d = self.model, self.data
        mujoco.mj_kinematics(m, d)
        lowest = min(d.xpos[b][2] for b in self.wheel_bodies) - R_W
        d.qpos[2] -= lowest
        mujoco.mj_forward(m, d)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        m, d, c, r = self.model, self.data, self.cfg, self.np_random
        self._randomize()
        mujoco.mj_resetDataKeyframe(m, d, self.key_stand)
        L = self._lvl()
        hip0 = c.hip_stand
        if r.random() < c.p_random_start:
            hip0 = r.uniform(*self._hip_range())
        if c.legs_fixed:
            hip0 = 0.0
        self._set_legs(hip0)
        if self.has_play:                                    # the gears start anywhere in their free play
            d.qpos[self.q_play] = r.uniform(-0.5, 0.5, 2) * self.play
        yaw0 = r.uniform(-math.pi, math.pi)
        self._set_attitude(self._balance_pitch(yaw0) + r.uniform(-0.05, 0.05) * L, yaw0)
        d.qvel[:] = 0.0
        d.qvel[self.v_root + 4] = r.normal(0.0, 0.1) * L                   # small initial pitch rate (body frame)
        d.ctrl[self.a_hip] = hip0 + self.hip_offset
        d.ctrl[self.a_wheel] = 0.0
        if self.external_force is not None or c.pushes:
            d.xfrc_applied[:] = 0.0
        self._drop_to_floor()

        self.cmd = np.array([0.0, 0.0, hip0])
        self.ref = self.cmd.copy()
        self.hip_sent = np.full(2, hip0)
        self.hip_ctrl = self.hip_sent + self.hip_offset
        self.wheel_ctrl = np.zeros(2)
        self.hip_q, self.wheel_q = deque(), deque()
        self.next_cmd_t = r.uniform(0.5, 2.0)
        self.next_push_t = r.uniform(*c.push_every_s)
        self.push_end_t, self.push_f = -1.0, np.zeros(3)
        self.prev_action = np.zeros(4)
        self.slow_rates[:] = 0.0
        self.duty_sent = np.zeros(2)           # wheel duty after the firmware filter (= the raw action when it is off)
        self.x_err = self.yaw_err = 0.0
        self.step_count = 0
        self.enc_hist = deque([self._encoders()] * (c.enc_window + 1), maxlen=c.enc_window + 1)
        if self.has_imu_delay:                               # late IMU: readings taken imu_delay before each frame
            self.imu_q = deque()
            t_next = d.time + self.dt - self.imu_delay
            while t_next <= d.time + 1e-9:                   # frames whose reading falls before the start
                self.imu_q.append(self._imu_now())
                t_next += self.dt
            self.next_imu_t = t_next
        frame = self._measure(update_integrators=False)
        self.frames = deque([frame] * c.history, maxlen=c.history)
        return np.concatenate(self.frames).astype(np.float32), {}

    # ---------------------------------------------------------------- sensing (what the robot's firmware sees)
    def _encoders(self):
        res = 2 * math.pi / ENC_COUNTS
        q = self.data.qpos[self.q_wheel] + self.enc_offset
        return np.floor(q / res) * res

    def _imu_now(self):
        d = self.data
        return -d.xmat[self.base].reshape(3, 3)[2, :].copy(), d.sensordata[self.s_gyro:self.s_gyro + 3].copy()

    def _measure(self, update_integrators=True):
        d, c, r = self.data, self.cfg, self.np_random
        if self.has_imu_delay:                                 # the reading taken imu_delay before this frame
            g, gyro = self.imu_q.popleft() if update_integrators else self._imu_now()   # (reset: no history)
        else:
            R = d.xmat[self.base].reshape(3, 3)
            g = -R[2, :].copy()                                # gravity direction in the body frame
            gyro = d.sensordata[self.s_gyro:self.s_gyro + 3].copy()
        tx, ty = self.tilt_bias
        if c.obs_noise:
            n = r.normal(0.0, 1.0, 5)
            tx += 0.3 * DEG * n[0]
            ty += 0.3 * DEG * n[1]
            gyro += 0.02 * n[2:]
        g = g + np.array([ty * g[2], -tx * g[2], tx * g[1] - ty * g[0]])   # small rotation (tx, ty, 0) x g
        g /= math.sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2])
        gyro += self.gyro_bias
        enc = self._encoders()
        self.enc_hist.append(enc)
        wspeed = (self.enc_hist[-1] - self.enc_hist[0]) / (c.enc_window * self.dt)
        if update_integrators:
            vx_meas = R_W * (0.5 * (wspeed[0] + wspeed[1]) + gyro[1])   # parallelogram legs: the shin stays parallel to the body
            wz_meas = -(g[0] * gyro[0] + g[1] * gyro[1] + g[2] * gyro[2])  # gyro about the world's up axis
            self.x_err = min(max(self.x_err + (vx_meas - self.ref[0]) * self.dt, -c.x_err_max), c.x_err_max)
            self.yaw_err = min(max(self.yaw_err + (wz_meas - self.ref[1]) * self.dt, -c.yaw_err_max), c.yaw_err_max)
        return np.concatenate([
            g, gyro * GYRO_SCALE, (self.hip_sent - c.hip_mid) / c.hip_span, wspeed * WHEEL_SCALE,
            [self.x_err / c.x_err_max, self.yaw_err / c.yaw_err_max], self.prev_action[:2], self.duty_sent,
            [self.ref[0] / c.vx_max, self.ref[1] / c.wz_max, (self.ref[2] - c.hip_mid) / c.hip_span]])

    # ---------------------------------------------------------------- commands and pushes
    def _sample_commands(self):
        c, r, L = self.cfg, self.np_random, self._cmd_lvl()
        vx = 0.0 if r.random() < c.p_vx_zero else r.uniform(-1, 1) * c.vx_max * L
        wz = 0.0 if r.random() < c.p_wz_zero else r.uniform(-1, 1) * c.wz_max * L
        if r.random() < c.p_hard_cmd * self.difficulty:          # fast driving and fast turning together
            vx = r.choice([-1.0, 1.0]) * r.uniform(0.7, 1.0) * c.vx_max
            wz = r.choice([-1.0, 1.0]) * r.uniform(0.7, 1.0) * c.wz_max
        lo, hi = self._hip_range()
        u = r.random()
        if c.legs_fixed:
            hip = 0.0
        elif u < c.p_hip_stand:
            hip = c.hip_stand
        elif u < c.p_hip_stand + c.p_low_hip:                    # oversample the bottom of the range
            hip = r.uniform(lo, min(hi, lo + 15.0 * DEG))
        else:
            hip = r.uniform(lo, hi)
        self.cmd = np.array([vx, wz, hip])
        self.next_cmd_t = self.data.time + r.uniform(*c.cmd_hold_s)

    # ---------------------------------------------------------------- step
    def step(self, action):
        m, d, c = self.model, self.data, self.cfg
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        if c.legs_fixed:                                           # hip outputs unused
            a[:2] = 0.0
        t0 = d.time
        if not self.scripted and t0 >= self.next_cmd_t:
            self._sample_commands()
        for i, rate in enumerate((c.vx_accel, c.wz_accel, c.hip_ref_rate)):
            lim = rate * self.dt
            self.ref[i] += min(max(self.cmd[i] - self.ref[i], -lim), lim)

        if self.step_count % self.servo_div == 0:                  # hobby-servo PWM frame
            target = np.clip(self.ref[2] + a[:2] * c.hip_residual, c.hip_low, c.hip_high)
            dmax = c.hip_rate * self.servo_div * self.dt
            self.hip_sent = self.hip_sent + np.clip(target - self.hip_sent, -dmax, dmax)
            self.hip_q.append((t0 + self.delay_hip, self.hip_sent + self.hip_offset))
        duty_before = self.duty_sent
        self.duty_sent = c.duty_filter * self.duty_sent + (1.0 - c.duty_filter) * a[2:]
        self.wheel_q.append((t0 + self.delay_wheel, self.duty_sent.copy()))

        if c.pushes and self.difficulty > 0 and t0 >= self.next_push_t:
            ang = self.np_random.uniform(-math.pi, math.pi)
            mag = self.np_random.uniform(0.0, c.push_max_n * self.difficulty)
            self.push_f = np.array([mag * math.cos(ang), mag * math.sin(ang), 0.0])
            self.push_end_t = t0 + c.push_s
            self.next_push_t = t0 + self.np_random.uniform(*c.push_every_s)
        if c.pushes or self.external_force is not None:
            f = self.push_f if t0 < self.push_end_t else np.zeros(3)
            if self.external_force is not None:
                f = f + self.external_force
            d.xfrc_applied[self.base, :3] = f

        k, h = 0, m.opt.timestep
        while k < self.n_sub:                                       # step in chunks between delayed command arrivals
            t = d.time + 1e-9
            if self.hip_q and self.hip_q[0][0] <= t:
                while self.hip_q and self.hip_q[0][0] <= t:
                    self.hip_ctrl = self.hip_q.popleft()[1]
                d.ctrl[self.a_hip] = self.hip_ctrl
            if self.wheel_q and self.wheel_q[0][0] <= t:
                while self.wheel_q and self.wheel_q[0][0] <= t:
                    self.wheel_ctrl = self.wheel_q.popleft()[1]
                d.ctrl[self.a_wheel] = self.wheel_ctrl
            if self.has_imu_delay and self.next_imu_t <= t:          # a late IMU reading for a coming frame
                self.imu_q.append(self._imu_now())
                self.next_imu_t += self.dt
            nxt = min(self.hip_q[0][0] if self.hip_q else math.inf, self.wheel_q[0][0] if self.wheel_q else math.inf,
                      self.next_imu_t if self.has_imu_delay else math.inf)
            n = self.n_sub - k if nxt == math.inf else min(self.n_sub - k, max(1, math.ceil((nxt - d.time) / h - 1e-6)))
            mujoco.mj_step(m, d, n)
            k += n
        if self.has_imu_delay and self.next_imu_t <= d.time + 1e-9:  # (a reading due exactly at the frame)
            self.imu_q.append(self._imu_now())
            self.next_imu_t += self.dt
        self.step_count += 1

        rate_pen = float(np.sum((a - self.prev_action) ** 2))
        duty_change = float(np.sum(np.abs(self.duty_sent - duty_before)))   # what the motors actually see
        self.prev_action = a
        frame = self._measure()
        self.frames.append(frame)
        obs = np.concatenate(self.frames).astype(np.float32)

        s = self.truth()
        terminated = bool(s['tilt'] > c.tilt_limit or s['bad'] or (c.foot_terminates and s['foot']))
        truncated = bool(self.max_steps is not None and self.step_count >= self.max_steps)
        e_vx, e_wz, e_hip = s['vx'] - self.ref[0], s['wz'] - self.ref[1], s['hip'] - self.ref[2]
        over = np.maximum(np.abs(s['tau']) - c.hip_torque_free, 0.0) / (0.20 - c.hip_torque_free)
        w_body = s['w_body']
        reward = (c.w_vx * math.exp(-(e_vx / c.s_vx) ** 2) + c.w_wz * math.exp(-(e_wz / c.s_wz) ** 2)
                  + c.w_hip * math.exp(-(e_hip / c.s_hip) ** 2) + c.w_alive
                  - c.w_hip_torque * float(np.sum(over ** 2)) - c.w_current * float(np.sum(s['current'] ** 2))
                  - c.w_rate * rate_pen - c.w_duty_change * duty_change - c.w_roll * s['roll'] ** 2 - c.w_wobble * float(w_body[0] ** 2 + w_body[1] ** 2)
                  - c.w_foot * s['foot'] - (c.w_fall if terminated else 0.0))
        if c.w_shake:                                              # shaking while told to stand still
            still = math.exp(-(self.ref[0] / 0.05) ** 2 - (self.ref[1] / 0.3) ** 2)
            reward -= c.w_shake * still * min((w_body[1] / c.s_shake) ** 2, c.shake_cap)
        yaw_rate = s['wz']                                         # fast part of the body rates = shake and wag
        self.slow_rates += self.slow_k * (np.array([w_body[1], yaw_rate]) - self.slow_rates)
        fast_pitch, fast_yaw = float(w_body[1] - self.slow_rates[0]), float(yaw_rate - self.slow_rates[1])
        if c.shake_moving or c.w_wag or c.w_drift:
            still = math.exp(-(self.ref[0] / 0.05) ** 2 - (self.ref[1] / 0.3) ** 2)
            reward -= (c.w_shake * c.shake_moving * (1.0 - still) * min((fast_pitch / c.s_shake) ** 2, c.shake_cap)
                       + c.w_wag * min((fast_yaw / c.s_wag) ** 2, c.shake_cap)
                       + c.w_drift * still * min((s['vx'] / c.s_drift) ** 2, c.shake_cap))
        info = {'pitch_rate': float(w_body[1]), 'fast_pitch': fast_pitch, 'fast_yaw': fast_yaw, 'vx': s['vx'], 'wz': s['wz'], 'hip': s['hip'], 'ref_vx': self.ref[0], 'ref_wz': self.ref[1],
                'ref_hip': self.ref[2], 'err_vx': e_vx, 'err_wz': e_wz, 'err_hip': e_hip,
                'tau_hip': float(np.max(np.abs(s['tau']))), 'duty': float(np.max(np.abs(s['duty']))),
                'current': float(np.max(np.abs(s['current']))), 'foot': s['foot'], 'fell': terminated,
                'tilt': s['tilt'], 'eq_err': s['eq_err']}
        return obs, float(reward), terminated, truncated, info

    def truth(self):
        """Ground-truth state for the reward and for evaluation (the policy never sees it)."""
        m, d = self.model, self.data
        mujoco.mj_subtreeVel(m, d)
        R = d.xmat[self.base].reshape(3, 3)
        head = np.array([R[0, 0], R[1, 0], 0.0])
        head /= max(np.linalg.norm(head), 1e-9)
        w_body = d.qvel[self.v_root + 3:self.v_root + 6].copy()
        duty = d.act[m.actuator_actadr[self.a_wheel]].copy() if self.has_lag else d.ctrl[self.a_wheel].copy()
        foot = bad = False
        for g1, g2 in d.contact.geom[:d.ncon].tolist():
            other = g2 if g1 == self.floor else g1 if g2 == self.floor else -1
            foot |= other in self.feet
            bad |= other in self.bad
        q = d.qpos
        hr, hl = q[self.q_hip[0]], q[self.q_hip[1]]
        return {
            'vx': float(d.subtree_linvel[self.base] @ head),      # centre-of-mass speed along the heading
            'wz': float(R[2] @ w_body),                            # turn rate about the world's up axis
            'hip': 0.5 * (hr + hl),
            'tau': d.actuator_force[self.a_hip].copy(),
            'duty': duty,
            'current': duty - d.qvel[self.v_wheel] / self.w0,     # motor current as a fraction of stall current
            'roll': math.atan2(R[2, 1], R[2, 2]),
            'tilt': math.acos(min(max(R[2, 2], -1.0), 1.0)),
            'w_body': w_body, 'foot': foot, 'bad': bad, 'heading': head,
            'eq_err': max(abs(q[self.q_rocker[0]] - hr), abs(q[self.q_rocker[1]] - hl),
                          abs(q[self.q_knee[0]] + hr), abs(q[self.q_knee[1]] + hl)),
        }

    # ---------------------------------------------------------------- rendering
    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, 480, 640)
            self._cam = mujoco.MjvCamera()
            self._cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            self._cam.trackbodyid = self.base
            self._cam.distance, self._cam.azimuth, self._cam.elevation = 0.75, 140.0, -15.0
        self._renderer.update_scene(self.data, camera=self._cam)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


def config_dict(cfg: EnvConfig) -> dict:
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(cfg).items()}


def config_from_meta(meta: dict, **overrides) -> EnvConfig:
    """The EnvConfig a policy was trained with, rebuilt from policy.npz's meta (also for runs a/b, which predate the
    model / duty_filter / hip_stand fields: those were v2, no filter, standing at +40 deg)."""
    model = meta.get('model', 'v2')
    s = meta.get('scales', {})
    kw = dict(model=model, history=meta['history'], hip_low=meta['hip_low'], hip_high=meta['hip_high'],
              hip_stand=meta.get('hip_stand', 40.0 * DEG if model == 'v2' else 20.0 * DEG),
              hip_mid=s.get('hip_mid', 0.30), hip_span=s.get('hip_span', 0.60), duty_filter=meta.get('duty_filter', 0.0),
              hip_residual=meta['hip_residual'], hip_rate=meta['hip_rate'], control_hz=meta['control_hz'],
              servo_hz=meta['servo_hz'], enc_window=meta['enc_window'], x_err_max=s['x_err_max'],
              yaw_err_max=s['yaw_err_max'], vx_max=s['vx_max'], wz_max=s['wz_max'],
              vx_accel=meta['ref_rates']['speed'], wz_accel=meta['ref_rates']['turn'], hip_ref_rate=meta['ref_rates']['leg'])
    for k, v in meta.get('practice', {}).items():     # practice-robot settings (from run d); absent before
        kw[k] = tuple(v) if isinstance(v, list) else v
    kw.update(overrides)
    return EnvConfig(**kw)


PRACTICE_KEYS = ('legs_fixed', 'gear_play_deg', 'wheel_kt', 'wheel_w0', 'wheel_friction', 'wheel_armature',
                 'wheel_delay_ms', 'imu_delay_ms', 'motor_lag_ms', 'extra_mass_kg', 'com_z_mm', 'w_shake', 's_shake',
                 'shake_cap', 'shake_moving', 'w_wag', 's_wag', 'shake_hz', 'w_drift', 's_drift',
                 'push_max_n', 'p_hard_cmd', 'p_low_hip', 'p_hip_stand', 'p_random_start')


def _selftest():
    from gymnasium.utils.env_checker import check_env
    env = WheelLegEnv()
    check_env(env, skip_render_check=True)
    print('gymnasium check_env: ok; obs', env.observation_space.shape, 'action', env.action_space.shape,
          'control dt', env.dt, 'substeps', env.n_sub)
    print('contact classes: feet', sorted(env.feet), 'fall geoms', sorted(env.bad))

    # passive: zero action (hips held, wheels off) must fall cleanly, without numerical trouble
    env = WheelLegEnv(EnvConfig(randomize=False, pushes=False, p_random_start=0.0))
    obs, _ = env.reset(seed=0)
    env.set_commands(0.0, 0.0, env.cfg.hip_stand)
    for k in range(1000):
        obs, rew, term, trunc, info = env.step(np.zeros(4))
        if term or trunc:
            break
    print('zero action: ended after %.2f s (fell %s), tilt %.2f rad, obs finite %s, constraint error %.1e rad'
          % ((k + 1) * env.dt, info['fell'], info['tilt'], bool(np.all(np.isfinite(obs))), info['eq_err']))

    # speed with full randomisation and random actions
    env = WheelLegEnv()
    env.reset(seed=1)
    rng = np.random.default_rng(1)
    n, t = 0, time.perf_counter()
    while n < 5000:
        _, _, term, trunc, _ = env.step(rng.uniform(-0.3, 0.3, 4))
        n += 1
        if term or trunc:
            env.reset()
    sps = n / (time.perf_counter() - t)
    print('speed: %.0f env steps/s on one core (%.0f simulated seconds per second)' % (sps, sps * env.dt))


if __name__ == '__main__':
    _selftest()
