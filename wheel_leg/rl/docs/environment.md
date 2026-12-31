# The training environment

`wheel_leg_env.py` is a [Gymnasium](https://gymnasium.farama.org/) environment around the MuJoCo model of the wheel-leg
robot. It is built to train a policy that can later run on the RoboCore V2 controller, so the policy only ever sees what
the real robot can measure, through the same noise, delays and quantisation.

[← back to the overview](../README.md)

## The robot models

The physics come unchanged from the robot models in `../../urdf/`, built from the Fusion 360 CAD
(see [`../../urdf/README.md`](../../urdf/README.md)).

| Model | Folder | Legs | Standing pose | Used by |
|---|---|---|---|---|
| **v4**, the robot as built | `robocore_wheel_leg_v4/` | −40° to +40°, held level in training | 0° | run e |
| v3, as drawn | `robocore_wheel_leg_v3/` | −40° to +40° | +20° | run c; run d with the legs held level |
| v2, rev 1 | `robocore_wheel_leg_v2/` | −30° to +55° | +40° | runs a and b |

`EnvConfig.model` picks the model. All of them use the same joint, actuator and sensor names. Each start pose is tilted to the
balance pitch, which is computed from the model and the randomised masses, so a rebuilt URDF needs no change here.

This page describes the environment as the first network (run c) used it. The second and third networks used the same environment with the settings in
[practice robots](practice_robots.md): faster motors, more friction, play in the wheels, later sensors, and a cost for shaking.

## Timing

| What | Rate or delay |
|---|---|
| Physics | 1 kHz (the scene's timestep) |
| Policy | 100 Hz (one decision every 10 ms) |
| Hip servo targets | 50 Hz, like a hobby-servo PWM signal, after a 10–30 ms delay |
| Wheel motor duty | every step, after a 1–6 ms delay |

## What the policy sees (observation)

19 numbers per frame. The last 5 frames are stacked, oldest first, for **95 inputs**.

| Inputs | What | On the real robot |
|---|---|---|
| gravity x, y, z | unit gravity vector in the body frame | attitude filter on the LSM6DSOX |
| gyro x, y, z | body rates × 0.25 | LSM6DSOX gyro |
| hip r, l | servo angle **sent**, (angle − hip_mid) / hip_span | firmware (an MG90S has no position feedback) |
| wheel r, l | encoder speed × 0.1, from 585-count encoders differenced over 20 ms | encoders |
| travel error | clipped integral of (measured speed − speed reference), ±5 cm, scaled to ±1 | firmware integrator |
| heading error | clipped integral of (yaw rate − turn reference), ±0.3 rad, scaled to ±1 | firmware integrator |
| previous hip action | the last 2 hip actions, −1 to 1 | firmware |
| wheel duty sent | the 2 duties after the firmware filter | firmware |
| references | speed / 0.3, turn rate / 2, (leg angle − hip_mid) / hip_span, after the firmware ramps | firmware |

The two integrators matter. A 5 mm error in the centre of mass moves the balance point by several degrees. A network
without memory can't remove the speed drift that causes, but it can with the integrated travel error, as the LQR's
position term does.

## What the policy does (action)

4 numbers, each −1 to 1:

- **Hips (right, left):** an offset of ±0.25 rad around the commanded leg angle. The target is rate-limited to 3 rad/s
  and kept inside the driving range: −38° to +38° on v3, 2° inside the travel to leave room for servo centring.
- **Wheels (right, left):** PWM duty. It passes a first-order filter in the firmware, d ← 0.5·d + 0.5·a each step (about
  11 Hz), and goes to the DC-motor model: torque = 0.14·duty − 0.0078·speed, capped at ±0.20 N·m.

## Reward

Per step:

- **Tracking**, each scored as exp(−(error/σ)²):
  - speed: σ 0.12 m/s, weight 1.0;
  - turn rate: σ 0.4 rad/s, weight 0.5;
  - leg angle: σ 0.1 rad, weight 0.3.
- **Alive bonus:** 0.5.
- **Penalties:**
  - hip torque above 0.12 N·m, rising to 1 at the servo's 0.20 N·m limit;
  - motor current² (as a fraction of stall current);
  - action change²;
  - wheel-duty change, as an L1 penalty on the filtered duty (0.5 × |Δduty|);
  - roll²;
  - body roll and pitch rate²;
  - −10 for a fall.

A fall is any of:
- a tilt over 0.7 rad;
- the body or a shin touching the floor;
- in training, the tail skid (v2: a foot) touching the floor.

`evaluate.py`, `play.py` and `demo_video.py` count only real falls, and report skid contact separately.

## Domain randomisation

Every episode gets a different robot, so the policy can't rely on the CAD being exact:

| Parameter | Range |
|---|---|
| link masses | ±15 % |
| body centre of mass | ±5 mm forward and up, ±3 mm sideways |
| motor stall torque | ±20 %, plus ±5 % between the two motors |
| motor no-load speed | ±15 %, plus ±3 % between the motors |
| servo stiffness | ±30 % per servo |
| servo torque limit | ±15 % |
| servo damping, joint damping and friction | ×0.5 to ×2 |
| floor friction | 0.5 to 1.2 |
| servo centring error | ±2° per servo |
| IMU tilt bias | ±1.5° roll and pitch, plus 0.3° noise |
| gyro bias | ±0.02 rad/s, plus 0.02 rad/s noise |
| servo delay | 10 to 30 ms (plus the 50 Hz PWM frame) |
| motor delay | 1 to 6 ms |
| pushes | up to 2.5 N for 0.1 s, every 1.5 to 4 s, in a random direction |

## Commands

New commands every 2–5 s, ramped by the firmware (0.5 m/s², 5 rad/s², 0.6 rad/s):

- **Speed** between ±0.30 m/s; zero 25 % of the time.
- **Turn rate** between ±2 rad/s; zero 30 % of the time.
- **Leg angle:** the standing pose 30 % of the time; within 15° of the bottom of the range 20 % of the time; otherwise
  anywhere in the range.
- **Hard commands**, 15 % of the time: fast driving and fast turning together, at least 70 % of both maxima.
- **Start pose:** 30 % of episodes start at a random leg angle instead of the `stand` keyframe.

## Training

- **Algorithm:** PPO from [Stable-Baselines3](https://stable-baselines3.readthedocs.io/).
  - Policy network: 64 × 64 with ELU activations.
  - Value network: 256 × 256.
  - 1,024 steps per environment per update, batches of 4,096, 5 epochs.
  - Discount γ 0.99, GAE λ 0.95, clip 0.2.
  - Learning rate 3e-4 falling to 1e-4.
- **Parallel robots:** 24 environments in 6 worker processes (`vec_batched.py`), about 11,000 steps per second on an
  M1 Pro laptop.
- **Curriculum:** the randomisation width, the command ranges and the push strength ramp from low to full over the
  first 30 % of training.
- **Exploration floor:** the policy's action noise is kept at or above 0.08. Without it, run a's noise had shrunk to
  0.033, which left fine-tuning almost nothing to explore with.
