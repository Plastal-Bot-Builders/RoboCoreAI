# From simulation to the RoboCore controller

This page explains how a trained network (the *policy*) is meant to run on the RoboCore V2 controller, and what has to happen first.

**Status:** simulation only. The real robot balances with its own program, and no learned network has run on it yet. The network we would try first is the
third one (run e), because it passes [its test](results.md#the-third-network-run-e) on simulated robots matched to the real one. The scales and limits in the
example below are those of the first network (run c), which also moves the legs. Each policy file contains its own.

[← back to the overview](../README.md)

## What has to happen first

1. **Check the motor cables.** On V2 boards the motor sockets are wired back to front for XRP-style motor cables, so the direction of each motor has to be
   checked before anything drives (erratum E-015 in the RoboCore design sources).
2. **Measure the real robot**, and widen the randomisation or rebuild the model if the numbers fall outside the trained
   ranges. The table shows the first network; the wider ranges of the second and third are in [practice robots](practice_robots.md):

   | Item | Assumed in the model | Trained range |
   |---|---|---|
   | DG01D-E stall torque | 0.14 N·m | ±20 % |
   | DG01D-E no-load speed | 18 rad/s | ±15 % |
   | Encoder counts per wheel turn | 585 (12 CPR × 48:1, ×4 decoding) | fixed: **check first** |
   | MG90S stiffness | 2.5 N·m/rad | ±30 % |
   | MG90S delay | – | 10–30 ms |
   | Part masses | from CAD | ±15 % |
   | Centre of mass | from CAD | ±5 mm |
   | IMU mounting tilt | 0° | ±1.5° |

3. **A firmware stall cut-out for the hips**, to protect the MG90S servos.
4. **The firmware below**, checked against `policy_np.py` on recorded sensor data before the wheels touch the floor.

The test that a network has to pass before it goes on the board is described in [practice robots](practice_robots.md#the-test).

## The policy file

`runs/ppo_v3_c/policy.npz` (52 kB) is a plain NumPy archive:

| Key | Contents |
|---|---|
| `W0`, `b0` | first layer, 64 × 95 and 64 (float32) |
| `W1`, `b1` | second layer, 64 × 64 and 64 |
| `W2`, `b2` | output layer, 4 × 64 and 4 |
| `activation` | `elu` |
| `meta` | JSON: the observation recipe (names, scales, history order, rates, limits, model, duty filter) |

The network is `a = clip(W2 · elu(W1 · elu(W0 · obs + b0) + b1) + b2, −1, 1)`. That is 10,432 multiply-adds. On the
ESP32-S3 (240 MHz, single-precision FPU) this should take well under 1 ms of the 10 ms budget. That is an estimate,
still to be measured. `policy_np.py` is the reference implementation, a few lines of NumPy.

## The firmware loop (every 10 ms)

```text
read the LSM6DSOX           -> attitude filter -> g = gravity direction in the body frame (unit vector)
                                                  w = gyro (rad/s), body axes x forward, y left, z up
read both encoders          -> wheel speeds (rad/s, + = forward), differenced over the last 20 ms
ramp the commands           -> ref_speed (0.5 m/s^2), ref_turn (5 rad/s^2), ref_leg (0.6 rad/s)
travel integrator           x_err   = clip(x_err   + (0.04 * (mean wheel speed + w.y) - ref_speed) * 0.01, -0.05, 0.05)
heading integrator          yaw_err = clip(yaw_err + (-(g . w) - ref_turn) * 0.01, -0.3, 0.3)

frame = [ g (3), 0.25 * w (3), (hip_sent - 0) / 0.7 (2), 0.1 * wheel speeds (2),
          x_err / 0.05, yaw_err / 0.3, previous hip actions (2), duty_sent (2),
          ref_speed / 0.3, ref_turn / 2, (ref_leg - 0) / 0.7 ]          -> 19 numbers
obs   = last 5 frames, oldest first                                     -> 95 numbers
a     = policy(obs)                                                     -> 4 numbers in -1..1

every 2nd step (50 Hz): hip_target = clip(ref_leg + 0.25 * a[0:2], -38 deg, +38 deg), rate-limited to 3 rad/s
                        -> servo PWM (one servo is mirrored: reverse it in firmware)
every step:             duty_sent = 0.5 * duty_sent + 0.5 * a[2:4]     -> motor PWM (+ = forward)
```

The exact scales and limits are in the `meta` JSON of each policy file; the numbers above are run c's. The second and third networks hold the legs level, so
their two hip outputs are not used. Sign conventions:
- **Hips:** a positive angle raises the body.
- **IMU axes** match the robot body: x forward, y left, z up.
- **Wheels:** positive speed and duty drive the robot forward.

## A safer first step on hardware

Before the policy drives the motors, run it **in shadow mode**:
1. Log the sensors and the policy's outputs while the robot balances with its own program, or sits on a stand.
2. Compare the outputs with `policy_np.py` on the same logged data. They should match to floating-point precision.
3. Only then let the policy drive, with the wheels off the ground first.
