<p align="center">
  <img src="media/hero.gif" alt="The RoboCore wheel-leg robot balancing, driving, turning, lowering its body and spinning, under a learned controller" width="100%">
</p>

# A learned balance controller for RoboCore

A two-wheeled robot with jointed legs that **balances, drives, turns and changes its height**, controlled by a small
neural network that taught itself in simulation. The network is small enough to run on the **RoboCore V2 controller**
(ESP32-S3). It needs about 10,000 multiply-adds per decision, 100 decisions a second.

> **Status: simulation.** Every result on this page comes from simulations of the robot in MuJoCo, a physics simulator. The real robot balances and drives with
> its own program, and no learned network has run on it yet; see [the next steps](#status-and-next-steps). There are three networks. The first (run c) learned on
> the robot as we drew it. The [second and third](#the-networks-for-the-robot-we-built) (runs d and e) learned on robots matched to the one we built.

## What it can do

The first network controls the wheels and the legs of the robot as we drew it:

<table>
  <tr>
    <td width="33%"><img src="media/push.gif" alt="A 2 N push from the side; the robot rolls with it and recovers"></td>
    <td width="33%"><img src="media/turn.gif" alt="Driving at 0.3 m/s while turning at 2 rad/s, leaving a circular trail"></td>
    <td width="33%"><img src="media/height.gif" alt="The legs move the body from low to tall and back while it keeps balancing"></td>
  </tr>
  <tr>
    <td align="center"><b>Shrugs off a push</b><br>a 2 N shove for 0.1 s</td>
    <td align="center"><b>Drives and turns</b><br>0.3 m/s while turning at 2 rad/s</td>
    <td align="center"><b>Changes its height</b><br>legs from −38° to +38° while balancing</td>
  </tr>
</table>

On **20 robots with randomised masses, motors, servos, friction, delays and sensor errors**, it stays up through:
standing, pushes up to 1.5 N, driving forward and backward at 0.3 m/s, spinning on the spot, driving while turning,
stopping, driving with its body low or tall, and changing height. In every driving test its speed error is
**1.6–4× smaller** than the reference controller's. [All results →](docs/results.md)

## Meet the robot

<p align="center">
  <img src="media/anatomy.png" alt="The wheel-leg robot with its parts labelled: RoboCore V2 controller, MG90S hip servo, parallelogram links, DG01D-E gearmotor with encoder, 80 mm wheel" width="85%">
</p>

| | |
|---|---|
| **Brain** | RoboCore V2 controller: ESP32-S3 with an LSM6DSOX motion sensor on board |
| **Legs** | One MG90S servo per leg drives a parallelogram (45 mm links), so the motor box stays level as the body rises and falls |
| **Wheels** | Two red DG01D-E gearmotors with encoders, on 80 mm wheels |
| **Size** | 521 g as drawn, about 595 g as built (an estimate); leg travel −40° to +40°, standing at +20°; a tail skid to rest on when parked |

<p align="center">
  <img src="media/poses.png" alt="Three side views: low, standing and tall" width="85%">
</p>

The robot is drawn in Fusion 360. Its simulation model (URDF + MuJoCo) is in [`../urdf/`](../urdf/README.md).

## How it works

<p align="center">
  <img src="media/pipeline.svg" alt="Pipeline: CAD, physics model, training with PPO, policy file, RoboCore V2 controller" width="100%">
</p>

1. **Practice in simulation.** The robot practises in MuJoCo, a physics simulator, using reinforcement learning (PPO).
   - It earns points for following the speed, turn and height commands and for staying up.
   - It loses points for falling, straining the servos or wasting motor current.
   - 24 copies practise at once on a laptop: about 111 hours of practice in under an hour.
2. **Practise on many robots, not one.** Every attempt gets a slightly different robot: heavier or lighter, stronger
   or weaker motors, slower servos, a slippery or grippy floor, a tilted sensor. Random pushes come every few seconds.
   A policy that works on all of them has a much better chance of working on the real robot, which never matches the
   CAD exactly.
3. **See only what the board can see.** The policy gets the readings the RoboCore controller can actually measure:
   - the motion sensor's tilt and turn rates;
   - the wheel encoders;
   - the commands it sent last.

   They arrive with the same noise, rounding and delays as on the real board. An MG90S servo can't report its position,
   so the policy is never told the real leg angle either.

<p align="center">
  <img src="media/control_loop.svg" alt="Control loop: sensors, firmware inputs, the learned policy, firmware outputs, servos and motors, every 10 ms" width="100%">
</p>

More: [the training environment](docs/environment.md) · [running it on the controller](docs/sim_to_real.md)

## How the first network learned

<p align="center">
  <img src="media/learning.gif" alt="Four snapshots of training: after 0.25 M steps the robot falls at once, after 1.5 M it lasts a second, after 2 M it balances but a push knocks it over, after 40 M it recovers from the push and drives off" width="100%">
</p>

The same test at four points in training: stand, take a 1.5 N push, then drive off. The first three snapshots come from
a short run with the same recipe; the last is the final policy.

| Snapshot | Practice | What happens |
|---|---|---|
| 0.25 M steps | about 40 minutes | falls straight away |
| 1.5 M steps | about 4 hours | lasts about a second |
| 2 M steps | about 6 hours | balances, but the push knocks it over |
| 40 M steps | about 111 hours | recovers from the push and drives off |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="media/chart_learning_dark.png">
  <img src="media/chart_learning_light.png" alt="Training curves: seconds survived per 10 s attempt rises from under 1 to nearly 10 within 3 M steps, then settles near 9 as the training gets harder; speed error settles near 0.08 m/s" width="100%">
</picture>

## Results of the first network

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="media/chart_survival_dark.png">
  <img src="media/chart_survival_light.png" alt="Survival on 20 randomised robots per scenario: the learned policy and the reference LQR both reach 100 % on standing, driving, turning, stopping, low and tall driving and height changes; the policy is behind on pushes of 2 N and more" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="media/chart_tracking_dark.png">
  <img src="media/chart_tracking_light.png" alt="Speed error: the learned policy is 0.012 to 0.027 m/s, the LQR 0.030 to 0.067 m/s" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="media/chart_trace_dark.png">
  <img src="media/chart_trace_light.png" alt="Speed over time for a 0.3 m/s command and a stop: the learned policy follows the ramped command closely; the LQR lags, overshoots to 0.34 m/s and undershoots after stopping" width="100%">
</picture>

The comparison favours the reference controller (an LQR written for this robot). It reads the simulator's perfect state
1,000 times a second and knows each robot's true centre of mass. The learned policy works from noisy, delayed sensor
readings 100 times a second, as it would on the board.

### Where it still fails

<p align="center">
  <img src="media/failures.gif" alt="Two failures: a 2.5 N push knocks it over; driving tall with the centre of mass forward, it speeds up and tips forward" width="100%">
</p>

- **Hard pushes.** At 2.5 N it stays up on 25 % of robots (the LQR on 80 %), because the tall v3 body tips easily.
- **Driving tall with the centre of mass forward** (it stays up on 90 % of the robots). The robot creeps faster than commanded until its motors run
  out of torque, then tips forward. The fix is a correction term in the firmware that never saturates.
- **Hip servos work harder than they need to:** up to 0.18 N·m, against 0.20 for an MG90S.

These are the limits of the first network on the robot as drawn. The analysis is in [results](docs/results.md#where-it-still-fails-and-why).

## The networks for the robot we built

<p align="center">
  <img src="media/as_built.gif" alt="The robot as built, in simulation: the third network stands, drives, stops, turns on the spot and drives a curve" width="100%">
</p>

The robot we built differs from its drawing. It is heavier, its motors are faster, and its motion sensor reports a little late. We therefore made
[simulated robots that match recordings of the real one](docs/practice_robots.md) and trained two more networks on them. They drive the wheels while the legs
stay level.

On these robots, staying upright is no longer the difficult part. The question is how calmly the robot does it. We measure this as *shake*: the spread of the
speed at which the body rocks from front to back, in degrees per second. A lower number is calmer.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="media/chart_shake_dark.png">
  <img src="media/chart_shake_light.png" alt="Front-to-back shake in simulation, in degrees per second, for the third network and the robot's own program, with 3 degrees of play at each wheel. Standing: 8 and 13. Driving at 0.20 m/s: 12 and 8. Turning: 5 and 8. Recorded driving: 8 and 9. The limit while moving is 21." width="100%">
</picture>

- **The third network passes every part of [the test](docs/practice_robots.md#the-test).** It did not fall in 700 runs on seven matched robots, and it stays under
  our limit of 21 degrees per second while it drives and turns.
- **It is calmer than the robot's own program when it stands** (8 against 13 degrees per second) and when it turns (5 against 8).
- **The robot's own program is still better in two ways.** It drives straight ahead more smoothly (8 against 12), and it withstands hard pushes better.
- **The second network was a step on the way.** It stood calmly, but it shook more than the third in every task. We had only counted shake while it stood.

**About the 3 degrees of play.** *Play* is the small angle that a wheel can turn before its motor takes hold of it. The wheels of the real robot are firm on
their shafts, but there is always a little give in the gears, the leg joints and the tyres. From recordings we estimate 1.5 to 4.5° in total, and 3° is the
middle. It is an estimate, not a measurement, so we tested the whole range. The network passes at 4.5° as well.

[All the numbers, and what we got wrong →](docs/results.md)

## Why this matters for RoboCore

<table>
  <tr>
    <td width="40%"><img src="media/controller.jpg" alt="The RoboCore V2 controller board"></td>
    <td>
      The RoboCore V2 controller is a classroom robot board. This project shows it has room for <b>learned control</b>:
      a neural network, a motion sensor, two encoder motors and two servos, all on one ESP32-S3.
      <ul>
        <li>The trained policy is a 52 kB file of numbers: 95 inputs, two layers of 64, and 4 outputs.</li>
        <li>About 10,000 multiply-adds per decision. Estimated well under 1 ms on the ESP32-S3, against a 10 ms budget.</li>
        <li>The whole pipeline runs on one laptop, without a cloud GPU, in about an hour. The tools are open source.</li>
      </ul>
    </td>
  </tr>
</table>

## Try it yourself

Everything runs from this folder with [uv](https://docs.astral.sh/uv/) and Python 3.12. Driving the robot and making
the videos need only `mujoco`, `numpy` and `gymnasium`; training needs PyTorch.

Drive the trained robot with the keyboard (Up/Down speed, Left/Right turn, `=`/`-` height, Space stop, Backspace reset;
add `--dr` for a randomised robot):

```bash
uv run --no-project --python 3.12 --with mujoco --with numpy --with gymnasium mjpython play.py runs/ppo_v3_c/policy.npz
```

Compare it with the reference controller on the 15 test scenarios:

```bash
uv run --no-project --python 3.12 --with-requirements requirements.txt python evaluate.py --policy runs/ppo_v3_c/policy.npz
```

Drive the third network, on the robot as built. The viewer shows a robot with perfectly firm wheels; add `--dr` for a random practice robot with some play:

```bash
uv run --no-project --python 3.12 --with mujoco --with numpy --with gymnasium mjpython play.py runs/ppo_real2_e/best_policy.npz
```

Run the test for the robot as built, with 3° of play at each wheel (about half a minute):

```bash
uv run --no-project --python 3.12 --with-requirements requirements.txt python pass_test.py runs/ppo_real2_e/best_policy.npz --play 3 --first-start 100
```

Train your own (about an hour on an M1 Pro):

```bash
uv run --no-project --python 3.12 --with-requirements requirements.txt python train.py --name my_run --model v3 --steps 40e6
```

Remake the media on this page (needs ffmpeg):

```bash
uv run --no-project --python 3.12 --with mujoco --with numpy --with gymnasium --with pillow python tools/make_media.py all
```

```bash
uv run --no-project --python 3.12 --with-requirements requirements.txt --with matplotlib python tools/make_charts.py
```

On macOS the viewer needs `mjpython`, which comes with MuJoCo. Start it from a normal terminal.

## Status and next steps

| | |
|---|---|
| Done | Training environment; the first network for the robot as drawn, compared with a classical controller; seven simulated robots matched to the real one; a test that covers standing, pushes, driving and turning; the third network, which passes it |
| Next in simulation | A network that decides 200 times a second instead of 100, because delay causes a large part of the remaining shake; more practice with hard pushes; the legs moving again |
| Next on hardware | Record the robot standing on its new legs, to check the estimate of the play; measure the motors and the weight; then a first test of the third network, standing only |

## Documentation

- [The training environment](docs/environment.md): what the policy sees and does, the rewards, the randomisation.
- [Results](docs/results.md): all three networks, the robot's own program next to them, where they fail, and what we got wrong.
- [From simulation to the controller](docs/sim_to_real.md): the policy file, the firmware loop, what to measure first.
- [Practice robots](docs/practice_robots.md): simulated robots matched to the real one, the play in the wheels, and the test.

## Files

| File | What it is |
|---|---|
| `wheel_leg_env.py` | the Gymnasium environment: sensing, actions, rewards, randomisation, pushes, curriculum |
| `train.py`, `vec_batched.py` | PPO training (Stable-Baselines3), with several environments per worker process |
| `export_policy.py`, `policy_np.py` | export a trained model to `policy.npz`, and run it with NumPy only |
| `evaluate.py` | the 15 test scenarios, against the reference LQR |
| `pass_test.py`, `pass_results/` | the test before the real robot: seven robots matched to its recordings, standing, pushes, driving and turning, against the robot's own program and fixed limits |
| `play.py`, `demo_video.py` | keyboard viewer; captioned demo video |
| `tools/` | `make_media.py`, `make_charts.py` and `render_kit.py`: everything in `media/`; `train_and_test.sh`: a long run, then the test on every saved version; `limits_check.py`: how hard a policy can be pushed; `delay_probe.py`: what the delays cost; `fw_phone.cpp`: drives the robot's own program in the test |
| `runs/ppo_real2_e/` | the third network, for the robot as built, wheels only (`best_policy.npz`), with its settings and training log |
| `runs/ppo_real1_d/` | the second network, wheels only; it stands well but shakes while driving |
| `runs/ppo_v3_c/` | the first network, for the robot as drawn with moving legs, its settings, training log and evaluation (`eval.md`) |
| `runs/ppo_v2_a/`, `runs/ppo_v2_b/` | earlier policies for the v2 robot |

---

Part of [RoboCore](https://github.com/Plastal-Bot-Builders/RoboCoreDocumentation), designed and built in Zambia by
**Plastal-Bot Builders** (Lusaka). MIT licence.
