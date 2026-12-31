<p align="center">
  <a href="wheel_leg/rl/README.md"><img src="branding/banner.png" alt="RoboCore AI. Learn. Balance. Drive. A robot that taught itself to move, in simulation, small enough to run on the RoboCore V2 controller. Designed and built in Zambia." width="100%"></a>
</p>

<p align="center">
  <img alt="Simulation: MuJoCo" src="https://img.shields.io/badge/simulation-MuJoCo-F2B01E?style=for-the-badge&labelColor=1B2A41">
  <img alt="Learning: PPO" src="https://img.shields.io/badge/learning-PPO-F2B01E?style=for-the-badge&labelColor=1B2A41">
  <img alt="Board: ESP32-S3" src="https://img.shields.io/badge/board-ESP32--S3-F2B01E?style=for-the-badge&labelColor=1B2A41">
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-F2B01E?style=for-the-badge&labelColor=1B2A41">
  <img alt="Licence: MIT" src="https://img.shields.io/badge/licence-MIT-F2B01E?style=for-the-badge&labelColor=1B2A41">
</p>

<p align="center">
  <b>RoboCore AI</b> is where RoboCore robots learn to move.<br>
  Our first robot taught itself to balance on two wheels, drive, turn and change its height,<br>
  in simulation, with a brain small enough for the RoboCore classroom board.
</p>

<p align="center">
  Everything here comes from simulation so far. The real robot balances with its own program,<br>
  and no learned network has run on it yet.
</p>

<p align="center">
  <img src="wheel_leg/rl/media/hero.gif" alt="The wheel-leg robot balancing, driving, turning, lowering its body and spinning, under its learned controller" width="100%">
</p>

<p align="center">
  <img src="branding/stats.png" alt="100 decisions per second from the robot's own sensors; 10,432 multiply-adds per decision, which fits the ESP32-S3; 111 hours of practice simulated in 58 minutes on a laptop; up to 4 times smaller speed error than the reference controller" width="100%">
</p>

## The first project: a robot that balances on two wheels

A two-wheeled robot with jointed legs practised for **111 hours** in a physics simulation of its own CAD, motors,
servos and sensors, then summed up what it learned in a **52 kB** file. It also copes with robots that are somewhat heavier or
lighter, stronger or weaker, or slower to respond than the drawing, because it practised on many variations of it.

<table>
  <tr>
    <td width="33%"><img src="wheel_leg/rl/media/push.gif" alt="Recovering from a 2 N push"></td>
    <td width="33%"><img src="wheel_leg/rl/media/turn.gif" alt="Driving at 0.3 m/s while turning at 2 rad/s, leaving a circular trail"></td>
    <td width="33%"><img src="wheel_leg/rl/media/height.gif" alt="Raising and lowering its body while it keeps balancing"></td>
  </tr>
  <tr>
    <td align="center"><b>Shrugs off a push</b></td>
    <td align="center"><b>Drives and turns</b></td>
    <td align="center"><b>Changes its height</b></td>
  </tr>
</table>

<p align="center"><a href="wheel_leg/rl/README.md"><b>Explore the full project →</b></a></p>

## Watch it learn

<p align="center">
  <img src="wheel_leg/rl/media/learning.gif" alt="Four snapshots of training: falling at once after 40 minutes of practice, lasting a second after 4 hours, balancing but knocked over by a push after 6 hours, recovering and driving off after 111 hours" width="100%">
</p>

The same test after 40 minutes, 4 hours, 6 hours and 111 hours of practice: stand, take a push, drive off.

## How it works

<p align="center">
  <img src="wheel_leg/rl/media/pipeline.svg" alt="Pipeline: Fusion 360 CAD, physics model, training with PPO, policy file, RoboCore V2 controller" width="100%">
</p>

## Tested on 20 variations of the robot

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="wheel_leg/rl/media/chart_survival_dark.png">
  <img src="wheel_leg/rl/media/chart_survival_light.png" alt="Survival on 20 randomised robots per scenario, the learned policy against a reference LQR: both 100 % on standing, driving, turning, stopping, low and tall driving and height changes; the policy is behind on pushes of 2 N and more" width="100%">
</picture>

Every robot in this test of the first network has different masses, motors, servos, friction, delays and sensor errors. The learned controller
stays up through standing, driving, turning, stopping and height changes, and follows the speed command up to 4× more
closely than the reference controller. Hard pushes are still its weak spot, and the [results](wheel_leg/rl/docs/results.md)
say why.

## From the drawing to the robot we built

The first network learned on the robot as we drew it. The robot we built is heavier, its motors are faster and its motion sensor reports a little late. We
therefore made simulated robots that match recordings of the real one, and trained two more networks on them. They drive the wheels while the legs stay level.

<p align="center">
  <img src="wheel_leg/rl/media/as_built.gif" alt="The robot as built, in simulation: the third network stands, drives, stops, turns on the spot and drives a curve" width="100%">
</p>

The newest one, the third network, passes our full test for the real robot: standing, pushes, driving, turning and a recorded drive. The chart shows how much
the body rocks from front to back in each task. A lower number is calmer.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="wheel_leg/rl/media/chart_shake_dark.png">
  <img src="wheel_leg/rl/media/chart_shake_light.png" alt="Front-to-back shake in simulation, in degrees per second, for the third network and the robot's own program, with 3 degrees of play at each wheel. Standing: 8 and 13. Driving at 0.20 m/s: 12 and 8. Turning: 5 and 8. Recorded driving: 8 and 9. The limit while moving is 21." width="100%">
</picture>

- **It did not fall in 700 test runs** on seven simulated robots matched to the real one.
- **It is calmer than the robot's own program** when it stands and when it turns.
- **The robot's own program is still better in two ways.** It drives straight ahead more smoothly, and it withstands hard pushes better.
- **These are results from simulation.** The next step is a first test on the real robot, standing only.

The *3° of play* in the chart is the small angle a wheel can turn before its motor takes hold of it. The wheels of the real robot are firm on their shafts; the
number stands for the little give in the gears, the leg joints and the tyres together. We estimated it from recordings, and we tested the network over the
whole range of the estimate, from 1.5 to 4.5°.

<p align="center"><a href="wheel_leg/rl/docs/results.md"><b>All the results, and what we got wrong →</b></a></p>

## Meet the robot

<table>
  <tr>
    <td width="62%"><img src="wheel_leg/rl/media/anatomy.png" alt="The wheel-leg robot with its parts labelled"></td>
    <td>
      <b>RoboCore wheel-leg robot</b>
      <ul>
        <li><b>Brain:</b> the RoboCore V2 controller, with an ESP32-S3 and a motion sensor</li>
        <li><b>Legs:</b> one MG90S servo per leg, driving a parallelogram</li>
        <li><b>Wheels:</b> two DG01D-E gearmotors with encoders</li>
        <li><b>Weight:</b> 521 g as drawn for the first network; about 595 g as built (estimate)</li>
      </ul>
      Designed in Fusion 360 and simulated in MuJoCo.
    </td>
  </tr>
</table>

## Try it

Drive the trained robot from your keyboard, in simulation. You need [uv](https://docs.astral.sh/uv/); it fetches Python and the
packages. From `wheel_leg/rl/`:

```bash
uv run --no-project --python 3.12 --with mujoco --with numpy --with gymnasium mjpython play.py runs/ppo_v3_c/policy.npz
```

That is the first network, which also moves the legs. For the third network, on the robot as built, use `runs/ppo_real2_e/best_policy.npz` instead.

Use `mjpython` on macOS and `python` elsewhere. Then: Up/Down for speed, Left/Right to turn, `=`/`-` for height (first network only), Space to stop.

## What's in this repository

| Folder | What it holds |
|---|---|
| [`wheel_leg/rl/`](wheel_leg/rl/README.md) | the learned controllers: training, evaluation, the test for the robot as built, viewer, trained policies, docs and media |
| [`wheel_leg/urdf/`](wheel_leg/urdf/README.md) | the robot's simulation models (URDF + MuJoCo; v4 is the robot as built), viewer and reference controller |
| `branding/` | the banner and stats strip, made by `tools/make_branding.py` in the RoboCore brand |
| `tools/` | `make_branding.py` remakes the branding |

The mechanical design of the robot, with its CAD and print files, is in the
[RoboCore design sources](https://github.com/Plastal-Bot-Builders/RoboCoreDocumentation).

---

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="branding/src/logo_cream.svg">
    <img src="branding/src/logo_navy.svg" alt="RoboCore Zambia" width="220">
  </picture>
</p>

<p align="center">
  <b>Designed and built in Zambia</b> by <b>Plastal-Bot Builders</b>, Lusaka.<br>
  <a href="https://www.plastalbotbuilders.com/robocore">plastalbotbuilders.com/robocore</a> ·
  <a href="https://github.com/Plastal-Bot-Builders/RoboCoreDocumentation">RoboCore design sources</a> ·
  MIT licence (<a href="LICENSE">LICENSE</a>)
</p>
