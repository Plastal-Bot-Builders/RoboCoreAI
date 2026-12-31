# Results

All results on this page come from simulation. The real robot balances and drives with its own program, and none of the networks has run on it yet (see
[from simulation to the controller](sim_to_real.md)).

We have trained three networks for the robot. In the code and the folders they are called *runs*:

| Network | Run | Learned on | What it controls | Result |
|---|---|---|---|---|
| [First](#the-first-network-run-c-on-the-robot-as-drawn) | `ppo_v3_c` | the robot as we drew it | wheels and legs | drives well on the drawn robot, and shakes strongly on the robot as built |
| [Second](#the-second-network-run-d) | `ppo_real1_d` | robots matched to the real one | wheels, with the legs level | stands calmly, but shakes too much while driving if the wheels have more than about 4° of play |
| [Third](#the-third-network-run-e) | `ppo_real2_e` | the same, with the body as built and a cost for shaking while moving | wheels, with the legs level | **passes every part of the test** for 0 to 4.5° of play |

[← back to the overview](../README.md)

## The third network: run e

**It passes the full test, driving included. It stands more calmly than the robot's own program, and it is still rougher when it drives straight ahead.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../media/chart_shake_dark.png">
  <img src="../media/chart_shake_light.png" alt="Front-to-back shake in simulation, in degrees per second, for the third network and the robot's own program, with 3 degrees of play at each wheel. Standing: 8 and 13. Driving at 0.20 m/s: 12 and 8. Turning: 5 and 8. Recorded driving: 8 and 9. The limit while moving is 21." width="100%">
</picture>

The network continued from the second one and practised for another 60 million steps, which took 73 minutes on a laptop. We tested nine saved versions and
kept the one after 40 million steps. The numbers below come from new starts that played no part in that choice: seven simulated robots matched to the real
one, with 20 starts each. *Shake* is the spread of the body's front-to-back rocking speed in degrees per second, so a lower number is calmer. *Play* is the
small angle a wheel can turn before its motor takes hold; we estimate 1.5 to 4.5° for the real robot. Both are explained in
[practice robots](practice_robots.md).

| Play at each wheel | | Falls in 700 runs | Standing | Driving at 0.20 m/s | Turning at 1 rad/s | Recorded driving | Test |
|---|---|---|---|---|---|---|---|
| **3°** (middle of the estimate) | first network | 1 | 140 | 102 | 135 | 134 | not passed |
| | second network | 0 | 10 | 16 | 11 | 9 | passed |
| | **third network** | **0** | **8** | **12** | **5** | **8** | **passed** |
| | the robot's own program | 0 | 13 | 8 | 8 | 9 | |
| **4.5°** (top of the estimate) | second network | 0 | 13 | 24 | 20 | 14 | not passed |
| | **third network** | **0** | **9** | **19** | **16** | **12** | **passed** |
| | the robot's own program | 0 | 17 | 13 | 15 | 14 | |
| Limit | | 0 | no more than the robot's own program | 21 | 21 | 21 | |

The falls of the robot's own program were counted over fewer runs: 140 for standing and 42 for each of the three moving tasks.

- **It shakes less than the second network in every task,** by between 14 and 48 %.
- **Compared with the robot's own program,** it is clearly calmer when it stands and slightly calmer on the recorded driving. When it turns, it is calmer at 3°
  and about equal at 4.5°. When it drives straight ahead at a steady speed, the robot's own program is smoother: 8 against 12.
- **The weight hardly matters.** At 545 g and at 640 g, the results stay within about 1 degree per second of those at 595 g.
- **Hard pushes are its limit.** With pushes of a tenth of a second and 3° of play, it did not fall in 56 runs each at 1.5 N and 2 N. It fell in 8 of 56 at
  2.5 N and in 41 of 56 at 3 N. In a separate comparison at 3 N, the network fell in 38 of 42 runs and the robot's own program in 22 of 42.

### Play causes most of the shake

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../media/chart_play_dark.png">
  <img src="../media/chart_play_light.png" alt="Shake while driving against the play at each wheel, in simulation. Without play all three controllers shake at 2 degrees per second or less. At 4.5 degrees of play the second network reaches 24, the third 19 and the robot's own program 13. The limit is 21." width="100%">
</picture>

With perfectly firm wheels, every controller drives almost without shaking. The shake grows with the play for all of them, the robot's own program included.
The third network stays under the limit up to the top of our estimate, but not beyond it. At 8.7°, far outside the estimate, it shakes at 39 degrees per
second while driving, and the robot's own program at 43. Neither of them falls.

### What could make it better

- **More of the same training will not help.** The score stopped improving after about 5 million of the 60 million steps.
- **A shorter delay would.** The network decides 100 times a second and its commands are smoothed, while the robot's own program reads its sensor 200 times a
  second. When we removed almost all delays in the simulation, the shake while driving fell from 12 to 8 at 3° of play, and from 19 to 13 at 4.5°
  (`tools/delay_probe.py`). A network that decides 200 times a second is therefore the first thing to try next.

## The second network: run d

`runs/ppo_real1_d/best_policy.npz` practised for 150 million steps in about three hours, on robots that copy the real one. It stands calmly and did not
fall in any run of the test. Its weak point is driving: at 4.5° of play it shakes at 24 degrees per second, above the limit of 21. The third network was trained to correct this.

The files in `pass_results/ppo_real1_d/` come from the earlier tests of this network. They used 8 to 9° of play, which we now know is too much, and an older
version of the body. Their numbers are therefore higher than those above: 18 degrees per second while standing, 44 while driving and 38 while turning.

## What we got wrong

- **We first tested the wrong thing.** Our test measured shake only while the robot stood, and so did the training. The second network passed and then drove
  badly when we steered it by hand. The test now measures driving and turning as well, and the training of the third network did the same.
- **We overestimated the play in the wheels.** Our first estimate was 8 to 9°, from a simplified model. The wheels of the real robot are firm, and a better
  comparison with the recordings gives 1.5 to 4.5°. The earlier results made every controller look shakier than it is.
- **We practised on an old drawing.** The second network learned on a body that the design had already moved past. Testing it on the current body gave almost
  the same results, so this mistake cost little.

## The first network: run c, on the robot as drawn

This network controls the legs as well as the wheels, so it can also change the height of the body. It learned on the CAD model, with a perfect motion sensor
and no play in the wheels. On that model it drives well. On robots matched to the real one it shakes strongly, as the first table on this page shows, so it is
not suitable for the robot as built.

`runs/ppo_v3_c/`: 40 million steps from scratch, in 58 minutes on a laptop. Full report: `runs/ppo_v3_c/eval.md`.

### How it was evaluated

`evaluate.py` drives the learned policy and the reference controller through 15 scripted scenarios:
- once on the nominal robot;
- then on **20 randomised robots**, seeds 1000–1019, with the same randomisation as training (see
  [the training environment](environment.md)).

**The comparison favours the LQR:**
- **Reference LQR** (`../../urdf/view.py`, written for this robot): runs at 1 kHz on the simulator's
  **true** state, including each randomised robot's true centre of mass and motor constants, with no delays and no
  sensor noise. An LQR (linear-quadratic regulator) is a classical balance controller, calculated from the robot's physics.
- **Learned policy (PPO):** runs at 100 Hz on noisy, quantised and delayed measurements, as it would on the real board.

**Definitions:**
- **Fall:** a tilt over 0.7 rad, or the body or a shin touching the floor.
- **Speed and turn errors:** RMS against each controller's own ramped reference, leaving out the first 0.5 s after each
  command change. They are averaged over the robots that stayed up.

### All scenarios

| Scenario | Survival LQR | Survival PPO | Speed error LQR (m/s) | Speed error PPO (m/s) | Duty change / step LQR | Duty change / step PPO | Peak hip torque LQR (N·m) | Peak hip torque PPO (N·m) |
|---|---|---|---|---|---|---|---|---|
| stand | 100 % | 100 % | 0.007 | 0.007 | 0.000 | 0.014 | 0.087 | 0.132 |
| push 1.5 N | 100 % | 100 % | 0.107 | 0.090 | 0.005 | 0.021 | 0.087 | 0.140 |
| push 2.0 N | 100 % | 95 % | 0.147 | 0.148 | 0.006 | 0.021 | 0.087 | 0.155 |
| push 2.5 N | 80 % | 25 % | 0.206 | 0.205 | 0.006 | 0.020 | 0.089 | 0.176 |
| push 3.0 N | 5 % | 0 % | 0.276 | – | 0.006 | – | 0.090 | – |
| drive 0.30 m/s | 100 % | 100 % | 0.044 | **0.012** | 0.001 | 0.013 | 0.087 | 0.132 |
| reverse 0.30 m/s | 100 % | 100 % | 0.044 | **0.027** | 0.001 | 0.013 | 0.087 | 0.132 |
| spin 2 rad/s | 100 % | 100 % | 0.005 | 0.009 | 0.001 | 0.013 | 0.087 | 0.132 |
| drive 0.30 + turn 2.0 | 100 % | 100 % | 0.043 | **0.018** | 0.001 | 0.012 | 0.088 | 0.132 |
| stop from 0.30 | 100 % | 100 % | 0.067 | **0.016** | 0.002 | 0.014 | 0.087 | 0.132 |
| low −38° + drive 0.20 | 100 % | 100 % | 0.030 | **0.017** | 0.001 | 0.012 | 0.074 | 0.122 |
| low −38° drive, then stop and rise | 100 % | 100 % | 0.043 | **0.016** | 0.002 | 0.013 | 0.095 | 0.135 |
| high +38° + drive 0.30 | 100 % | 90 % | 0.039 | **0.020** | 0.001 | 0.014 | 0.104 | 0.142 |
| height sweep −38° → +38° | 100 % | 100 % | 0.033 | **0.014** | 0.002 | 0.013 | 0.095 | 0.135 |
| push 1.5 N while driving + turning | 35 % | 0 % | 0.114 | – | 0.003 | – | 0.098 | – |

On the nominal robot, the policy completes every scenario except the 2.5 N and 3 N pushes and the push while driving and
turning. The LQR also falls at 3 N.

### Where it still fails, and why

**Tall driving with the centre of mass forward (90 %).** Robots whose centre of mass sits a few millimetres forward
fail like this:
1. Driving tall, the robot creeps about 0.04 m/s faster than commanded.
2. The travel-error integrator hits its ±5 cm clip within about 1.25 s and stops correcting.
3. The speed keeps creeping up, and the body leans further forward.
4. At about 0.5 m/s the wheels turn at about 12.5 of their 18 rad/s no-load speed, so back-EMF leaves almost no torque
   to catch the lean, and the robot falls forward.

The motors were not at their limit before the creep (60–77 % duty). This was 4 of 10 robots at 20–28 M steps and
1 in 10 at 40 M. A leaky integrator, one that never saturates, should remove it.

**Pushes of 2.5 N and more.** The v3 body is 48 mm taller than v2's, so a push at the top tips it harder. The LQR
survives 80 % at 2.5 N, the policy 25 %. Training pushes are spread evenly between 0 and 2.5 N, so only a small share
are close to 2.5 N; more practice at the top of that range is one fix.

**Hip servo load.** The policy's peak hip torque is 0.12–0.18 N·m, against the LQR's 0.07–0.10 and the MG90S's 0.20.
It moves its hips more than it needs to; a tighter hip-torque penalty for v3 (from 0.12 down to about 0.10 N·m) should
help keep the servos cool.

**Motor chatter.** The duty filter halved the chatter compared with run b: 0.012–0.021 per 10 ms step, down from
0.02–0.035. It is still about 10× the LQR's, partly because the LQR sees perfect sensors.

## Earlier runs on the second design of the robot (v2)

| Run | What | Steps / time |
|---|---|---|
| `ppo_v2_a` | from scratch, on the first v2 geometry (rev 0; legs −20 to +55°, wheel torque capped at 0.14 N·m) | 30 M / 42 min |
| `ppo_v2_b` | fine-tuned from a on v2 rev 1 (hips 6 mm back, wheel cap 0.20 N·m, legs −30 to +55°) | 20 M / 34 min |

Run b on v2 rev 1, 20 randomised robots:
- **100 %:** standing, pushes up to 2 N, all driving and turning, stopping, height sweeps.
- **Speed error:** 0.015–0.034 m/s, against the LQR's 0.047.
- **Behind the LQR:**

| Scenario | Run b | LQR |
|---|---|---|
| 2.5 N push | 75 % | 100 % |
| 3 N push | 15 % | 60 % |
| low −30°, then stop and rise | 75 % | 100 % |
| a push while driving and turning | 5 % | 65 % |

**Finding: low legs on v2 were very sensitive to the centre of mass.** At −30° the centre of mass was only 23.5 mm
above the axle:
- a 3–5 mm centre-of-mass error shifted the balance point by 7–12°, against a foot clearance of 9.2 mm;
- with the centre of mass 2.4 mm or more behind nominal, the rear foot dragged and the policy ran away backwards;
- the privileged LQR coped up to 4.7 mm.

The v3 body sits 48 mm higher, with its centre of mass 52–86 mm above the axle, and its tail skid is 30 mm clear. On v3,
low driving works on all 20 robots.

**Lessons that went into run c:**
- **Fine-tuning helped little,** because run a's action noise had collapsed to 0.033. Run c added an exploration floor.
- **Chatter came from encoder quantisation and sensor noise.** Run c added a firmware duty filter.
- **Rare situations need oversampling.** Run c oversamples low legs and fast driving while turning.

Run a's and b's reports are in `runs/ppo_v2_a/eval.md` and `runs/ppo_v2_b/eval.md`. `runs/ppo_v2_a/eval_rev1.md`
re-evaluates run a on v2 rev 1.
