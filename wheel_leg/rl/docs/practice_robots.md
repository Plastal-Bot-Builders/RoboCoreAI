# Practice robots, and the test before a network may go on the robot

The first network (run c) learned on the robot as we drew it. The robot we built is heavier, its motors are faster, and its motion sensor reports a little
late. This page explains how we made simulated robots that behave like the real one, how the second and third networks practised on them, and which test a
network must pass before we consider it for the real robot.

Everything here is simulation. The real robot balances with its own program, and no learned network has run on it yet.

[← back to the overview](../README.md) · [results](results.md)

## Seven robots matched to the real one

While we developed the robot's own program, the real robot rolled away with one version, buzzed with another and wiggled from left to right with a third. We
adjusted simulated robots until each version made them do the same. Seven different combinations of strength, friction and delay managed this, so we kept all
seven instead of choosing one. A network that works on all of them does not depend on one lucky guess.

A network that is only trained on seven robots could learn them by heart. During training, each attempt therefore uses a new robot, drawn at random from
ranges that cover all seven and go beyond them.

| Item | First network | Second and third networks | Where the numbers come from |
|---|---|---|---|
| Legs | every leg angle | held level and stiff | the legs of the first build jammed |
| Top speed of the wheels | 18 rad/s ± 15 % | 26 rad/s ± 10 % | measured: 26.1 rad/s |
| Motor strength | 0.14 N·m ± 20 % | 0.10 to 0.45 N·m | the seven matched robots use 0.18 to 0.45 |
| Friction in the gears | small | 6 to 22 % of the strength, different for each wheel | matched robots: 7 to 20 % |
| Play at each wheel | none | 0 to 9° (second), 0 to 6° (third) | see [below](#how-much-play-the-wheels-have) |
| Inertia of the gearbox | fixed | × 0.25 to × 2 | uncertain, so the range is wide |
| Delay of the motion sensor | none | 1 to 13 ms | matched robots: 3 to 11 ms |
| Delay of the motors | 1 to 6 ms | 2 to 8 ms, then a gradual response of 2 to 7 ms | matched robots: 5 ms and 5 ms |
| Weight | 521 g ± 15 % per part | about 521 to 621 g (second), about 545 to 640 g (third) | estimate for the robot as built: 595 g |
| Pushes | up to 2.5 N | up to 1.5 N | the test uses 1 N |

The third network also differs from the second in two important ways. It practised on the shape and weight of the robot as built
(`robocore_wheel_leg_v4`), and it lost points for shaking while it drove and turned. The second network only lost points for shaking while it stood.

In the code, these settings are `practice_real1()` for the second network and `practice_real2()` for the third, in `wheel_leg_env.py`.

## How much play the wheels have

*Play* is the small angle that a wheel can turn before its motor takes hold of it. The wheels of the robot we built sit firmly on their shafts. Between a
motor and the floor there is still a little give, in the teeth of the gears, in the joints of the legs and in the tyre. The simulation collects all of it in
one number, the play at each wheel.

We first estimated 8 to 9°, from a simplified model that could only move in two dimensions. That was too much. We repeated the comparison with the full
three-dimensional model, with the robot's own program standing still, against four recordings of the real robot. A lower error means a better match, and an
error of 1 means that the rocking differs by about a quarter in size, or by about one rocking per second in speed:

| Play at each wheel | none | 1° | 2° | 3° | 4° | 5° | 7° | 9° |
|---|---|---|---|---|---|---|---|---|
| Error of the best matches | 4.9 | 2.1 | 1.6 | 1.6 | 1.7 | 1.8 | 2.3 | 2.6 |

- **A play of about 1.5 to 4.5° matches best,** which is 1 to 3 mm at the edge of the tyre. We use 3° for the main results and test the whole range.
- **Without any play, the simulated robot is far calmer than the real one was.** Some give was therefore present, but the recordings cannot show where. The
  first legs were loose at their joints, and stiffer legs have been designed since.
- **This is an estimate from recordings, not a measurement.** A recording with the new legs can be put through the same comparison.

The play matters because it causes most of the remaining shake, as the [results](results.md#play-causes-most-of-the-shake) show.

## The test

`pass_test.py` starts each of the seven robots 20 times and gives it five tasks. Each start has small unknowns of its own, such as a balance point that is up
to 3 mm off and a sensor that is up to 1° crooked. The network and the robot's own program receive the same ones.

1. Stand for 6 seconds.
2. Take a push of 1 N, forwards or backwards.
3. Drive at 0.20 m/s and then stop.
4. Turn on the spot at 1 rad/s.
5. Follow 12 seconds of driving commands that were recorded on the real robot.

*Shake* is the spread (the standard deviation) of the speed at which the body rocks from front to back, in degrees per second. While the robot moves, only
rocking that is faster than about twice a second counts, because a robot has to lean to drive. *Wag* is the same measure for turning from left to right.

| Rule | Limit |
|---|---|
| Falls, and touches of the tail skid | none in 700 runs |
| Shake and wag while standing | no more than the robot's own program on the same robots |
| Shake while driving, turning and following the recorded commands | 21 degrees per second, and 33 for the worst robot |
| Wag while moving | 15 degrees per second |
| Average speed and turning rate | within 15 % of the command |

All values are medians over the seven robots. The first version of this test measured shake only while the robot stood. The second network passed it and then
drove badly when we steered it by hand, so we added the rules for moving. A pass is still not the last word, and we always watch a network drive as well.

Run the test on the third network with 3° of play (about half a minute). The option `--first-start 100` uses starts that played no part in choosing the network,
which is how the published numbers were made:

```bash
uv run --no-project --python 3.12 --with-requirements requirements.txt python pass_test.py runs/ppo_real2_e/best_policy.npz --play 3 --first-start 100
```

The option `--firmware` adds the comparison with the robot's own program. It compiles the program of the controller board, which is not part of this
repository, so the results of that comparison are stored in `pass_results/`. Without the board's files, the test replaces the recorded commands with a short
built-in sequence, and the numbers for that task differ slightly.

## Training one yourself

`tools/train_and_test.sh <name> <steps>` trains on the practice robots, tests every saved version and keeps the best. It needs the board's program for the
comparison. `train.py --robot real2` trains without the test. Options such as `--kt`, `--play-max` and `--mass` replace an estimated range with a measured
value.

## What we still have to measure

| Measurement | Option | Until then |
|---|---|---|
| Strength of the motors | `--kt` | 0.10 to 0.45 N·m |
| Play at each wheel, with the new legs | `--play-max` | 0 to 6° |
| Weight, ready to run | `--mass` | 545 to 640 g |
| Inertia of the gearbox, from how fast a free wheel speeds up | `--armature` in the test | × 0.25 to × 2 |
| Encoder counts for one turn of a wheel | none: a constant in the code | 585, calculated from the motor's gear ratio |
