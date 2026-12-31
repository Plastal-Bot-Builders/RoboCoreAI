# Wheel-leg v2: reference LQR in the RL environment

## Nominal robot

| Scenario | Ctrl | Stays up | Speed RMS err (m/s) | Turn RMS err (rad/s) | Last 1 s speed / set | Last 1 s turn / set | Max tilt (deg) | Max hip torque (N·m) | Max duty | Mean (I/I_stall)² | Foot on floor (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stand | LQR | yes | 0.006 | 0.00 | +0.00 / +0.00 | +0.00 / +0.0 | 2.6 | 0.045 | 0.08 | 0.000 | 0.00 |
| push 1.5 N | LQR | yes | 0.098 | 0.00 | -0.03 / +0.00 | +0.00 / +0.0 | 2.8 | 0.046 | 0.80 | 0.002 | 0.00 |
| push 2.0 N | LQR | yes | 0.130 | 0.00 | -0.03 / +0.00 | +0.00 / +0.0 | 4.2 | 0.046 | 1.00 | 0.004 | 0.00 |
| push 2.5 N | LQR | yes | 0.169 | 0.00 | -0.03 / +0.00 | +0.00 / +0.0 | 5.8 | 0.047 | 1.00 | 0.005 | 0.00 |
| push 3.0 N | LQR | yes | 0.292 | 0.00 | -0.02 / +0.00 | +0.00 / +0.0 | 7.2 | 0.048 | 1.00 | 0.007 | 0.00 |
| drive 0.30 | LQR | yes | 0.049 | 0.00 | +0.30 / +0.30 | -0.00 / +0.0 | 6.9 | 0.045 | 0.52 | 0.002 | 0.00 |
| reverse 0.30 | LQR | yes | 0.046 | 0.00 | -0.30 / -0.30 | +0.00 / +0.0 | 2.7 | 0.046 | 0.52 | 0.002 | 0.00 |
| spin 2.0 | LQR | yes | 0.002 | 0.02 | +0.00 / +0.00 | +2.00 / +2.0 | 2.6 | 0.045 | 0.28 | 0.002 | 0.00 |
| drive 0.30 + turn 2.0 | LQR | yes | 0.047 | 0.04 | +0.30 / +0.30 | +2.00 / +2.0 | 6.7 | 0.051 | 0.76 | 0.003 | 0.00 |
| stop from 0.30 | LQR | yes | 0.074 | 0.00 | +0.15 / +0.00 | +0.00 / +0.0 | 6.9 | 0.046 | 0.52 | 0.002 | 0.00 |
| low -20 + drive 0.20 | LQR | yes | 0.033 | 0.00 | +0.12 / +0.20 | -0.00 / +0.0 | 15.7 | 0.059 | 0.36 | 0.001 | 0.00 |
| high +55 + drive 0.30 | LQR | yes | 0.047 | 0.00 | +0.15 / +0.30 | +0.00 / +0.0 | 3.1 | 0.058 | 0.52 | 0.002 | 0.00 |
| height sweep | LQR | yes | 0.033 | 0.00 | +0.01 / +0.00 | -0.00 / +0.0 | 13.9 | 0.073 | 0.17 | 0.000 | 0.00 |
| push 1.5 N driving + turning | LQR | yes | 0.105 | 0.45 | +0.30 / +0.30 | +2.00 / +2.0 | 6.7 | 0.057 | 1.00 | 0.004 | 0.00 |

## 10 randomised robots (masses, centre of mass, motors, servos, friction, delays, sensor bias)

| Scenario | Ctrl | Survival | Speed RMS err (m/s) | Turn RMS err (rad/s) | Max hip torque (N·m) | Max duty | Mean (I/I_stall)² | Foot on floor (s) |
|---|---|---|---|---|---|---|---|---|
| stand | LQR | 100 % | 0.007 | 0.01 | 0.047 | 0.26 | 0.000 | 0.00 |
| push 1.5 N | LQR | 100 % | 0.099 | 0.03 | 0.048 | 0.80 | 0.002 | 0.00 |
| push 2.0 N | LQR | 100 % | 0.133 | 0.03 | 0.049 | 0.98 | 0.004 | 0.00 |
| push 2.5 N | LQR | 100 % | 0.181 | 0.04 | 0.049 | 1.00 | 0.005 | 0.00 |
| push 3.0 N | LQR | 50 % | 0.224 | 0.05 | 0.052 | 1.00 | 0.006 | 0.00 |
| drive 0.30 | LQR | 100 % | 0.047 | 0.01 | 0.047 | 0.53 | 0.002 | 0.00 |
| reverse 0.30 | LQR | 100 % | 0.049 | 0.01 | 0.048 | 0.54 | 0.002 | 0.00 |
| spin 2.0 | LQR | 100 % | 0.004 | 0.03 | 0.048 | 0.32 | 0.002 | 0.00 |
| drive 0.30 + turn 2.0 | LQR | 100 % | 0.046 | 0.05 | 0.052 | 0.75 | 0.003 | 0.00 |
| stop from 0.30 | LQR | 100 % | 0.072 | 0.02 | 0.048 | 0.53 | 0.002 | 0.00 |
| low -20 + drive 0.20 | LQR | 100 % | 0.033 | 0.01 | 0.060 | 0.39 | 0.001 | 0.00 |
| high +55 + drive 0.30 | LQR | 100 % | 0.049 | 0.02 | 0.062 | 0.53 | 0.002 | 0.00 |
| height sweep | LQR | 100 % | 0.032 | 0.01 | 0.076 | 0.29 | 0.000 | 0.00 |
| push 1.5 N driving + turning | LQR | 70 % | 0.096 | 0.36 | 0.060 | 1.00 | 0.004 | 0.00 |

LQR: 1 kHz, true state (privileged). PPO: 100 Hz, noisy, quantised and delayed measurements. Errors leave out the first 0.5 s after each command change.
