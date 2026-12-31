# Wheel-leg v3: reference LQR in the RL environment

## Nominal robot

| Scenario | Ctrl | Stays up | Speed RMS err (m/s) | Turn RMS err (rad/s) | Last 1 s speed / set | Last 1 s turn / set | Max tilt (deg) | Max hip torque (N·m) | Max duty | Mean (I/I_stall)² | Duty change / step | Foot on floor (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand | LQR | yes | 0.008 | 0.00 | -0.00 / +0.00 | -0.00 / +0.0 | 3.3 | 0.080 | 0.28 | 0.000 | 0.001 | 0.00 |
| push 1.5 N | LQR | yes | 0.108 | 0.00 | -0.03 / +0.00 | +0.00 / +0.0 | 6.0 | 0.080 | 0.94 | 0.004 | 0.006 | 0.00 |
| push 2.0 N | LQR | yes | 0.146 | 0.00 | -0.03 / +0.00 | +0.00 / +0.0 | 7.6 | 0.080 | 1.00 | 0.006 | 0.006 | 0.00 |
| push 2.5 N | LQR | yes | 0.218 | 0.00 | -0.03 / +0.00 | +0.00 / +0.0 | 9.0 | 0.080 | 1.00 | 0.007 | 0.006 | 0.00 |
| push 3.0 N | LQR | no | 0.515 | 0.00 | +nan / +0.00 | +nan / +0.0 | 41.8 | 0.080 | 1.00 | 0.028 | 0.016 | 0.00 |
| drive 0.30 | LQR | yes | 0.046 | 0.00 | +0.30 / +0.30 | -0.00 / +0.0 | 3.3 | 0.080 | 0.53 | 0.002 | 0.001 | 0.00 |
| reverse 0.30 | LQR | yes | 0.042 | 0.00 | -0.30 / -0.30 | +0.00 / +0.0 | 4.5 | 0.080 | 0.53 | 0.002 | 0.001 | 0.00 |
| spin 2.0 | LQR | yes | 0.005 | 0.03 | -0.00 / +0.00 | +2.00 / +2.0 | 3.3 | 0.080 | 0.29 | 0.002 | 0.001 | 0.00 |
| drive 0.30 + turn 2.0 | LQR | yes | 0.044 | 0.04 | +0.30 / +0.30 | +2.00 / +2.0 | 3.3 | 0.084 | 0.78 | 0.003 | 0.002 | 0.00 |
| stop from 0.30 | LQR | yes | 0.069 | 0.00 | -0.03 / +0.00 | +0.00 / +0.0 | 4.6 | 0.080 | 0.53 | 0.002 | 0.002 | 0.00 |
| low -38 + drive 0.20 | LQR | yes | 0.027 | 0.00 | +0.20 / +0.20 | +0.00 / +0.0 | 7.8 | 0.069 | 0.37 | 0.001 | 0.001 | 0.00 |
| low -38 drive, then stop and rise | LQR | yes | 0.042 | 0.00 | -0.00 / +0.00 | -0.00 / +0.0 | 7.8 | 0.092 | 0.37 | 0.001 | 0.002 | 0.00 |
| high +38 + drive 0.30 | LQR | yes | 0.039 | 0.00 | +0.30 / +0.30 | +0.00 / +0.0 | 5.7 | 0.097 | 0.53 | 0.002 | 0.001 | 0.00 |
| height sweep | LQR | yes | 0.032 | 0.00 | +0.01 / +0.00 | -0.00 / +0.0 | 5.9 | 0.092 | 0.30 | 0.000 | 0.002 | 0.00 |
| push 1.5 N driving + turning | LQR | no | 0.204 | 0.72 | +nan / +0.30 | +nan / +2.0 | 40.8 | 0.088 | 1.00 | 0.009 | 0.005 | 0.00 |

## 5 randomised robots (masses, centre of mass, motors, servos, friction, delays, sensor bias)

| Scenario | Ctrl | Survival | Speed RMS err (m/s) | Turn RMS err (rad/s) | Max hip torque (N·m) | Max duty | Mean (I/I_stall)² | Duty change / step | Foot on floor (s) |
|---|---|---|---|---|---|---|---|---|---|
| stand | LQR | 100 % | 0.008 | 0.01 | 0.081 | 0.14 | 0.000 | 0.001 | 0.00 |
| push 1.5 N | LQR | 100 % | 0.115 | 0.04 | 0.081 | 0.96 | 0.004 | 0.005 | 0.00 |
| push 2.0 N | LQR | 100 % | 0.160 | 0.05 | 0.081 | 1.00 | 0.005 | 0.006 | 0.00 |
| push 2.5 N | LQR | 60 % | 0.233 | 0.07 | 0.085 | 1.00 | 0.006 | 0.006 | 0.00 |
| push 3.0 N | LQR | 0 % | nan | nan | nan | nan | nan | nan | nan |
| drive 0.30 | LQR | 100 % | 0.044 | 0.01 | 0.081 | 0.56 | 0.002 | 0.001 | 0.00 |
| reverse 0.30 | LQR | 100 % | 0.046 | 0.02 | 0.081 | 0.56 | 0.002 | 0.001 | 0.00 |
| spin 2.0 | LQR | 100 % | 0.004 | 0.03 | 0.081 | 0.31 | 0.002 | 0.001 | 0.00 |
| drive 0.30 + turn 2.0 | LQR | 100 % | 0.043 | 0.06 | 0.082 | 0.78 | 0.003 | 0.001 | 0.00 |
| stop from 0.30 | LQR | 100 % | 0.068 | 0.03 | 0.081 | 0.56 | 0.002 | 0.002 | 0.00 |
| low -38 + drive 0.20 | LQR | 100 % | 0.031 | 0.02 | 0.069 | 0.39 | 0.001 | 0.001 | 0.00 |
| low -38 drive, then stop and rise | LQR | 100 % | 0.044 | 0.02 | 0.089 | 0.39 | 0.001 | 0.002 | 0.00 |
| high +38 + drive 0.30 | LQR | 100 % | 0.040 | 0.02 | 0.098 | 0.56 | 0.002 | 0.002 | 0.00 |
| height sweep | LQR | 100 % | 0.034 | 0.02 | 0.089 | 0.19 | 0.000 | 0.002 | 0.00 |
| push 1.5 N driving + turning | LQR | 20 % | 0.145 | 0.65 | 0.087 | 1.00 | 0.006 | 0.003 | 0.00 |

LQR: 1 kHz, true state (privileged). PPO: 100 Hz, noisy, quantised and delayed measurements. Errors leave out the first 0.5 s after each command change.
