# Wheel-leg v2: PPO policy vs reference LQR

## Nominal robot

| Scenario | Ctrl | Stays up | Speed RMS err (m/s) | Turn RMS err (rad/s) | Last 1 s speed / set | Last 1 s turn / set | Max tilt (deg) | Max hip torque (N·m) | Max duty | Mean (I/I_stall)² | Duty change / step | Foot on floor (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stand | PPO | yes | 0.011 | 0.03 | -0.00 / +0.00 | -0.00 / +0.0 | 4.9 | 0.065 | 0.91 | 0.005 | 0.028 | 0.00 |
| push 1.5 N | PPO | yes | 0.072 | 0.03 | +0.00 / +0.00 | +0.00 / +0.0 | 20.3 | 0.065 | 1.00 | 0.017 | 0.035 | 0.00 |
| push 2.0 N | PPO | yes | 0.105 | 0.03 | +0.00 / +0.00 | +0.00 / +0.0 | 24.2 | 0.065 | 1.00 | 0.020 | 0.036 | 0.00 |
| push 2.5 N | PPO | yes | 0.159 | 0.04 | +0.00 / +0.00 | +0.00 / +0.0 | 27.1 | 0.065 | 1.00 | 0.022 | 0.035 | 0.00 |
| push 3.0 N | PPO | no | 0.494 | 0.06 | +nan / +0.00 | +nan / +0.0 | 41.6 | 0.065 | 1.00 | 0.032 | 0.036 | 0.00 |
| drive 0.30 | PPO | yes | 0.011 | 0.03 | +0.30 / +0.30 | +0.00 / +0.0 | 6.6 | 0.065 | 0.91 | 0.006 | 0.024 | 0.00 |
| reverse 0.30 | PPO | yes | 0.036 | 0.02 | -0.27 / -0.30 | +0.00 / +0.0 | 10.4 | 0.065 | 0.91 | 0.007 | 0.029 | 0.00 |
| spin 2.0 | PPO | yes | 0.008 | 0.03 | -0.00 / +0.00 | +2.00 / +2.0 | 4.9 | 0.065 | 0.91 | 0.007 | 0.028 | 0.00 |
| drive 0.30 + turn 2.0 | PPO | yes | 0.008 | 0.03 | +0.30 / +0.30 | +2.00 / +2.0 | 6.5 | 0.066 | 0.91 | 0.007 | 0.025 | 0.00 |
| stop from 0.30 | PPO | yes | 0.015 | 0.04 | -0.00 / +0.00 | +0.00 / +0.0 | 9.0 | 0.065 | 0.91 | 0.006 | 0.026 | 0.00 |
| low -30 + drive 0.20 | PPO | yes | 0.061 | 0.04 | +0.26 / +0.20 | +0.00 / +0.0 | 9.2 | 0.064 | 0.91 | 0.004 | 0.025 | 0.00 |
| low -30 drive, then stop and rise | PPO | yes | 0.049 | 0.04 | +0.00 / +0.00 | +0.00 / +0.0 | 9.2 | 0.072 | 0.91 | 0.004 | 0.026 | 0.00 |
| high +55 + drive 0.30 | PPO | yes | 0.016 | 0.03 | +0.32 / +0.30 | +0.01 / +0.0 | 8.2 | 0.068 | 0.91 | 0.006 | 0.024 | 0.00 |
| height sweep | PPO | yes | 0.039 | 0.03 | -0.00 / +0.00 | -0.00 / +0.0 | 7.9 | 0.072 | 0.91 | 0.004 | 0.028 | 0.00 |
| push 1.5 N driving + turning | PPO | no | 0.137 | 0.35 | +nan / +0.30 | +nan / +2.0 | 41.4 | 0.073 | 1.00 | 0.012 | 0.026 | 0.00 |

## 20 randomised robots (masses, centre of mass, motors, servos, friction, delays, sensor bias)

| Scenario | Ctrl | Survival | Speed RMS err (m/s) | Turn RMS err (rad/s) | Max hip torque (N·m) | Max duty | Mean (I/I_stall)² | Duty change / step | Foot on floor (s) |
|---|---|---|---|---|---|---|---|---|---|
| stand | PPO | 100 % | 0.023 | 0.03 | 0.077 | 0.69 | 0.005 | 0.029 | 0.00 |
| push 1.5 N | PPO | 100 % | 0.080 | 0.04 | 0.083 | 1.00 | 0.017 | 0.036 | 0.00 |
| push 2.0 N | PPO | 100 % | 0.115 | 0.05 | 0.083 | 1.00 | 0.020 | 0.036 | 0.00 |
| push 2.5 N | PPO | 75 % | 0.159 | 0.06 | 0.082 | 1.00 | 0.021 | 0.036 | 0.00 |
| push 3.0 N | PPO | 10 % | 0.184 | 0.07 | 0.081 | 1.00 | 0.015 | 0.038 | 0.00 |
| drive 0.30 | PPO | 100 % | 0.033 | 0.04 | 0.077 | 0.82 | 0.006 | 0.023 | 0.00 |
| reverse 0.30 | PPO | 100 % | 0.049 | 0.02 | 0.084 | 0.81 | 0.007 | 0.028 | 0.00 |
| spin 2.0 | PPO | 100 % | 0.018 | 0.03 | 0.076 | 0.72 | 0.007 | 0.028 | 0.00 |
| drive 0.30 + turn 2.0 | PPO | 90 % | 0.025 | 0.05 | 0.077 | 0.91 | 0.007 | 0.024 | 0.00 |
| stop from 0.30 | PPO | 100 % | 0.033 | 0.05 | 0.077 | 0.82 | 0.006 | 0.026 | 0.00 |
| low -30 + drive 0.20 | PPO | 100 % | 0.249 | 0.06 | 0.074 | 0.87 | 0.007 | 0.022 | 0.14 |
| low -30 drive, then stop and rise | PPO | 75 % | 0.089 | 0.04 | 0.086 | 0.83 | 0.005 | 0.026 | 0.00 |
| high +55 + drive 0.30 | PPO | 100 % | 0.046 | 0.04 | 0.088 | 0.81 | 0.006 | 0.024 | 0.00 |
| height sweep | PPO | 100 % | 0.056 | 0.03 | 0.086 | 0.70 | 0.004 | 0.029 | 0.00 |
| push 1.5 N driving + turning | PPO | 0 % | nan | nan | nan | nan | nan | nan | nan |

LQR: 1 kHz, true state (privileged). PPO: 100 Hz, noisy, quantised and delayed measurements. Errors leave out the first 0.5 s after each command change.
