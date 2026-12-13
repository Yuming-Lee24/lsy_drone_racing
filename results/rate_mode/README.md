# Mellinger rate mode: real-drone tests of crazyflie-firmware PR #1758

Real-drone tests of [bitcraze/crazyflie-firmware#1758](https://github.com/bitcraze/crazyflie-firmware/pull/1758)
("Add mellinger rate mode") with Crazyflie 2.1 Brushless drones (`cf21B_500`) under Vicon motion
capture, using an off-board controller that sends body rates.

- **Part 1 (2026-11-30):** does the PR remove the pull back to level? Before vs. after, `cf1`.
- **Part 2 (2026-12-13):** how well does the new rate mode track body rates, and what is the effect
  of the missing integral term and of the setpoint rate on the derivative term? PR head, `cf2`.
  This addresses points 2 and 3 of the review on 2026-12-04 (point 3 only partially, see below).

## Common method

`scripts/rate_mode_test.py fly` takes off with the high-level commander, switches the RPYT commander
to rate mode (`flightmode.stabMode{Roll,Pitch,Yaw} = 0`), and flies with an off-board cascade:
crazyflow Mellinger position loop -> desired attitude -> P attitude loop (`kp = 8`, clip 3 rad/s)
-> body rates + thrust, sent with `send_setpoint_rpyt`. After the scenario it hands back to the
high-level commander and lands.

With cflib2, FLU body rates (rad/s) map to `send_setpoint_rpyt(deg(wx), -deg(wy), -deg(wz), pwm)`:
cflib2 negates pitch when packing the RPYT packet, and the PR's Mellinger rate branch expects packet
pitch `deg(wy)`. This is the inversion relative to the PID controller raised in review point 1; it
is a real-world inversion, not only an internal one (with the PID convention, the first flight
diverged in pitch).

The state comes from `drone_estimators` with `--estimator_type diff`. A model-based estimator
(`ukf`) receives no attitude commands in rate mode; its velocity lagged mocap by ~80 ms and the
off-board position loop oscillated (bang-bang thrust) in a first attempt on 2026-12-13. The script
now refuses to fly without a `diff` estimator.

## Part 1: pull back to level, before vs. after (2026-11-30)

### Firmware

| Label | Commit flown | Mellinger code identical to |
| --- | --- | --- |
| before | `cc7331bf` | master `65483228` (includes #1753) |
| after | `4d968e1a` | PR head `015ae8a4` |

At the time, the cflib2 pinned in this repository only accepted CRTP protocol 11-12, while master
since `d794c5ca` (#1689) reports protocol 13. These builds therefore cherry-pick #1753 and then
#1758 onto `d794c5ca^` (protocol 12). The `src/modules/src/controller/` directory is identical to
the reference commits; only the sourced-console service of #1689 is missing.

### Method

Scenario `pulse` (defaults): 5 s rate-mode hover, then eight trials (+roll, +pitch, -roll, -pitch,
twice): 2 s closed-loop settle, then open loop with constant hover thrust: a 90 deg/s pulse for
0.1 s (nominal 9 deg tilt) followed by a 0.4 s zero-rate hold.

### Results

![before vs after](final_before_vs_after.png)

Tilt about the pulse axis, mean ± std over 8 trials per firmware:

| | before | after |
| --- | --- | --- |
| Completed trials | 8/8 | 8/8 |
| Peak tilt after the pulse | 7.45 ± 0.20 deg | 9.63 ± 0.20 deg |
| Tilt at the end of the 0.4 s zero-rate hold | 0.08 ± 0.38 deg | 7.77 ± 0.66 deg |
| Hold-end / peak tilt | 0.01 ± 0.05 | 0.81 ± 0.06 |
| Rate-mode hover, horizontal RMS error | 1.2 cm | 1.4 cm |

- **Before:** the drone returns to level within about 0.3 s although zero body rate is commanded.
  The attitude term already resists during the pulse (peak 7.5 deg instead of 9 deg).
- **After:** the tilt is held. A slow drift of about 3 deg/s remains during the hold (after a
  ~0.9 deg rate-loop rebound). Part 2 shows a steady-state rate error of a few deg/s caused by the
  missing integral term, which is consistent with this drift (Part 1 had no onboard gyro log, so
  this was not verified on `cf1`).
- Both firmwares fly stably in rate mode with the off-board controller, so closed-loop flight alone
  does not distinguish them; the open-loop zero-rate hold does.

## Part 2: body-rate tracking of the PR rate mode (2026-12-13)

### Setup

- Drone `cf2`, firmware PR head `015ae8a4` (protocol 13; cflib2 is now `6a1f0e7`, which supports
  it). Boot console: `Build 107:015ae8a49229 (2026.08 +107) CLEAN`. Mellinger gains at firmware
  defaults (`kR_xy 70000, kw_xy 20000, ki_m_xy 0, kd_omega_rp 200, kR_z 60000, kw_z 12000,
  ki_m_z 500`).
- Onboard logs at 10 ms (the firmware minimum): `gyro.x/y/z`, `ctrlMel.cmd_roll/pitch/yaw`,
  `ctrltarget.thrust/yaw`, `ctrlMel.cmd_thrust`. The received setpoint thrust `ctrltarget.thrust`
  is matched against the host commands to align the clocks; the onboard yaw-rate setpoint then
  agrees with the host command (median 0.0-0.2 deg/s, p95 0.7-1.3 deg/s over the four flights; the
  rest is timing jitter at command changes).
- Rate errors are `gyro - commanded rate` in the FLU body frame. `scripts/rate_mode_test.py analyze`
  computes all numbers below.

| Scenario | Command | Log |
| --- | --- | --- |
| Rate steps | `--scenario doublet`: open-loop 0 -> +90 -> -90 -> 0 deg/s, 0.15 s each, two per axis | `after_doublet_100hz_20261213_123044.npz` |
| Circle, 100 Hz | `--scenario circle --freq 100`: r = 0.5 m, 4 s period, 3 laps | `after_circle_100hz_20261213_123207.npz` |
| Circle, 250 Hz | `--scenario circle --freq 250` | `after_circle_250hz_20261213_123301.npz` |
| Lissajous | `--scenario lissajous`: 1:2, 0.6 x 0.4 m, 6 s period, 2 cycles, up to 1.08 m/s | `after_lissajous_100hz_20261213_123351.npz` |

### Rate step response

![doublet](after_doublet_100hz_20261213_123044_tracking.png)

Mean over the two doublets per axis (90 deg/s steps; 100 Hz logs, so times have ~10 ms resolution):

| Axis | Rise time 10-90 % | Delay to 50 % | Overshoot | Error at the end of each 0.15 s step |
| --- | --- | --- | --- | --- |
| roll | 20-30 ms | 21-29 ms | 25-26 % | -0.3 to 0.2 deg/s |
| pitch | 24-31 ms | 23-29 ms | 21-27 % | -2.5 to -4.6 deg/s |
| yaw | not reached | 22-30 ms | peak at ~75 % of the step | -6.7 to -7.8 deg/s |

Roll and pitch rates follow steps within ~30 ms with ~25 % overshoot. Yaw (P only, `kw_z = 12000`,
no derivative term) does not reach a 90 deg/s step within 0.15 s.

### Steady-state error from the missing integral term (review point 2)

During rate-mode hover the drone does not rotate on average, yet the off-board attitude loop keeps
commanding a constant body rate on pitch and yaw. Mean over the hover and settle phases:

| Flight | Mean rate error roll / pitch / yaw [deg/s] |
| --- | --- |
| doublet | -0.1 / -4.8 / -7.2 |
| circle 100 Hz | 0.6 / -3.9 / -7.4 |
| circle 250 Hz | 0.6 / -4.3 / -8.6 |
| lissajous | 1.4 / -4.9 / -5.6 |

In the rate branch the attitude error is zero, so the attitude integrals (`ki_m_xy`, `ki_m_z`) stay
at zero, and there is no integrator on the rate error. The rate loop is therefore proportional
(plus the derivative term), and a constant disturbance torque (centre-of-mass offset, motor or
propeller mismatch) needs a constant rate error. The numbers match the logged onboard torque
command. In the doublet flight's hover and settle phases, the mean torque command was -89 / -1463 /
-1471 (roll / pitch / yaw), and `torque / kw` gives 0.3 / 4.2 / 7.0 deg/s, against measured mean
rate errors of 0.1 / 4.9 / 7.2 deg/s. In the open-loop segments of the doublets where an axis is
commanded zero rate, the drone indeed rotates on average at -0.9 / -4.4 / -5.0 deg/s (see the
figure above).

With an outer attitude loop the bias is compensated and trajectories are tracked well (below). A
policy or pilot that commands body rates directly sees the full error, so a rate integrator (with
anti-windup and a reset on mode switch) would be worth considering for the rate branch.

### Trajectory tracking

Circle, 100 Hz setpoints:

![circle 100 Hz](after_circle_100hz_20261213_123207_tracking.png)

Circle, 250 Hz setpoints:

![circle 250 Hz](after_circle_250hz_20261213_123301_tracking.png)

Lissajous, 100 Hz setpoints:

![lissajous](after_lissajous_100hz_20261213_123351_tracking.png)

| Flight | Position error xy RMS / max | Rate error RMS roll / pitch / yaw [deg/s] |
| --- | --- | --- |
| circle 100 Hz | 3.0 / 4.0 cm | 8.6 / 9.6 / 9.5 |
| circle 250 Hz | 3.1 / 4.3 cm | 8.2 / 9.9 / 8.6 |
| lissajous 100 Hz | 2.8 / 4.5 cm | 9.4 / 9.1 / 8.1 |

The z error is ~5 cm RMS in all flights, a steady offset of the off-board position loop (also seen
in Part 1). In all three figures the commanded yaw rate stays 5-12 deg/s above the measured one,
the steady-state error discussed above.

### Setpoint rate and the derivative kick (review point 3)

The rate branch differentiates the setpoint error at 500 Hz (`kd_omega_rp * d(setpoint - gyro)/dt`,
roll and pitch only), so on the controller tick where a new setpoint arrives the derivative term
jumps by `kd_omega_rp * delta_setpoint / 2 ms`. With setpoints held between packets, this kick
recurs once per packet.

What the flights show:

- **250 Hz setpoints are feasible** over the Crazyradio: host loop median 4.0 ms, p99 4.5 ms.
- **The per-packet change of a realistic off-board command is dominated by noise**, not by the
  trajectory (circle flights): RMS 6.9 / 6.3 deg/s (roll / pitch) at 100 Hz and 6.4 / 5.8 deg/s at
  250 Hz, of which the smooth part (50 ms moving average) is only 1.4 / 1.2 and 0.57 / 0.52 deg/s.
  The noise comes mainly from the velocity estimate: the `diff` estimator differentiates the mocap
  position (0.6 mm noise), leaving ~1.3 cm/s of velocity noise, which the position loop
  (`kd / (m g)` = 0.52 rad per m/s) and the attitude gain (`kp = 8`) turn into ~3 deg/s of rate
  command (50 ms high-pass RMS; the measured command noise is ~4 deg/s). The mocap attitude itself
  is much cleaner (0.05 deg, ~0.4 deg/s of command).

What follows from the firmware formula (computed from the measured commands, not measured
directly): with these per-packet changes, each kick is about `200 * 0.11 rad/s / 0.002 s` ~ 1.1e4
torque units RMS at both 100 Hz and 250 Hz (out of a ±32000 clamp), and at 250 Hz there are 2.5
times as many. Sending faster therefore does not shrink the kick for a noisy command; it only
shrinks the part caused by the smooth trajectory.

What the flights cannot show:

- The kick itself and its effect on motors and rate tracking. It lasts one 2 ms controller tick,
  while the onboard logs sample every 10 ms, so it is caught only occasionally, and at a sampling
  phase relative to packet arrival that differs between 100 Hz and 250 Hz setpoints.
- The logged torque command mixes the kick with the proportional term, which passes command and
  gyro noise straight through (`kw * 6.5 deg/s` ~ 2300 alone), and with the gyro part of the
  derivative term. Its high-frequency content (roll / pitch, circle: 7145 / 6902 at 100 Hz,
  8851 / 8248 at 250 Hz) therefore cannot be attributed to the kick, and the much lower value on
  yaw (~350, no derivative term) is not a clean comparison either, because yaw also has a lower
  `kw` and a ~7 times less noisy command.

An offline closed-loop simulation with the PR's controller code (cffirmware bindings, simplified
rigid-body model with motor lag and gyro filter, smooth sinusoidal setpoints) gives the expected
picture for a noise-free command: at 100 Hz the kick makes the peak torque ~5 times larger than
with `kd_omega_rp = 0` and can saturate the clamp for aggressive commands (3 rad/s at 2 Hz: 7.9 %
of the time), 250 Hz reduces it by ~2.5 times, while the rate-tracking error is dominated by the
zero-order-hold delay rather than by the kick. These are simulation results only.

Summary for point 3: the kick exists by construction and, with a realistic noisy off-board command,
does not get smaller with a higher setpoint rate. Whether it matters in practice is not resolved by
these flights. Two experiments would address it: (1) the same circle at 100 Hz with
`kd_omega_rp = 200` and `0` (rate-tracking error and torque noise with and without the derivative
term), and (2) an open-loop smooth sinusoidal rate command at 100 Hz and 250 Hz with
`kd_omega_rp = 200` (only the per-packet step changes). Computing the derivative on the gyro only,
or low-pass filtering the setpoint before differentiating, would remove the kick regardless of the
setpoint rate.

## Files

| File | Content |
| --- | --- |
| `before_20261130_214510.npz` | Part 1, before firmware, 8 pulse trials |
| `after_20261130_215102.npz` | Part 1, after firmware, 8 pulse trials |
| `final_before_vs_after.png` | Part 1 comparison plot |
| `after_doublet_100hz_20261213_123044.npz` (+ `_tracking.png`) | Part 2, rate steps |
| `after_circle_100hz_20261213_123207.npz` (+ `_tracking.png`) | Part 2, circle, 100 Hz setpoints |
| `after_circle_250hz_20261213_123301.npz` (+ `_tracking.png`) | Part 2, circle, 250 Hz setpoints |
| `after_lissajous_100hz_20261213_123351.npz` (+ `_tracking.png`) | Part 2, Lissajous, 100 Hz |

Each log stores the host samples (time, phase, trial, estimator state `pos/quat/vel/ang_vel`, raw
mocap pose `tf_pos/tf_quat`, commanded body rates and thrust PWM, reference position) and `meta_*`
parameters; Part 2 logs also contain the onboard blocks `ob_rates_*` and `ob_target_*`. Reproduce:

```bash
pixi run -e deploy python scripts/rate_mode_test.py plot \
    results/rate_mode/before_20261130_214510.npz results/rate_mode/after_20261130_215102.npz \
    --out results/rate_mode/final_before_vs_after.png
pixi run -e deploy python scripts/rate_mode_test.py analyze results/rate_mode/after_*_20261213_*.npz
```
