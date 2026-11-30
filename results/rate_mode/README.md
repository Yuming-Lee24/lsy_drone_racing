# Mellinger rate mode: before vs. after crazyflie-firmware PR #1758

Real-drone test of [bitcraze/crazyflie-firmware#1758](https://github.com/bitcraze/crazyflie-firmware/pull/1758)
("Add mellinger rate mode"), flown on 2026-11-30 with a Crazyflie 2.1 Brushless (`cf1`, `cf21B_500`)
under Vicon motion capture.

## Question

Before the PR, Mellinger roll/pitch/yaw rate setpoints with `z` disabled fall into a fallback branch
that keeps an attitude term pulling the drone back to level. After the PR, a dedicated rate branch
sets the desired attitude to the current attitude, so only the commanded body rates are tracked.

1. Can the drone fly in rate mode with an off-board controller?
2. Does a zero-rate command hold the current tilt (after) instead of returning to level (before)?

## Firmware

| Label | Commit flown | Mellinger code identical to |
| --- | --- | --- |
| before | `cc7331bf` | master `65483228` (includes #1753) |
| after | `4d968e1a` | PR head `015ae8a4` |

Master since `d794c5ca` (#1689) reports CRTP protocol 13, which the cflib2 pinned in this repository
(protocol 11-12) rejects. The flown builds therefore cherry-pick #1753 and then #1758 onto
`d794c5ca^` (protocol 12). The `src/modules/src/controller/` directory is identical to the
reference commits; only the sourced-console service of #1689 is missing.

## Method

`scripts/rate_mode_test.py fly --label {before,after}` with default parameters:

1. High-level take-off to the hover point (0, 0, 1) m.
2. Switch the RPYT commander to rate mode (`flightmode.stabMode{Roll,Pitch,Yaw} = 0`) and hover for
   5 s with an off-board cascade at 100 Hz: crazyflow Mellinger position loop -> desired attitude ->
   P attitude loop (`kp = 8`, clip 3 rad/s) -> body rates + thrust.
3. Eight trials (+roll, +pitch, -roll, -pitch, twice): 2 s closed-loop settle, then open loop with
   constant hover thrust: a 90 deg/s pulse for 0.1 s (nominal 9 deg tilt) followed by a 0.4 s
   zero-rate hold.
4. Final 2 s settle, hand back to the high-level commander, brake, and land.

With cflib2, FLU body rates (rad/s) map to `send_setpoint_rpyt(deg(wx), -deg(wy), -deg(wz), pwm)`;
cflib2 negates pitch when packing the RPYT packet.

## Results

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
  ~0.9 deg rate-loop rebound); its cause (rotor drag at ~0.55 m/s lateral speed, gyro bias, or
  estimation delay) was not isolated, but it is an order of magnitude slower than the before case.
- Both firmwares fly stably in rate mode with the off-board controller, so closed-loop flight alone
  does not distinguish them; the open-loop zero-rate hold does.

## Files

| File | Content |
| --- | --- |
| `before_20261130_214510.npz` | Flight log, before firmware |
| `after_20261130_215102.npz` | Flight log, after firmware |
| `final_before_vs_after.png` | Comparison plot of both logs |

Each log stores per-sample time, phase, trial index, estimator state (`pos`, `quat`, `vel`,
`ang_vel`), raw mocap pose (`tf_pos`, `tf_quat`), commanded body rates and thrust PWM, and `meta_*`
experiment parameters. Regenerate the plot and summary with:

```bash
pixi run -e deploy python scripts/rate_mode_test.py plot \
    results/rate_mode/before_20261130_214510.npz results/rate_mode/after_20261130_215102.npz \
    --out results/rate_mode/final_before_vs_after.png
```
