"""Real-drone test of the Mellinger rate mode from crazyflie-firmware PR #1758.

The script flies one experiment per firmware build and compares the logs afterwards:

* ``before`` firmware (master 65483228): roll/pitch/yaw rate setpoints with z disabled fall into the
  Mellinger fallback branch, whose attitude term pulls the drone back to upright.
* ``after`` firmware (PR head 015ae8a4): the new rate branch sets the desired attitude to the
  current attitude, so only the commanded body rates are tracked.

Master since d794c5ca reports CRTP protocol 13, which the pinned cflib2 (11-12) rejects. The flown
builds therefore cherry-pick #1753 (cc7331bf) and then PR #1758 (4d968e1a) onto d794c5ca^ (protocol
12). Their controller sources are identical to 65483228 and 015ae8a4 respectively.

Flight sequence (all off-board control runs at ``freq`` Hz on this machine):

1. High-level take-off and go-to the hover point.
2. Switch the RPYT commander to rate mode (``flightmode.stabMode* = 0``) and hover with an
   off-board cascade: crazyflow Mellinger position loop -> desired attitude -> P attitude loop ->
   body rates (same structure as crazyflow ``examples/control/body_rate.py``).
3. Pulse trials: after a closed-loop settle, command an open-loop body-rate pulse about roll or
   pitch, then zero body rates with constant hover thrust for ``hold_time``. Before the change, the
   tilt decays back to zero during the hold; after the change, the tilt is held.
4. Resume closed-loop hover, switch back to angle mode, and land with the high-level commander.

Body rates are sent through ``send_setpoint_rpyt`` in rate mode. With FLU body rates in rad/s, the
cflib2 arguments are ``roll = deg(wx)``, ``pitch = -deg(wy)``, ``yaw = -deg(wz)``: the Mellinger
rate path expects packet pitch ``deg(wy)`` and packet yaw ``-deg(wz)``, and cflib2 negates pitch
when it packs the RPYT packet (verified in flight: +wy commands produced -wy before this fix).

Prerequisites: motion capture running and ``pixi run estimator --drone_name cf<id>
--estimator_type diff`` (model-free, because rate commands are not attitude commands).

Usage:

    python scripts/rate_mode_test.py fly --label before
    python scripts/rate_mode_test.py fly --label after
    python scripts/rate_mode_test.py plot \
        results/rate_mode/before_*.npz results/rate_mode/after_*.npz
"""

from __future__ import annotations

import os

os.environ["SCIPY_ARRAY_API"] = "1"  # crazyflow requires this before scipy is imported

import logging
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import fire
import numpy as np
from scipy.spatial.transform import Rotation as R

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator, Mapping

logger = logging.getLogger(__name__)

ROOT = Path(__file__).parents[1]
PHASES = ("ground", "takeoff", "hover", "settle", "pulse", "hold", "land")
FIRMWARE = {"before": "cc7331bf", "after": "4d968e1a"}  # protocol-12 builds, see module docstring


class SafetyAbort(RuntimeError):
    """Raised when the drone leaves the safe flight envelope."""


def body_rates_to_rpyt(w: np.ndarray) -> tuple[float, float, float]:
    """Convert FLU body rates in rad/s to cflib2 ``send_setpoint_rpyt`` arguments in deg/s.

    cflib2 negates pitch when packing, so the packet carries ``deg(wy)`` as Mellinger expects.
    """
    wx, wy, wz = np.degrees(w)
    return float(wx), float(-wy), float(-wz)


def tilt_components(quat: np.ndarray) -> np.ndarray:
    """Return the roll/pitch tilt in deg as the rotation vector of the yaw-free attitude."""
    rot = R.from_quat(quat)
    yaw = rot.as_euler("xyz")[2]
    return np.degrees((R.from_euler("z", yaw).inv() * rot).as_rotvec()[:2])


class RateModeExperiment:
    """Owns the radio link, the off-board rate controller, safety checks, and the flight log."""

    def __init__(
        self,
        config: str,
        freq: float,
        kp_att: float,
        max_rate: float,
        hover_pos: np.ndarray,
        max_pos_err: float,
        max_tilt: float,
        max_speed: float,
    ):
        """Connect to the drone and to the state estimator."""
        from crazyflow.control import load_params, parametrize
        from crazyflow.control.mellinger import state2attitude
        from drone_estimators.ros import ROSConnector

        from lsy_drone_racing.utils import load_config
        from lsy_drone_racing.utils.crazyflie import Crazyflie

        cfg = load_config(ROOT / "config" / config)
        drone_cfg = cfg.deploy.drones[0]
        limits = cfg.env.track.safety_limits
        # Braking targets stay 0.3 m inside the configured flight-volume limits.
        self.pos_low = np.array(limits["pos_limit_low"], dtype=float) + 0.3
        self.pos_high = np.array(limits["pos_limit_high"], dtype=float) - 0.3
        self.name = f"cf{drone_cfg['id']}"
        self.model = drone_cfg["drone"]
        self.freq, self.kp_att, self.max_rate = freq, kp_att, max_rate
        self.hover_pos = np.asarray(hover_pos, dtype=float)
        self.max_pos_err, self.max_tilt, self.max_speed = max_pos_err, max_tilt, max_speed

        core = load_params("mellinger", self.model)["core"]
        self.thrust_max_total = float(core["thrust_max"]) * 4
        self.pwm_min, self.pwm_max = float(core["pwm_min"]), float(core["pwm_max"])
        self.position_ctrl = parametrize(state2attitude, self.model)
        self.pos_err_i = np.zeros(3)
        self.yaw_ref = 0.0

        self.conn = ROSConnector(estimator_names=[self.name], tf_names=[self.name], timeout=10.0)
        self.cf = Crazyflie.from_radio(
            radio_id=0, radio_channel=drone_cfg["channel"], drone_id=drone_cfg["id"]
        )
        self.airborne = False
        self.log: dict[str, list] = {k: [] for k in self._log_keys()}
        self.t0 = time.perf_counter()

    @staticmethod
    def _log_keys() -> tuple[str, ...]:
        return (
            "t", "phase", "trial", "pos", "quat", "vel", "ang_vel", "tf_pos", "tf_quat",
            "cmd_rates", "cmd_pwm",
        )  # fmt: skip

    # --- State, commands and logging ---------------------------------------------------------

    def state(self) -> dict[str, np.ndarray]:
        """Return the latest estimator state and raw mocap pose."""
        c, n = self.conn, self.name
        if c.is_outdated[n]:
            raise SafetyAbort("State estimate or mocap pose is outdated")
        return {
            "pos": np.array(c.est_pos[n], dtype=float),
            "quat": np.array(c.est_quat[n], dtype=float),
            "vel": np.array(c.est_vel[n], dtype=float),
            "ang_vel": np.array(c.est_ang_vel[n], dtype=float),
            "tf_pos": np.array(c.tf_pos[n], dtype=float),
            "tf_quat": np.array(c.tf_quat[n], dtype=float),
        }

    def record(
        self,
        s: dict,
        phase: str,
        trial: int,
        rates: np.ndarray | None = None,
        pwm: float | None = None,
    ) -> None:
        """Append one sample to the flight log."""
        self.log["t"].append(time.perf_counter() - self.t0)
        self.log["phase"].append(PHASES.index(phase))
        self.log["trial"].append(trial)
        for k in ("pos", "quat", "vel", "ang_vel", "tf_pos", "tf_quat"):
            self.log[k].append(s[k])
        self.log["cmd_rates"].append(np.full(3, np.nan) if rates is None else rates)
        self.log["cmd_pwm"].append(np.nan if pwm is None else pwm)

    def check_envelope(self, s: dict, target: np.ndarray, open_loop: bool = False) -> bool:
        """Return False if an open-loop window must end; raise if the flight must be aborted."""
        tilt = float(np.linalg.norm(tilt_components(s["quat"])))
        pos_err = float(np.linalg.norm(s["pos"] - target))
        speed = float(np.linalg.norm(s["vel"]))
        if tilt > 60.0 or s["pos"][2] < 0.15 or pos_err > 2 * self.max_pos_err:
            raise SafetyAbort(f"Envelope violated: tilt={tilt:.1f} deg, pos={s['pos']}")
        if speed > self.max_speed:
            raise SafetyAbort(f"Speed limit violated: {speed:.2f} m/s at pos={s['pos']}")
        if open_loop:
            return tilt < self.max_tilt and pos_err < self.max_pos_err
        return True

    def call(self, fn: Callable[..., Awaitable[Any]], *args: Any) -> Any:
        """Run a cflib2 coroutine method on the drone's event loop and return its result.

        cflib2 (pyo3) methods need a running event loop at call time, so the call itself has to
        happen inside a coroutine on the wrapper's loop rather than in this thread.
        """

        async def _op() -> Any:
            return await fn(*args)

        return self.cf._run(_op)

    def send_rates(self, rates: np.ndarray, pwm: float) -> None:
        """Send a body-rate + thrust setpoint (requires rate mode to be enabled)."""
        roll, pitch, yaw = body_rates_to_rpyt(rates)
        self.cf._run(self.cf._send_attitude_setpoint, roll, pitch, yaw, int(pwm))

    def set_rate_mode(self, enabled: bool) -> None:
        """Switch the RPYT commander between rate (0) and angle (1) interpretation."""
        param = self.cf.cf.param()
        for axis in ("Roll", "Pitch", "Yaw"):
            self.call(param.set, f"flightmode.stabMode{axis}", 0 if enabled else 1)

    def offboard_control(self, s: dict, target: np.ndarray) -> tuple[np.ndarray, float]:
        """Position loop -> desired attitude -> P attitude loop -> body rates and thrust PWM."""
        from crazyflow.control.transform import force2pwm

        cmd = np.zeros(16)
        cmd[:3] = target
        cmd[9:13] = R.from_euler("z", self.yaw_ref).as_quat()
        rpyt, self.pos_err_i = self.position_ctrl(
            s["pos"], s["quat"], s["vel"], cmd, self.pos_err_i, ctrl_freq=self.freq
        )
        rpyt = np.asarray(rpyt, dtype=float)
        rot_err = (R.from_quat(s["quat"]).inv() * R.from_euler("xyz", rpyt[:3])).as_rotvec()
        rates = np.clip(self.kp_att * rot_err, -self.max_rate, self.max_rate)
        pwm = float(force2pwm(rpyt[3], self.thrust_max_total, self.pwm_max))
        return rates, float(np.clip(pwm, self.pwm_min, self.pwm_max))

    # --- Flight phases -----------------------------------------------------------------------

    def _loop(self, duration: float, step: Callable[[dict], bool | None]) -> None:
        """Run ``step(s)`` at ``freq`` for ``duration`` s; ``step`` returning False ends early."""
        period = 1.0 / self.freq
        t_next = time.perf_counter()
        t_end = t_next + duration
        while time.perf_counter() < t_end:
            if step(self.state()) is False:
                return
            t_next += period
            time.sleep(max(0.0, t_next - time.perf_counter()))

    def high_level(
        self, phase: str, duration: float, action: Callable[[], Awaitable[None]]
    ) -> None:
        """Execute a high-level commander action and log while it runs."""
        self.cf._run(self.cf._change_commander_level, "high")
        self.call(action)
        self._loop(duration, lambda s: self.record(s, phase, -1))

    def closed_loop(self, phase: str, duration: float, trial: int = -1) -> list[float]:
        """Hover at the hover point with the off-board rate controller; return the sent PWMs."""
        pwms: list[float] = []
        saturated = np.zeros(3, dtype=int)
        max_saturated = int(0.3 * self.freq)

        def step(s: dict) -> None:
            self.check_envelope(s, self.hover_pos)
            rates, pwm = self.offboard_control(s, self.hover_pos)
            # A rate command pinned at the clip means the loop is diverging (e.g. a sign error).
            saturated[:] = np.where(np.abs(rates) >= self.max_rate - 1e-6, saturated + 1, 0)
            if np.any(saturated >= max_saturated):
                raise SafetyAbort(f"Body-rate command saturated for 0.3 s: {rates}")
            self.send_rates(rates, pwm)
            self.record(s, phase, trial, rates, pwm)
            pwms.append(pwm)

        self._loop(duration, step)
        return pwms

    def open_loop(
        self, phase: str, duration: float, rates: np.ndarray, pwm: float, trial: int
    ) -> bool:
        """Send constant rates and thrust; returns False if the safety window ended it early."""
        ok = True

        def step(s: dict) -> bool | None:
            nonlocal ok
            ok = self.check_envelope(s, self.hover_pos, open_loop=True)
            if not ok:
                logger.warning(f"Trial {trial}: open-loop window ended early ({phase})")
                return False
            self.send_rates(rates, pwm)
            self.record(s, phase, trial, rates, pwm)

        self._loop(duration, step)
        return ok

    def land(self) -> None:
        """Hand over to the high-level commander, brake along the velocity, and land."""
        if not self.airborne:
            return
        self.call(self.cf.cf.commander().send_notify_setpoint_stop, 0)
        s = self.state()
        # The high-level planner starts from rest, so a go-to to the current position while moving
        # makes Mellinger brake violently. Aim at the stopping point for ~3 m/s^2 instead.
        speed = float(np.linalg.norm(s["vel"]))
        brake = s["pos"].copy()
        if speed > 1e-3:
            brake += s["vel"] / speed * min(speed**2 / (2 * 3.0), 1.0)
        brake = np.clip(brake, self.pos_low, self.pos_high)
        brake[2] = max(brake[2], 0.5)
        hlc = self.cf.cf.high_level_commander()
        self.high_level(
            "land",
            2.5,
            lambda: hlc.go_to(*map(float, brake), self.yaw_ref, 2.5, False, False, None),
        )
        self.high_level("land", 3.5, lambda: hlc.land(0.05, self.yaw_ref, 3.0, None))
        self.call(hlc.stop, None)
        self.airborne = False
        self.set_rate_mode(False)

    def run(
        self,
        takeoff_time: float,
        hover_time: float,
        n_trials: int,
        settle_time: float,
        pulse_rate: float,
        pulse_time: float,
        hold_time: float,
    ) -> None:
        """Execute the full experiment."""
        self.cf.connect()
        self.cf.reset(arm=True)  # Mellinger, Kalman with mocap, angle mode, thrust unlocked
        s = self.state()
        self.yaw_ref = float(R.from_quat(s["quat"]).as_euler("xyz")[2])
        self.record(s, "ground", -1)
        hlc = self.cf.cf.high_level_commander()

        self.airborne = True
        h = float(self.hover_pos[2])
        self.high_level("takeoff", takeoff_time, lambda: hlc.take_off(h, self.yaw_ref, 2.5, None))
        hx, hy, hz = self.hover_pos
        self.high_level(
            "takeoff", 3.0, lambda: hlc.go_to(hx, hy, hz, self.yaw_ref, 2.5, False, False, None)
        )

        logger.info("Switching to rate mode with the off-board controller")
        self.set_rate_mode(True)
        self.closed_loop("hover", hover_time)

        for k in range(n_trials):
            axis, sign = k % 2, (1.0 if (k // 2) % 2 == 0 else -1.0)
            pwms = self.closed_loop("settle", settle_time, k)
            pwm = float(np.median(pwms[-int(0.5 * self.freq) :]))
            rates = np.zeros(3)
            rates[axis] = sign * np.radians(pulse_rate)
            logger.info(f"Trial {k}: {'roll' if axis == 0 else 'pitch'} {sign:+.0f}, pwm={pwm:.0f}")
            if self.open_loop("pulse", pulse_time, rates, pwm, k):
                self.open_loop("hold", hold_time, np.zeros(3), pwm, k)
        self.closed_loop("settle", settle_time)
        self.land()

    def save(self, path: Path, meta: dict) -> None:
        """Save the flight log as a compressed npz file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {k: np.asarray(v) for k, v in self.log.items()}
        np.savez_compressed(path, **arrays, **{f"meta_{k}": np.asarray(v) for k, v in meta.items()})
        logger.info(f"Saved {len(self.log['t'])} samples to {path}")

    def close(self, emergency_stop: bool) -> None:
        """Stop the drone and release all connections."""
        try:
            self.cf.close(emergency_stop=emergency_stop)
        finally:
            self.conn.close()


def fly(
    label: str,
    config: str = "level2.toml",
    hover: tuple[float, float, float] = (0.0, 0.0, 1.0),
    freq: float = 100.0,
    kp_att: float = 8.0,
    max_rate: float = 3.0,
    takeoff_time: float = 3.0,
    hover_time: float = 5.0,
    n_trials: int = 8,
    settle_time: float = 2.0,
    pulse_rate: float = 90.0,
    pulse_time: float = 0.1,
    hold_time: float = 0.4,
    max_pos_err: float = 0.6,
    max_tilt: float = 30.0,
    max_speed: float = 1.5,
    out_dir: str = "results/rate_mode",
):
    """Fly the rate-mode experiment on the real drone and save the log.

    Args:
        label: Firmware under test, ``before`` or ``after`` (only used for the log name/metadata).
        config: Config in ``config/`` whose first ``[[deploy.drones]]`` entry selects the drone.
        hover: Hover point in the world frame [m].
        freq: Off-board control frequency [Hz].
        kp_att: Gain from attitude error (rotation vector, rad) to body rates (rad/s).
        max_rate: Body-rate clip of the closed-loop controller [rad/s].
        takeoff_time: Duration of the high-level take-off [s].
        hover_time: Initial closed-loop rate-mode hover [s].
        n_trials: Number of pulse trials, alternating roll/pitch and sign (+roll, +pitch, -roll,
            -pitch, ...).
        settle_time: Closed-loop hover before each pulse [s].
        pulse_rate: Open-loop pulse body rate [deg/s].
        pulse_time: Pulse duration [s]; the nominal tilt is ``pulse_rate * pulse_time``.
        hold_time: Open-loop zero-rate hold after the pulse, with constant hover thrust [s].
        max_pos_err: Distance from the hover point that ends an open-loop window early [m].
        max_tilt: Tilt that ends an open-loop window early [deg].
        max_speed: Speed that aborts the experiment and lands [m/s].
        out_dir: Output directory, relative to the repository root.
    """
    import rclpy

    logging.basicConfig(level=logging.INFO)
    if label not in FIRMWARE:
        logger.warning(f"Unknown label {label!r}; expected one of {list(FIRMWARE)}")
    rclpy.init()
    exp = RateModeExperiment(
        config, freq, kp_att, max_rate, np.asarray(hover), max_pos_err, max_tilt, max_speed
    )
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = ROOT / out_dir / f"{label}_{stamp}.npz"
    emergency = True
    try:
        exp.run(takeoff_time, hover_time, n_trials, settle_time, pulse_rate, pulse_time, hold_time)
        emergency = False
    except (KeyboardInterrupt, SafetyAbort) as exc:
        logger.error(f"Aborting: {exc!r}")
        tilt = np.linalg.norm(tilt_components(exp.log["quat"][-1])) if exp.log["quat"] else 0.0
        if exp.airborne and tilt < 45.0:
            try:
                exp.land()
                emergency = False
            except Exception as land_exc:
                logger.error(f"Landing failed, emergency stop: {land_exc!r}")
    finally:
        meta = dict(
            label=label, firmware=FIRMWARE.get(label, "unknown"), drone=exp.name, freq=freq,
            kp_att=kp_att, pulse_rate=pulse_rate, pulse_time=pulse_time, hold_time=hold_time,
            hover=np.asarray(hover), phases=np.array(PHASES),
        )  # fmt: skip
        exp.save(path, meta)
        exp.close(emergency_stop=emergency)
        rclpy.try_shutdown()


def _trial_windows(data: Mapping[str, np.ndarray], pre: float = 0.2) -> Iterator[tuple]:
    """Yield (trial, axis, sign, t, tilt_axis) aligned to pulse start for each completed trial."""
    phase, trial, t = data["phase"], data["trial"], data["t"]
    pulse, hold = PHASES.index("pulse"), PHASES.index("hold")
    tilt = np.array([tilt_components(q) for q in data["quat"]])
    for k in np.unique(trial[(phase == pulse) | (phase == hold)]):
        idx = np.flatnonzero((trial == k) & ((phase == pulse) | (phase == hold)))
        if not np.any(phase[idx] == hold):
            continue  # pulse was cut short by the safety window
        start = idx[0]
        rate = data["cmd_rates"][start]
        axis = int(np.argmax(np.abs(rate[:2])))
        sign = float(np.sign(rate[axis]))
        t_start = t[start]
        win = np.flatnonzero((t >= t_start - pre) & (t <= t[idx[-1]]))
        # Tilt components are rotation-vector components, so +wy pulses give +pitch tilt too.
        # Reference the last closed-loop sample before the pulse.
        ref = tilt[max(start - 1, 0), axis]
        yield int(k), axis, sign, t[win] - t_start, sign * (tilt[win, axis] - ref)


def plot(*files: str, out: str | None = None):
    """Compare logs: tilt during/after the pulse, tilt retention, and rate-mode hover error.

    Args:
        files: One or more ``.npz`` logs written by ``fly``.
        out: Output image path. Defaults to ``rate_mode_comparison.png`` next to the first log.
    """
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    colors = {"before": "tab:red", "after": "tab:blue"}
    print(f"{'log':40s} {'hover rms [cm]':>14s} {'tilt@pulse end':>15s} {'tilt@hold end':>14s}"
          f" {'retained':>9s}")  # fmt: skip
    for f in files:
        data = np.load(f)
        label = str(data["meta_label"])
        pulse_time = float(data["meta_pulse_time"])
        hover_mask = data["phase"] == PHASES.index("hover")
        hover_rms = np.sqrt(np.mean(np.sum((data["pos"][hover_mask] - data["meta_hover"]) ** 2, 1)))
        ends, holds = [], []
        for _, axis, _, t, tilt in _trial_windows(data):
            axes[axis].plot(t, tilt, color=colors.get(label, "tab:gray"), alpha=0.7,
                            label=label)  # fmt: skip
            ends.append(np.interp(pulse_time, t, tilt))
            holds.append(tilt[-1])
        ends, holds = np.array(ends), np.array(holds)
        retained = np.mean(holds / ends) if len(ends) else np.nan
        print(f"{Path(f).name:40s} {100 * hover_rms:14.1f} {np.mean(ends):15.1f}"
              f" {np.mean(holds):14.1f} {retained:9.2f}")  # fmt: skip
    for ax, name in zip(axes, ("roll", "pitch")):
        ax.axvline(0.0, color="k", lw=0.5)
        ax.axvline(float(np.load(files[0])["meta_pulse_time"]), color="k", lw=0.5, ls="--")
        ax.set_title(f"{name} pulse (sign-normalised)")
        ax.set_xlabel("time since pulse start [s]")
        handles, labels = ax.get_legend_handles_labels()
        uniq = dict(zip(labels, handles))
        ax.legend(uniq.values(), uniq.keys())
    axes[0].set_ylabel("tilt about pulse axis [deg]")
    fig.tight_layout()
    out_path = Path(out) if out else Path(files[0]).with_name("rate_mode_comparison.png")
    fig.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    fire.Fire({"fly": fly, "plot": plot})
