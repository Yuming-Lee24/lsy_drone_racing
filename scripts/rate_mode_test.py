"""Real-drone tests of the Mellinger rate mode from crazyflie-firmware PR #1758.

The script flies rate-mode experiments with an off-board controller, logs both the host commands and
onboard gyro/controller data, and analyses the logs afterwards.

Scenarios (``fly --scenario``):

* ``pulse``: open-loop body-rate pulse followed by a zero-rate hold. Before the PR the tilt decays
  back to level during the hold; after the PR it is held. Compared with ``plot``.
* ``doublet``: open-loop body-rate steps 0 -> +R -> -R -> 0 about roll, pitch and yaw, to measure
  the rate step response (rise time, overshoot, steady-state error).
* ``circle`` / ``lissajous``: closed-loop trajectory tracking in rate mode, to measure body-rate
  tracking under continuous, realistic commands.

``fly --freq`` sets the off-board control and setpoint send rate, e.g. 100 vs 250 Hz to compare
the derivative kick of the 500 Hz onboard rate loop (``kd_omega_rp``) at each setpoint update.

Firmware: before = master 65483228 (includes #1753), after = PR head 015ae8a4. Both report CRTP
protocol 13, which cflib2 6a1f0e7 (upstream lsy_drone_racing since #170) supports. Older logs in
``results/rate_mode`` were flown with protocol-12 cherry-picks of the same controller code
(cc7331bf / 4d968e1a) and the older cflib2.

Flight sequence (all off-board control runs at ``freq`` Hz on this machine):

1. Take off and go to the hover point with the high-level commander.
2. Switch the RPYT commander to rate mode (``flightmode.stabMode* = 0``) and hover with an
   off-board cascade: crazyflow Mellinger position loop -> desired attitude -> P attitude loop ->
   body rates (same structure as crazyflow ``examples/control/body_rate.py``).
3. Run the scenario, then hover, hand back to the high-level commander, and land.

Body rates are sent through ``send_setpoint_rpyt`` in rate mode. With FLU body rates in rad/s, the
cflib2 arguments are ``roll = deg(wx)``, ``pitch = -deg(wy)``, ``yaw = -deg(wz)``: the Mellinger
rate path of PR head 015ae8a4 expects packet pitch ``deg(wy)`` and packet yaw ``-deg(wz)``, and
cflib2 negates pitch when it packs the RPYT packet. If the PR is changed to match the PID pitch
convention (bitcraze review, 2026-12-11), pass ``--pitch_sign 1``.

Onboard logs (10 ms, the firmware minimum): ``gyro.x/y/z`` and ``ctrlMel.cmd_roll/pitch/yaw``, and
``ctrltarget.thrust/yaw`` with ``ctrlMel.cmd_thrust``. ``ctrltarget.thrust`` is the setpoint thrust
the firmware received; matching it against the host commands aligns the two clocks.

Prerequisites (real drone): motion capture and ``pixi run -e deploy estimator --drone_name cf<id>
--estimator_type diff`` (model-free, because rate commands are not attitude commands). With
``deploy.connection = "udp"`` the script targets crazyflow_itl instead (no onboard logs there).

Usage:

    python scripts/rate_mode_test.py fly --label after --scenario doublet
    python scripts/rate_mode_test.py fly --label after --scenario circle --freq 250
    python scripts/rate_mode_test.py analyze results/rate_mode/after_*.npz
    python scripts/rate_mode_test.py plot \
        results/rate_mode/before_*.npz results/rate_mode/after_*.npz
"""

from __future__ import annotations

import os

os.environ["SCIPY_ARRAY_API"] = "1"  # crazyflow requires this before scipy is imported

import asyncio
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
# Append only: logs store phase indices.
PHASES = ("ground", "takeoff", "hover", "settle", "pulse", "hold", "land", "doublet", "track")
FIRMWARE = {"before": "65483228", "after": "015ae8a4"}
SCENARIOS = ("pulse", "doublet", "circle", "lissajous")
ONBOARD_BLOCKS = {
    "rates": (
        "gyro.x", "gyro.y", "gyro.z", "ctrlMel.cmd_roll", "ctrlMel.cmd_pitch", "ctrlMel.cmd_yaw",
    ),
    "target": ("ctrltarget.thrust", "ctrltarget.yaw", "ctrlMel.cmd_thrust"),
}  # fmt: skip
ONBOARD_PERIOD_MS = 10

Reference = tuple[np.ndarray, np.ndarray, np.ndarray]  # position, velocity, acceleration


class SafetyAbort(RuntimeError):
    """Raised when the drone leaves the safe flight envelope."""


def body_rates_to_rpyt(w: np.ndarray, pitch_sign: float = -1.0) -> tuple[float, float, float]:
    """Convert FLU body rates in rad/s to cflib2 ``send_setpoint_rpyt`` arguments in deg/s.

    cflib2 negates pitch when packing; with ``pitch_sign = -1`` the packet carries ``deg(wy)``, as
    the Mellinger rate branch of PR head 015ae8a4 expects.
    """
    wx, wy, wz = np.degrees(w)
    return float(wx), float(pitch_sign * wy), float(-wz)


def tilt_components(quat: np.ndarray) -> np.ndarray:
    """Return the roll/pitch tilt in deg as the rotation vector of the yaw-free attitude."""
    rot = R.from_quat(quat)
    yaw = rot.as_euler("xyz")[2]
    return np.degrees((R.from_euler("z", yaw).inv() * rot).as_rotvec()[:2])


# --- Reference trajectories --------------------------------------------------------------------


def _phase_profile(t: float, omega: float, ramp: float, total: float) -> tuple[float, float, float]:
    """Return phase, phase rate and phase acceleration with smooth speed ramps at both ends.

    The speed factor rises 0 -> 1 over ``ramp`` (smoothstep), stays at 1, and falls back to 0 over
    the last ``ramp`` of ``total`` seconds. The phase advances by ``omega * (total - ramp)``.
    """

    def ramp_up(tau: float) -> tuple[float, float, float]:  # integral, value, derivative
        u = min(max(tau / ramp, 0.0), 1.0)
        return ramp * (u**3 - u**4 / 2), 3 * u**2 - 2 * u**3, (6 * u - 6 * u**2) / ramp

    t = min(max(t, 0.0), total)
    if t <= ramp:
        integral, s, ds = ramp_up(t)
    elif t < total - ramp:
        integral, s, ds = ramp / 2 + (t - ramp), 1.0, 0.0
    else:
        rest, s, ds = ramp_up(total - t)
        integral, ds = (total - ramp) - rest, -ds
    return omega * integral, omega * s, omega * ds


def circle_reference(
    center_start: np.ndarray, radius: float, period: float, laps: float, ramp: float
) -> tuple[Callable[[float], Reference], float]:
    """Circle in the xy plane through ``center_start``; returns the reference and its duration."""
    omega = 2 * np.pi / period
    total = laps * period + ramp

    def ref(t: float) -> Reference:
        phi, dphi, ddphi = _phase_profile(t, omega, ramp, total)
        c, s = np.cos(phi), np.sin(phi)
        pos = center_start + radius * np.array([c - 1.0, s, 0.0])
        vel = radius * dphi * np.array([-s, c, 0.0])
        acc = radius * ddphi * np.array([-s, c, 0.0]) + radius * dphi**2 * np.array([-c, -s, 0.0])
        return pos, vel, acc

    return ref, total


def lissajous_reference(
    center: np.ndarray, ax: float, ay: float, period: float, cycles: float, ramp: float
) -> tuple[Callable[[float], Reference], float]:
    """1:2 Lissajous ``(ax sin phi, ay sin 2 phi)`` around ``center``; returns ref and duration."""
    omega = 2 * np.pi / period
    total = cycles * period + ramp

    def ref(t: float) -> Reference:
        phi, dphi, ddphi = _phase_profile(t, omega, ramp, total)
        pos = center + np.array([ax * np.sin(phi), ay * np.sin(2 * phi), 0.0])
        vel = np.array([ax * np.cos(phi) * dphi, 2 * ay * np.cos(2 * phi) * dphi, 0.0])
        acc = np.array(
            [
                ax * (-np.sin(phi) * dphi**2 + np.cos(phi) * ddphi),
                ay * (-4 * np.sin(2 * phi) * dphi**2 + 2 * np.cos(2 * phi) * ddphi),
                0.0,
            ]
        )
        return pos, vel, acc

    return ref, total


# --- Onboard logging ---------------------------------------------------------------------------


class OnboardLog:
    """Stream onboard log blocks on the Crazyflie wrapper's event loop into host-side lists."""

    def __init__(self, t0: float):
        """Create an empty log whose host timestamps are relative to ``t0`` (perf_counter)."""
        self.t0 = t0
        self.data: dict[str, dict[str, list]] = {}
        self._streams: dict[str, Any] = {}
        self._tasks: list[asyncio.Task] = []

    async def start(self, cf: Any) -> None:
        """Create and start every block whose variables all exist in the log TOC."""
        log = cf.log()
        names = set(log.names())
        for key, variables in ONBOARD_BLOCKS.items():
            missing = [v for v in variables if v not in names]
            if missing:
                logger.warning(f"Onboard log block {key!r} skipped, missing variables: {missing}")
                continue
            block = await log.create_block()
            for variable in variables:
                await block.add_variable(variable)
            self._streams[key] = await block.start(ONBOARD_PERIOD_MS)
            self.data[key] = {"host_t": [], "fw_ms": [], "values": []}
            self._tasks.append(asyncio.ensure_future(self._consume(key, self._streams[key])))
        logger.info(f"Onboard log blocks running: {list(self._streams)}")

    async def _consume(self, key: str, stream: Any) -> None:
        variables, buf = ONBOARD_BLOCKS[key], self.data[key]
        while True:
            sample = await stream.next()
            buf["host_t"].append(time.perf_counter() - self.t0)
            buf["fw_ms"].append(sample.timestamp)
            buf["values"].append([sample.data[v] for v in variables])

    async def stop(self) -> None:
        """Stop all streams; samples already received are kept."""
        for task in self._tasks:
            task.cancel()
        for task in self._tasks:
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: PERF203
                pass
        for key, stream in self._streams.items():
            try:
                await stream.stop()
            except Exception as exc:
                logger.warning(f"Stopping onboard log block {key!r} failed: {exc!r}")
        self._tasks.clear()
        self._streams.clear()

    def arrays(self) -> dict[str, np.ndarray]:
        """Return the samples as npz-ready arrays prefixed with ``ob_<block>_``."""
        out = {}
        for key, buf in self.data.items():
            out[f"ob_{key}_host_t"] = np.asarray(buf["host_t"], dtype=float)
            out[f"ob_{key}_fw_ms"] = np.asarray(buf["fw_ms"], dtype=np.int64)
            out[f"ob_{key}_values"] = np.asarray(buf["values"], dtype=float).reshape(
                -1, len(ONBOARD_BLOCKS[key])
            )
            out[f"ob_{key}_names"] = np.array(ONBOARD_BLOCKS[key])
        return out


# --- Experiment ----------------------------------------------------------------------------------


class RateModeExperiment:
    """Owns the radio link, the off-board rate controller, safety checks, and the flight logs."""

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
        pitch_sign: float,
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
        # Braking targets and references stay 0.3 m inside the configured flight-volume limits.
        self.pos_low = np.array(limits["pos_limit_low"], dtype=float) + 0.3
        self.pos_high = np.array(limits["pos_limit_high"], dtype=float) - 0.3
        self.name = f"cf{drone_cfg['id']}"
        self.model = drone_cfg["drone"]
        self.freq, self.kp_att, self.max_rate = freq, kp_att, max_rate
        self.pitch_sign = pitch_sign
        self.hover_pos = np.asarray(hover_pos, dtype=float)
        self.max_pos_err, self.max_tilt, self.max_speed = max_pos_err, max_tilt, max_speed

        core = load_params("mellinger", self.model)["core"]
        self.thrust_max_total = float(core["thrust_max"]) * 4
        self.pwm_min, self.pwm_max = float(core["pwm_min"]), float(core["pwm_max"])
        self.position_ctrl = parametrize(state2attitude, self.model)
        self.pos_err_i = np.zeros(3)
        self.yaw_ref = 0.0

        self.connection = cfg.deploy.get("connection", "radio")
        self.conn = ROSConnector(estimator_names=[self.name], tf_names=[self.name], timeout=10.0)
        if self.connection == "udp":  # crazyflow_itl, see scripts/crazyflow_itl_sim.py
            self.cf = Crazyflie("udp://127.0.0.1:19850", self.name)
        else:
            self.cf = Crazyflie.from_radio(
                radio_id=0, radio_channel=drone_cfg["channel"], drone_id=drone_cfg["id"]
            )
        self.airborne = False
        self.log: dict[str, list] = {k: [] for k in self._log_keys()}
        self.t0 = time.perf_counter()
        self.onboard = OnboardLog(self.t0)

    @staticmethod
    def _log_keys() -> tuple[str, ...]:
        return (
            "t", "phase", "trial", "pos", "quat", "vel", "ang_vel", "tf_pos", "tf_quat",
            "cmd_rates", "cmd_pwm", "ref_pos",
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
        ref_pos: np.ndarray | None = None,
    ) -> None:
        """Append one sample to the flight log."""
        self.log["t"].append(time.perf_counter() - self.t0)
        self.log["phase"].append(PHASES.index(phase))
        self.log["trial"].append(trial)
        for k in ("pos", "quat", "vel", "ang_vel", "tf_pos", "tf_quat"):
            self.log[k].append(s[k])
        self.log["cmd_rates"].append(np.full(3, np.nan) if rates is None else rates)
        self.log["cmd_pwm"].append(np.nan if pwm is None else pwm)
        self.log["ref_pos"].append(np.full(3, np.nan) if ref_pos is None else ref_pos)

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
        roll, pitch, yaw = body_rates_to_rpyt(rates, self.pitch_sign)
        self.cf._run(self.cf._send_attitude_setpoint, roll, pitch, yaw, int(pwm))

    def set_rate_mode(self, enabled: bool) -> None:
        """Switch the RPYT commander between rate (0) and angle (1) interpretation."""
        param = self.cf.cf.param()
        for axis in ("Roll", "Pitch", "Yaw"):
            self.call(param.set, f"flightmode.stabMode{axis}", 0 if enabled else 1)

    def offboard_control(self, s: dict, ref: Reference) -> tuple[np.ndarray, float]:
        """Position loop -> desired attitude -> P attitude loop -> body rates and thrust PWM."""
        from crazyflow.control.transform import force2pwm

        cmd = np.zeros(16)
        cmd[0:3], cmd[3:6], cmd[6:9] = ref
        cmd[9:13] = R.from_euler("z", self.yaw_ref).as_quat()
        rpyt, self.pos_err_i = self.position_ctrl(
            s["pos"], s["quat"], s["vel"], cmd, self.pos_err_i, ctrl_freq=self.freq
        )
        rpyt = np.asarray(rpyt, dtype=float)
        rot_err = (R.from_quat(s["quat"]).inv() * R.from_euler("xyz", rpyt[:3])).as_rotvec()
        rates = np.clip(self.kp_att * rot_err, -self.max_rate, self.max_rate)
        pwm = float(force2pwm(rpyt[3], self.thrust_max_total, self.pwm_max))
        return rates, float(np.clip(pwm, self.pwm_min, self.pwm_max))

    def hover_reference(self, _t: float) -> Reference:
        """Constant hover reference."""
        return self.hover_pos, np.zeros(3), np.zeros(3)

    def validate_reference(self, ref: Callable[[float], Reference], duration: float) -> None:
        """Refuse references that leave the flight volume or approach the speed limit."""
        samples = [ref(t) for t in np.linspace(0.0, duration, int(duration * 50) + 1)]
        pos = np.array([p for p, _, _ in samples])
        speed = np.array([np.linalg.norm(v) for _, v, _ in samples])
        if np.any(pos < self.pos_low) or np.any(pos > self.pos_high):
            raise ValueError(
                f"Reference leaves the flight volume (0.3 m margin): min {pos.min(0)}, "
                f"max {pos.max(0)}, limits {self.pos_low} .. {self.pos_high}"
            )
        if speed.max() > 0.8 * self.max_speed:
            raise ValueError(
                f"Reference peak speed {speed.max():.2f} m/s exceeds 80% of max_speed "
                f"({self.max_speed} m/s)"
            )
        logger.info(f"Reference: {duration:.1f} s, peak speed {speed.max():.2f} m/s")

    # --- Flight phases -----------------------------------------------------------------------

    def _loop(self, duration: float, step: Callable[[dict, float], bool | None]) -> None:
        """Run ``step(s, t)`` at ``freq`` for ``duration`` s; returning False ends early."""
        period = 1.0 / self.freq
        t_start = t_next = time.perf_counter()
        while (now := time.perf_counter()) < t_start + duration:
            if step(self.state(), now - t_start) is False:
                return
            t_next += period
            time.sleep(max(0.0, t_next - time.perf_counter()))

    def high_level(
        self, phase: str, duration: float, action: Callable[[], Awaitable[None]]
    ) -> None:
        """Execute a high-level commander action and log while it runs."""
        self.cf._run(self.cf._change_commander_level, "high")
        self.call(action)
        self._loop(duration, lambda s, _t: self.record(s, phase, -1))

    def closed_loop(
        self,
        phase: str,
        duration: float,
        trial: int = -1,
        ref: Callable[[float], Reference] | None = None,
    ) -> list[float]:
        """Track ``ref`` (default: hover point) with the off-board rate controller; return PWMs."""
        ref = ref or self.hover_reference
        pwms: list[float] = []
        saturated = np.zeros(3, dtype=int)
        max_saturated = int(0.3 * self.freq)

        def step(s: dict, t: float) -> None:
            r = ref(t)
            self.check_envelope(s, r[0])
            rates, pwm = self.offboard_control(s, r)
            # A rate command pinned at the clip means the loop is diverging (e.g. a sign error).
            saturated[:] = np.where(np.abs(rates) >= self.max_rate - 1e-6, saturated + 1, 0)
            if np.any(saturated >= max_saturated):
                raise SafetyAbort(f"Body-rate command saturated for 0.3 s: {rates}")
            self.send_rates(rates, pwm)
            self.record(s, phase, trial, rates, pwm, r[0])
            pwms.append(pwm)

        self._loop(duration, step)
        return pwms

    def open_loop(
        self, phase: str, duration: float, rates: np.ndarray, pwm: float, trial: int
    ) -> bool:
        """Send constant rates and thrust; returns False if the safety window ended it early."""
        ok = True

        def step(s: dict, _t: float) -> bool | None:
            nonlocal ok
            ok = self.check_envelope(s, self.hover_pos, open_loop=True)
            if not ok:
                logger.warning(f"Trial {trial}: open-loop window ended early ({phase})")
                return False
            self.send_rates(rates, pwm)
            self.record(s, phase, trial, rates, pwm, self.hover_pos)

        self._loop(duration, step)
        return ok

    def take_off(self, takeoff_time: float) -> None:
        """Take off and fly to the hover point with the high-level commander."""
        hlc = self.cf.cf.high_level_commander()
        hx, hy, hz = map(float, self.hover_pos)
        self.airborne = True
        if self.connection != "udp":  # crazyflow_itl only implements go_to
            self.high_level(
                "takeoff", takeoff_time, lambda: hlc.take_off(hz, self.yaw_ref, 2.5, None)
            )
        self.high_level(
            "takeoff", 3.0, lambda: hlc.go_to(hx, hy, hz, self.yaw_ref, 2.5, False, False, None)
        )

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
        if self.connection == "udp":  # crazyflow_itl only implements go_to and the stop setpoint
            bx, by = map(float, brake[:2])
            self.high_level(
                "land", 3.5, lambda: hlc.go_to(bx, by, 0.05, self.yaw_ref, 3.0, False, False, None)
            )
            self.cf._run(self.cf._stop_setpoint)
        else:
            self.high_level("land", 3.5, lambda: hlc.land(0.05, self.yaw_ref, 3.0, None))
            self.call(hlc.stop, None)
        self.airborne = False
        self.set_rate_mode(False)

    def check_estimator(self) -> None:
        """Refuse to fly unless a ``diff`` estimator for this drone runs on this machine.

        A model-based estimator (``ukf``/``ekf``) gets no attitude commands in rate mode; its
        velocity then lags mocap by ~80 ms at hover oscillation frequencies, which made the
        off-board position loop oscillate (bang-bang thrust) in flight on 2026-12-13.
        """
        if self.connection == "udp":
            return
        import subprocess

        procs = subprocess.run(
            ["pgrep", "-af", "drone_estimators.ros.node"], capture_output=True, text=True
        ).stdout.splitlines()
        mine = [
            p for p in procs if f"--drone_name {self.name}" in p or f"--drone_name={self.name}" in p
        ]
        if not mine:
            raise SafetyAbort(f"No drone_estimators node for {self.name} found on this machine")
        if not all("--estimator_type diff" in p or "--estimator_type=diff" in p for p in mine):
            raise SafetyAbort(
                f"The estimator for {self.name} is not 'diff' ({mine}); restart it with "
                f"--estimator_type diff before flying in rate mode"
            )

    def wait_for_stabilizer(self, timeout: float = 10.0) -> None:
        """Wait until the onboard gyro streams changing values, i.e. the stabilizer loop runs.

        After the power cycle on connect, the firmware calibrates the gyro bias and only starts
        the stabilizer once the drone is still; until then gyro logs stay at exactly 0 and a
        take-off command does nothing (flight on 2026-12-13).
        """
        if "rates" not in self.onboard.data:  # no onboard logs (crazyflow_itl)
            return
        t_end = time.perf_counter() + timeout
        while time.perf_counter() < t_end:
            values = self.onboard.data["rates"]["values"][-20:]
            if len(values) >= 20 and np.ptp(np.asarray(values)[:, :3], axis=0).max() > 0:
                return
            time.sleep(0.1)
        raise SafetyAbort(
            f"Onboard gyro still reads constant values after {timeout:.0f} s: the stabilizer loop "
            "has not started (gyro calibration needs the drone to rest still and level)"
        )

    def hover_pwm(self, pwms: list[float]) -> float:
        """Hover thrust estimate: median PWM of the last 0.5 s of closed-loop flight."""
        return float(np.median(pwms[-int(0.5 * self.freq) :]))

    def run_pulse(
        self, n_trials: int, settle_time: float, rate: float, pulse_time: float, hold_time: float
    ) -> None:
        """Pulse trials: +roll, +pitch, -roll, -pitch, ... each followed by a zero-rate hold."""
        for k in range(n_trials):
            axis, sign = k % 2, (1.0 if (k // 2) % 2 == 0 else -1.0)
            pwm = self.hover_pwm(self.closed_loop("settle", settle_time, k))
            rates = np.zeros(3)
            rates[axis] = sign * np.radians(rate)
            logger.info(f"Trial {k}: {'roll' if axis == 0 else 'pitch'} {sign:+.0f}, pwm={pwm:.0f}")
            if self.open_loop("pulse", pulse_time, rates, pwm, k):
                self.open_loop("hold", hold_time, np.zeros(3), pwm, k)

    def run_doublet(self, n_trials: int, settle_time: float, rate: float, step_time: float) -> None:
        """Rate doublets 0 -> +R -> -R -> 0 about roll, pitch, yaw, with alternating signs."""
        for k in range(n_trials):
            axis, sign = k % 3, (1.0 if (k // 3) % 2 == 0 else -1.0)
            pwm = self.hover_pwm(self.closed_loop("settle", settle_time, k))
            step = np.zeros(3)
            step[axis] = sign * np.radians(rate)
            logger.info(f"Doublet {k}: {'xyz'[axis]} {sign:+.0f}, pwm={pwm:.0f}")
            for rates in (step, -step, np.zeros(3)):
                if not self.open_loop("doublet", step_time, rates, pwm, k):
                    break

    def run(self, scenario: str, takeoff_time: float, hover_time: float, **kw: Any) -> None:
        """Execute the full experiment."""
        if scenario in ("circle", "lissajous"):
            ref, duration = kw["reference"]
            self.validate_reference(ref, duration)
        self.check_estimator()
        self.cf.connect()
        self.cf._run(self.onboard.start, self.cf.cf)
        self.wait_for_stabilizer()  # before arming: the firmware ignores it until calibrated
        self.cf.reset(arm=True)  # Mellinger, Kalman with mocap, angle mode, thrust unlocked
        s = self.state()
        self.yaw_ref = float(R.from_quat(s["quat"]).as_euler("xyz")[2])
        self.record(s, "ground", -1)

        self.take_off(takeoff_time)
        logger.info("Switching to rate mode with the off-board controller")
        self.set_rate_mode(True)
        self.closed_loop("hover", hover_time)

        if scenario == "pulse":
            self.run_pulse(
                kw["n_trials"], kw["settle_time"], kw["rate"], kw["pulse_time"], kw["hold_time"]
            )
        elif scenario == "doublet":
            self.run_doublet(kw["n_trials"], kw["settle_time"], kw["rate"], kw["step_time"])
        else:
            ref, duration = kw["reference"]
            logger.info(f"Tracking {scenario} for {duration:.1f} s")
            self.closed_loop("track", duration, 0, ref)
        self.closed_loop("settle", kw["settle_time"])
        self.land()

    def save(self, path: Path, meta: dict) -> None:
        """Save the host and onboard logs as a compressed npz file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {k: np.asarray(v) for k, v in self.log.items()} | self.onboard.arrays()
        np.savez_compressed(path, **arrays, **{f"meta_{k}": np.asarray(v) for k, v in meta.items()})
        n_ob = {k: len(v["fw_ms"]) for k, v in self.onboard.data.items()}
        logger.info(f"Saved {len(self.log['t'])} host samples and onboard {n_ob} to {path}")

    def close(self, emergency_stop: bool) -> None:
        """Stop logging and the drone, and release all connections."""
        try:
            if self.cf.is_connected:
                try:
                    self.cf._run(self.onboard.stop)
                except Exception as exc:
                    logger.warning(f"Stopping onboard logging failed: {exc!r}")
            self.cf.close(emergency_stop=emergency_stop)
        finally:
            self.conn.close()


def fly(
    label: str,
    scenario: str = "pulse",
    config: str = "level2.toml",
    firmware: str | None = None,
    hover: tuple[float, float, float] = (0.0, 0.0, 1.0),
    freq: float = 100.0,
    kp_att: float = 8.0,
    max_rate: float = 3.0,
    pitch_sign: float = -1.0,
    takeoff_time: float = 3.0,
    hover_time: float = 5.0,
    n_trials: int | None = None,
    settle_time: float = 2.0,
    pulse_rate: float = 90.0,
    pulse_time: float = 0.1,
    hold_time: float = 0.4,
    doublet_rate: float = 90.0,
    doublet_time: float = 0.15,
    radius: float = 0.5,
    period: float | None = None,
    laps: float = 3.0,
    lissajous_amp: tuple[float, float] = (0.6, 0.4),
    ramp: float = 2.0,
    max_pos_err: float = 0.6,
    max_tilt: float = 30.0,
    max_speed: float = 1.5,
    out_dir: str = "results/rate_mode",
):
    """Fly a rate-mode experiment on the real drone (or crazyflow_itl) and save the log.

    Args:
        label: Firmware under test, e.g. ``before`` or ``after`` (log name and metadata).
        scenario: One of ``pulse``, ``doublet``, ``circle``, ``lissajous``.
        config: Config in ``config/`` (or absolute path); its first ``[[deploy.drones]]`` entry
            selects the drone and ``deploy.connection`` selects radio or crazyflow_itl (udp).
        firmware: Firmware commit for the metadata. Defaults to the commit known for ``label``.
        hover: Hover point in the world frame [m]; trajectories start there.
        freq: Off-board control and setpoint send frequency [Hz].
        kp_att: Gain from attitude error (rotation vector, rad) to body rates (rad/s).
        max_rate: Body-rate clip of the closed-loop controller [rad/s].
        pitch_sign: Sign of the cflib2 pitch argument per +wy; -1 for PR head 015ae8a4.
        takeoff_time: Duration of the high-level take-off [s].
        hover_time: Initial closed-loop rate-mode hover [s].
        n_trials: Pulse (default 8: +roll, +pitch, -roll, -pitch, ...) or doublet trials
            (default 6: x, y, z with + then - sign).
        settle_time: Closed-loop hover before each trial and before landing [s].
        pulse_rate: Pulse body rate [deg/s].
        pulse_time: Pulse duration [s]; the nominal tilt is ``pulse_rate * pulse_time``.
        hold_time: Zero-rate hold after the pulse, with constant hover thrust [s].
        doublet_rate: Doublet step amplitude R [deg/s].
        doublet_time: Duration of each doublet step (+R, -R, 0) [s]; peak tilt is R * time.
        radius: Circle radius [m].
        period: Circle (default 4 s) or Lissajous (default 6 s) period [s].
        laps: Circle laps or Lissajous cycles at full speed.
        lissajous_amp: Lissajous x and y amplitudes [m].
        ramp: Speed ramp-up and ramp-down time of trajectories [s].
        max_pos_err: Distance from the target that ends an open-loop window early; twice this
            aborts the flight [m].
        max_tilt: Tilt that ends an open-loop window early [deg].
        max_speed: Speed that aborts the experiment and lands [m/s].
        out_dir: Output directory, relative to the repository root.
    """
    import rclpy

    logging.basicConfig(level=logging.INFO)
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario {scenario!r}; expected one of {SCENARIOS}")
    hover_pos = np.asarray(hover, dtype=float)
    kw: dict[str, Any] = dict(settle_time=settle_time)
    if scenario == "pulse":
        kw |= dict(n_trials=n_trials or 8, rate=pulse_rate, pulse_time=pulse_time,
                   hold_time=hold_time)  # fmt: skip
    elif scenario == "doublet":
        kw |= dict(n_trials=n_trials or 6, rate=doublet_rate, step_time=doublet_time)
    elif scenario == "circle":
        kw["reference"] = circle_reference(hover_pos, radius, period or 4.0, laps, ramp)
    else:
        kw["reference"] = lissajous_reference(hover_pos, *lissajous_amp, period or 6.0, laps, ramp)

    rclpy.init()
    exp = RateModeExperiment(
        config, freq, kp_att, max_rate, hover_pos, max_pos_err, max_tilt, max_speed, pitch_sign
    )
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = ROOT / out_dir / f"{label}_{scenario}_{int(freq)}hz_{stamp}.npz"
    emergency = True
    try:
        exp.run(scenario, takeoff_time, hover_time, **kw)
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
            label=label, scenario=scenario, firmware=firmware or FIRMWARE.get(label, "unknown"),
            drone=exp.name, connection=exp.connection, freq=freq, kp_att=kp_att,
            pitch_sign=pitch_sign, pulse_rate=pulse_rate, pulse_time=pulse_time,
            hold_time=hold_time, doublet_rate=doublet_rate, doublet_time=doublet_time,
            hover=hover_pos, phases=np.array(PHASES),
        )  # fmt: skip
        if exp.log["t"]:
            exp.save(path, meta)
        exp.close(emergency_stop=emergency)
        rclpy.try_shutdown()


# --- Pulse comparison (before vs after) --------------------------------------------------------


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
    """Compare pulse logs: tilt during/after the pulse, tilt retention, and hover error.

    Args:
        files: One or more ``.npz`` pulse logs written by ``fly``.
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


# --- Rate-tracking analysis ----------------------------------------------------------------------


def _zoh(t_query: np.ndarray, t: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Zero-order-hold lookup of samples ``x`` at times ``t`` (NaN before the first sample)."""
    idx = np.searchsorted(t, t_query, side="right") - 1
    out = x[np.clip(idx, 0, len(x) - 1)].astype(float)
    out[idx < 0] = np.nan
    return out


def align_onboard(data: Mapping[str, np.ndarray]) -> tuple[float, float]:
    """Map firmware ms to the host time of the setpoint active onboard: ``t = fw / 1000 + c``.

    ``ctrltarget.thrust`` is the setpoint thrust the firmware received, so ``c`` is the shift that
    makes it equal the host ZOH command PWM. Returns ``c`` and the fraction of exact matches.
    """
    fw = data["ob_target_fw_ms"] / 1000.0
    sp_thrust = data["ob_target_values"][:, 0]
    t, pwm = data["t"], data["cmd_pwm"]
    ok = np.isfinite(pwm)
    t, pwm = t[ok], np.trunc(pwm[ok])  # the radio packet carries int(pwm)
    rx = data["ob_target_host_t"]
    c0 = float(np.median(rx - fw))  # host receive time; the active setpoint was sent earlier
    active = (fw + c0 > t[0] + 0.5) & (fw + c0 < t[-1] - 0.5)
    best_c, best_err = c0, np.inf
    for c in c0 + np.arange(-0.2, 0.05, 0.001):
        err = np.nanmean(np.abs(sp_thrust[active] - _zoh(fw[active] + c, t, pwm)))
        if err < best_err:
            best_c, best_err = float(c), err
    match = np.abs(sp_thrust[active] - _zoh(fw[active] + best_c, t, pwm)) < 0.5
    return best_c, float(np.mean(match))


def _lag(cmd: np.ndarray, meas: np.ndarray, dt: float, max_lag: float = 0.15) -> float:
    """Delay of ``meas`` behind ``cmd`` [s] from the cross-correlation peak (parabolic refine)."""
    cmd, meas = cmd - cmd.mean(), meas - meas.mean()
    lags = np.arange(int(max_lag / dt) + 1)
    corr = np.array([np.dot(cmd[: len(cmd) - k], meas[k:]) for k in lags])
    k = int(np.argmax(corr))
    if k == len(lags) - 1:  # peak at the search limit: no reliable lag (e.g. a constant command)
        return float("nan")
    if 0 < k < len(lags) - 1:
        a, b, c = corr[k - 1], corr[k], corr[k + 1]
        denom = a - 2 * b + c
        k = k + (0.5 * (a - c) / denom if denom != 0 else 0.0)
    return float(k * dt)


def _step_metrics(t: np.ndarray, y: np.ndarray, y0: float, y1: float, t_step: float) -> dict:
    """Rise time (10-90 %), overshoot [% of step] and final error of one step from y0 to y1."""
    rel = (y - y0) / (y1 - y0)
    after = t >= t_step
    t_a, r_a = t[after], rel[after]

    def crossing(level: float) -> float:
        above = np.flatnonzero(r_a >= level)
        if len(above) == 0:
            return np.nan
        i = above[0]
        if i == 0:
            return float(t_a[0])
        return float(np.interp(level, [r_a[i - 1], r_a[i]], [t_a[i - 1], t_a[i]]))

    tail = t_a >= t_a[-1] - 0.05 if len(t_a) else after
    return {
        "rise": crossing(0.9) - crossing(0.1),
        "delay50": crossing(0.5) - t_step,
        "overshoot": 100 * (np.nanmax(r_a) - 1.0) if len(r_a) else np.nan,
        "final_err": float(np.nanmean(y[after][tail] - y1)) if len(t_a) else np.nan,
    }


def analyze(*files: str, out_dir: str | None = None, show_all: bool = False):
    """Body-rate tracking analysis from the onboard gyro, aligned to the host commands.

    For each log: clock alignment quality, per-axis rate tracking error (RMS, mean = steady bias,
    lag), doublet step metrics, a high-frequency proxy of the onboard torque command (derivative
    kick at setpoint updates), position tracking error, and a figure next to the log.

    Args:
        files: ``.npz`` logs written by ``fly`` with onboard logs.
        out_dir: Directory for the figures. Defaults to each log's directory.
        show_all: Also print per-doublet step metrics.
    """
    import matplotlib.pyplot as plt

    rows = []
    for f in files:
        data = dict(np.load(f))
        name = Path(f).name
        scenario = str(data.get("meta_scenario", "pulse"))
        freq = float(data["meta_freq"])
        if "ob_rates_values" not in data or "ob_target_values" not in data:
            print(f"{name}: no onboard logs, skipped")
            continue
        c, match = align_onboard(data)
        fw = data["ob_rates_fw_ms"] / 1000.0 + c
        gyro = np.radians(data["ob_rates_values"][:, :3])  # FLU rad/s
        cmd_torque = data["ob_rates_values"][:, 3:6]
        t, phase, cmd = data["t"], data["phase"], data["cmd_rates"]
        ok = np.isfinite(cmd[:, 0])
        sp = np.stack([_zoh(fw, t[ok], cmd[ok, i]) for i in range(3)], axis=1)
        ph = _zoh(fw, t, phase).astype(float)
        # The firmware's own yaw-rate setpoint checks both the alignment and the yaw sign mapping.
        fw_t = data["ob_target_fw_ms"] / 1000.0 + c
        rate_phases = [
            PHASES.index(p) for p in ("hover", "settle", "pulse", "hold", "doublet", "track")
        ]
        in_rate = np.isin(_zoh(fw_t, t, phase), rate_phases)
        sp_yaw_fw = np.radians(data["ob_target_values"][in_rate, 1])
        dyaw = np.degrees(np.abs(sp_yaw_fw - _zoh(fw_t[in_rate], t[ok], cmd[ok, 2])))
        dyaw = dyaw[np.isfinite(dyaw)]
        print(f"\n== {name}  scenario={scenario}  freq={freq:.0f} Hz  firmware="
              f"{data.get('meta_firmware', '?')}")  # fmt: skip
        print(
            f"   clock alignment: c={c:.3f} s, thrust setpoint match {100 * match:.1f} %, onboard "
            f"yaw-rate setpoint - host: median {np.median(dyaw):.2f}, p95 "
            f"{np.percentile(dyaw, 95):.2f} deg/s (single-sample jitter at steps is expected)"
        )

        groups = {"hover+settle": ("hover", "settle"), "track": ("track",),
                  "doublet": ("doublet",), "pulse+hold": ("pulse", "hold")}  # fmt: skip
        dt = ONBOARD_PERIOD_MS / 1000.0
        for gname, phases in groups.items():
            m = np.isin(ph, [PHASES.index(p) for p in phases]) & np.all(np.isfinite(sp), axis=1)
            if m.sum() < 20:
                continue
            err = gyro[m] - sp[m]
            # D-kick proxy: RMS of the torque command minus its 5-sample (50 ms) running mean.
            hf = cmd_torque[m] - np.stack(
                [
                    np.convolve(np.pad(x, 2, mode="edge"), np.ones(5) / 5, "valid")
                    for x in cmd_torque[m].T
                ],
                axis=1,
            )
            for i, ax in enumerate("xyz"):
                row = dict(
                    log=name, scenario=scenario, freq=freq, group=gname, axis=ax,
                    rms_cmd=np.degrees(np.sqrt(np.mean(sp[m, i] ** 2))),
                    rms_err=np.degrees(np.sqrt(np.mean(err[:, i] ** 2))),
                    mean_err=np.degrees(np.mean(err[:, i])),
                    lag_ms=1000 * _lag(sp[m, i], gyro[m, i], dt),
                    torque_hf=float(np.sqrt(np.mean(hf[:, i] ** 2))),
                )  # fmt: skip
                rows.append(row)
        # Doublet step metrics: three steps per doublet (0->+R, +R->-R, -R->0).
        doublet_steps = []
        if scenario == "doublet":
            trial = data["trial"]
            for k in np.unique(trial[phase == PHASES.index("doublet")]):
                idx = np.flatnonzero((trial == k) & (phase == PHASES.index("doublet")))
                axis = int(np.argmax(np.abs(cmd[idx[0]])))
                levels, edges = [0.0], []
                for j in idx:
                    if cmd[j, axis] != levels[-1]:
                        levels.append(float(cmd[j, axis]))
                        edges.append(float(t[j]))
                edges.append(float(t[idx[-1]]) + 1.0 / freq)
                for s_i in range(len(edges) - 1):
                    w = (fw >= edges[s_i] - 0.03) & (fw < edges[s_i + 1])
                    if w.sum() < 4:
                        continue
                    metrics = _step_metrics(
                        fw[w], gyro[w, axis], levels[s_i], levels[s_i + 1], edges[s_i]
                    )
                    doublet_steps.append(dict(trial=int(k), axis="xyz"[axis], step=s_i, **metrics))
            if doublet_steps:
                print("   doublet steps (mean over trials; rise/delay in ms, overshoot in %, "
                      "final error in deg/s):")  # fmt: skip
                for ax in "xyz":
                    for s_i, sname in enumerate(("0->+R", "+R->-R", "-R->0")):
                        sel = [d for d in doublet_steps if d["axis"] == ax and d["step"] == s_i]
                        if not sel:
                            continue
                        mean = {
                            k: np.nanmean([d[k] for d in sel])
                            for k in sel[0]
                            if k not in ("trial", "axis", "step")
                        }
                        rise, delay = 1000 * mean["rise"], 1000 * mean["delay50"]
                        final = np.degrees(mean["final_err"])
                        print(
                            f"     {ax} {sname:7s} n={len(sel)}  rise={rise:5.0f}  "
                            f"delay50={delay:5.0f}  overshoot={mean['overshoot']:5.1f}  "
                            f"final_err={final:6.1f}"
                        )
                if show_all:
                    for d in doublet_steps:
                        print(f"       {d}")
        track = phase == PHASES.index("track")
        if track.any() and "ref_pos" in data:
            e = data["pos"][track] - data["ref_pos"][track]
            exy = np.linalg.norm(e[:, :2], axis=1)
            print(
                f"   position tracking: xy RMS {100 * np.sqrt(np.mean(exy**2)):.1f} cm, "
                f"z RMS {100 * np.sqrt(np.mean(e[:, 2] ** 2)):.1f} cm, "
                f"max xy {100 * exy.max():.1f} cm"
            )
        host_dt = np.diff(
            t[np.isin(phase, [PHASES.index(p) for p in ("track", "hover", "settle")])]
        )
        host_dt = host_dt[host_dt < 0.1]
        med, p99 = 1000 * np.median(host_dt), 1000 * np.percentile(host_dt, 99)
        print(f"   host loop: median {med:.1f} ms, p99 {p99:.1f} ms (target {1000 / freq:.1f} ms)")

        # Figure: commanded vs measured rates for the scenario phase, plus the xy path for tracks.
        main = {"circle": "track", "lissajous": "track", "doublet": "doublet"}.get(
            scenario, "pulse"
        )
        m_main = np.isin(ph, [PHASES.index(main), PHASES.index("hold")])
        if not m_main.any():
            m_main = np.isin(ph, [PHASES.index("hover")])
        t_lo = fw[m_main].min() - 0.5
        t_hi = min(fw[m_main].max() + 0.5, t_lo + (12.0 if main == "track" else 1e9))
        w = (fw >= t_lo) & (fw <= t_hi)
        n_rows = 4 if main == "track" else 3
        fig, axes = plt.subplots(n_rows, 1, figsize=(12, 2.6 * n_rows))
        for i, ax_name in enumerate(("roll rate wx", "pitch rate wy", "yaw rate wz")):
            axes[i].step(
                fw[w], np.degrees(sp[w, i]), where="post", color="k", lw=1, label="command"
            )
            axes[i].plot(fw[w], np.degrees(gyro[w, i]), color="tab:blue", lw=1, label="gyro")
            axes[i].set_ylabel(f"{ax_name} [deg/s]")
            axes[i].legend(loc="upper right")
        axes[2].set_xlabel("host time [s]")
        if main == "track":
            axes[3].plot(
                data["ref_pos"][track, 0], data["ref_pos"][track, 1], "k--", label="reference"
            )
            axes[3].plot(
                data["pos"][track, 0], data["pos"][track, 1], color="tab:blue", label="flown"
            )
            axes[3].set_aspect("equal")
            axes[3].set_xlabel("x [m]")
            axes[3].set_ylabel("y [m]")
            axes[3].legend(loc="upper right")
        fig.suptitle(f"{name}: {scenario}, {freq:.0f} Hz setpoints")
        fig.tight_layout()
        target_dir = Path(out_dir) if out_dir else Path(f).parent
        out_path = target_dir / (Path(f).stem + "_tracking.png")
        fig.savefig(out_path, dpi=130)
        plt.close(fig)
        print(f"   figure: {out_path}")

    if rows:
        header = ("log", "group", "ax", "cmd rms", "err rms", "err mean", "lag ms", "torque hf")
        print("\n{:46s} {:12s} {:2s} {:>8s} {:>8s} {:>8s} {:>7s} {:>9s}".format(*header))
        for r in rows:
            print(
                f"{r['log'][:46]:46s} {r['group']:12s} {r['axis']:2s} {r['rms_cmd']:8.1f} "
                f"{r['rms_err']:8.1f} {r['mean_err']:8.2f} {r['lag_ms']:7.0f} {r['torque_hf']:9.0f}"
            )
        print(
            "(rates in deg/s; err = gyro - command; torque hf = RMS of the onboard torque command "
            "minus its 50 ms running mean, a proxy for the derivative kick)"
        )


def check_logs(config: str = "level2.toml", duration: float = 3.0, reboot: bool = False):
    """Read-only pre-flight check of the onboard log blocks (no arming, no mocap).

    Args:
        config: Config in ``config/`` (or absolute path) selecting the drone and connection.
        duration: Logging duration [s].
        reboot: Power-cycle the STM32 first and print the firmware build line from the boot
            console, e.g. ``Build ...:015ae8a49229 ... CLEAN`` for PR head 015ae8a4.
    """
    from cflib2 import Crazyflie, LinkContext

    from lsy_drone_racing.utils import load_config

    cfg = load_config(ROOT / "config" / config)
    drone = cfg.deploy.drones[0]
    if cfg.deploy.get("connection", "radio") == "udp":
        uri = "udp://127.0.0.1:19850"
    else:
        uri = f"radio://0/{drone['channel']}/2M/E7E7E7E7{drone['id']:02X}"

    async def main() -> None:
        context = LinkContext()
        if reboot and uri.startswith("radio"):
            await Crazyflie.power_off_stm32_domain(context, uri)
            await asyncio.sleep(0.5)
            await Crazyflie.power_on_stm32_domain(context, uri)
            await asyncio.sleep(3.0)  # boot
        cf = await Crazyflie.connect_from_uri(context, uri)
        log = OnboardLog(time.perf_counter())
        try:
            if uri.startswith("radio"):  # crazyflow_itl does not answer version requests
                print(f"{uri}: firmware {await cf.platform().get_firmware_version()}")
            if reboot:
                await asyncio.sleep(1.0)
                lines = [ln.strip() for ln in await cf.console().get_lines()]
                build = [ln for ln in lines if "Build" in ln or "up and running" in ln]
                print(
                    "  boot console: " + (" | ".join(build) if build else "no build line received")
                )
            await log.start(cf)
            await asyncio.sleep(duration)
            await log.stop()
        finally:
            await cf.disconnect()
        for key, buf in log.data.items():
            n = len(buf["fw_ms"])
            fw = np.asarray(buf["fw_ms"])
            rate = (n - 1) / ((fw[-1] - fw[0]) / 1000) if n > 1 else 0.0
            last = dict(zip(ONBOARD_BLOCKS[key], np.round(buf["values"][-1], 2))) if n else {}
            print(f"  block {key!r}: {n} samples, {rate:.0f} Hz, last {last}")
        if set(log.data) != set(ONBOARD_BLOCKS):
            print("  WARNING: not all onboard blocks are available; analyze needs both")

    asyncio.run(main())


if __name__ == "__main__":
    fire.Fire({"fly": fly, "plot": plot, "analyze": analyze, "check_logs": check_logs})
