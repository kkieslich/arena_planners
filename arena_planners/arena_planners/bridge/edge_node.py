"""Edge node and subprocess helper for the DRL planner bridge."""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import math
import os
import signal
import subprocess
import threading
import typing
import uuid

import geometry_msgs.msg
import numpy as np
import rclpy.publisher
import rclpy.qos
import yaml
from arena_rclpy_mixins import ArenaMixinNode
from arena_rclpy_mixins.params import Param, Range, declare
from arena_robots.lockstep_beat import LockstepBeat
from rcl_interfaces.msg import ParameterType
from rcl_interfaces.srv import GetParameters
from rclpy.impl.rcutils_logger import RcutilsLogger

from .chunk import (
    CHUNK_TYPES,
    ChunkConfig,
    VelocityChunk,
    WaypointChunk,
    chunk_config_from_manifest,
    chunk_limits,
    start_chunk,
    step_chunk,
)
from .discrete import (
    Limits,
    Move,
    Primitives,
    primitives_from_manifest,
    start_move,
    step_move,
)
from .protocol import (
    PROTOCOL_VERSION,
    SCHEMA_VERSION,
    Action,
    BridgeError,
    Bye,
    Cancel,
    CancelAck,
    Error,
    Frame,
    Heartbeat,
    Init,
    InitAck,
    Obs,
    ProtocolError,
    Reset,
    ResetAck,
    Shutdown,
    decode_frame,
    encode_frame,
)
from .transport import (
    TransportSet,
    ZmqPullTransport,
    ZmqPushTransport,
    env_from_endpoints,
    generate_transport_set,
)

if typing.TYPE_CHECKING:
    from arena_rclpy_mixins import ActionClientWrapper, Time

    from arena_planners.observations.pipeline import Pipeline


_PR_SET_PDEATHSIG = 1
_PHYSICS_DT_TIMEOUT_S = 5.0
_PLANNER_THREAD_ENV = {
    "OMP_NUM_THREADS": "4",
    "MKL_NUM_THREADS": "4",
    "OPENBLAS_NUM_THREADS": "4",
    "OMP_WAIT_POLICY": "PASSIVE",
}
_TIMING_LOG_EVERY = 100
_FOLLOW_RATE_HZ = 20.0
_WARN_FIRST_S = 1.0
_WARN_MAX_S = 60.0
_OBS_SYNC_WAIT_S = 0.05
_OBS_STAMP_EPS_NS = 1_000_000
_GLOBAL_PLAN_READY_POLL_S = 0.05
_GLOBAL_PLAN_CALL_TIMEOUT_S = 10.0


class _Patience:
    """One wait on the planner: warns at doubling intervals, dies past deadline_s (0 = never)."""

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        logger: RcutilsLogger,
        what: str,
        deadline_s: float,
    ) -> None:
        self._loop = loop
        self._logger = logger
        self._what = what
        self._deadline_s = deadline_s
        self._started = loop.time()
        self._next_warn = _WARN_FIRST_S

    @property
    def elapsed(self) -> float:
        return self._loop.time() - self._started

    def slice_s(self) -> float:
        """Seconds to block before the next check."""
        due = self._next_warn if self._deadline_s <= 0 else min(self._next_warn, self._deadline_s)
        return max(due - self.elapsed, 0.01)

    def check(self) -> None:
        elapsed = self.elapsed
        if self._deadline_s > 0 and elapsed >= self._deadline_s:
            raise _PlannerDiedError(f"no {self._what} after {elapsed:.0f}s (deadline {self._deadline_s:g}s)")
        if elapsed >= self._next_warn:
            self._logger.warning(f"no {self._what} after {elapsed:.0f}s, still waiting")
            self._next_warn = elapsed + min(self._next_warn, _WARN_MAX_S)


class _PlannerDiedError(RuntimeError):
    """Raised once the planner subprocess is gone or unusable."""


_libc = ctypes.CDLL("libc.so.6", use_errno=True)


def _die_with_parent() -> None:
    _libc.prctl(_PR_SET_PDEATHSIG, signal.SIGTERM, 0, 0, 0)


class PlannerProcess:
    """Thin subprocess wrapper owning one planner child process."""

    def __init__(
        self,
        command: list[str],
        endpoints: TransportSet,
        extra_env: dict[str, str] | None = None,
    ) -> None:
        self._command = command
        self._endpoints = endpoints
        self._extra_env = extra_env or {}
        self._proc: subprocess.Popen | None = None

    def start(self) -> None:
        env = os.environ.copy()
        for key, value in _PLANNER_THREAD_ENV.items():
            env.setdefault(key, value)
        env.update(env_from_endpoints(self._endpoints))
        env.update(self._extra_env)
        self._proc = subprocess.Popen(
            self._command,
            preexec_fn=_die_with_parent,
            env=env,
        )

    def is_alive(self) -> bool:
        if self._proc is None:
            return False
        return self._proc.poll() is None

    @property
    def returncode(self) -> int | None:
        if self._proc is None:
            return None
        return self._proc.poll()

    def stop(self, grace_seconds: float = 2.0) -> int:
        if self._proc is None:
            return 0
        if self._proc.poll() is not None:
            return self._proc.returncode  # type: ignore[return-value]
        with contextlib.suppress(ProcessLookupError, PermissionError):
            self._proc.terminate()
        try:
            self._proc.wait(timeout=grace_seconds)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                self._proc.kill()
            self._proc.wait()
        return self._proc.returncode  # type: ignore[return-value]

    def __enter__(self) -> PlannerProcess:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()


_CMD_VEL_QOS = rclpy.qos.QoSProfile(
    depth=1,
    reliability=rclpy.qos.ReliabilityPolicy.RELIABLE,
    durability=rclpy.qos.DurabilityPolicy.VOLATILE,
)


def _load_manifest(manifest: dict | str) -> dict:
    if isinstance(manifest, dict):
        return manifest
    with open(manifest) as fh:
        return yaml.safe_load(fh) or {}


class PlannerEdgeNode(ArenaMixinNode):
    """Edge-side ROS node that owns one planner subprocess and drives the obs/action loop."""

    def __init__(
        self,
        node_name: str,
        manifest: dict | str,
        planner_command: list[str],
        cmd_vel_topic: str,
        namespace: str = "",
        source_frame: str = "",
        target_frame: str = "map",
        is_holonomic: bool = False,
        simulation_namespace: str = "",
        velocity_limits: dict[str, tuple[float, float]] | None = None,
        deadline_s: float = 0.0,
        global_plan_action: str = "",
        global_plan_key: str = "global_plan",
        replan_period_s: float = 1.0,
        planner_id: str = "",
        pre_tick_hook: typing.Callable[[Time], typing.Awaitable[None]] | None = None,
        **kwargs: object,
    ) -> None:
        super().__init__(node_name, namespace=namespace, use_global_arguments=False, **kwargs)
        self._manifest_raw = manifest
        self._planner_command = planner_command
        self._cmd_vel_topic = cmd_vel_topic
        self._source_frame = source_frame
        self._target_frame = target_frame
        self._is_holonomic = bool(is_holonomic)
        self._simulation_namespace = simulation_namespace
        self._velocity_limits = velocity_limits or {}
        self._deadline_s = float(deadline_s)
        self._global_plan_action = str(global_plan_action)
        self._global_plan_key = str(global_plan_key)
        self._replan_period_s = float(replan_period_s)
        self._planner_id = str(planner_id)
        self._pre_tick_hook = pre_tick_hook
        self._primitives = Primitives()
        self._move_limits = Limits.from_velocity_limits(self._velocity_limits)
        self._chunk_config = ChunkConfig()
        self._chunk_limits = chunk_limits(self._chunk_config, self._velocity_limits)
        self._execution: Move | WaypointChunk | VelocityChunk | None = None

        self._obs_manager: Pipeline | None = None
        self._plan_client: ActionClientWrapper | None = None
        self._replan_every_ticks: int = 10
        self._ticks_since_plan: int = 0
        self._plan_due: bool = False
        self._active_goal_pose: geometry_msgs.msg.PoseStamped | None = None
        self._pending_phase_reset: tuple[str, dict | None] | None = None
        self._reanchor_requested: bool = False
        self._skip_initial_rate_tick: bool = False
        self._active_rate_done: asyncio.Event | None = None
        self._active_rate_queue: asyncio.Queue[float] | None = None
        self._proc: PlannerProcess | None = None
        self._data_push: ZmqPushTransport | None = None
        self._data_pull: ZmqPullTransport | None = None
        self._control_push: ZmqPushTransport | None = None
        self._control_pull: ZmqPullTransport | None = None
        self._run_id: str = uuid.uuid4().hex

        self._action_queue: asyncio.Queue[Frame | _PlannerDiedError] = asyncio.Queue()
        self._ack_queue: asyncio.Queue[Frame] = asyncio.Queue()
        self._io_thread: threading.Thread | None = None
        self._io_stop = threading.Event()
        self._dead: str | None = None

        self._cmd_vel_pub: rclpy.publisher.Publisher | None = None
        self._driving = False
        self._episode_active = False
        self._physics_dt_ns: int = 0
        self._signal = ""
        self._seq: int = 0
        self._last_heartbeat_ns: int = 0
        self._heartbeat_period_s: float = 0.0

        self._rate = declare(
            self,
            Param[float](
                "planner_rate_hz",
                10.0,
                "Planner step rate in Hz.",
                constraint=Range(lo=0.0, lo_open=True),
            ),
        )
        self._dropped_features_logged: set[str] = set()
        self._interval: float = 1.0 / self._rate.value
        self._follow_interval: float = 1.0 / _FOLLOW_RATE_HZ
        self._beat: LockstepBeat | None = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def setup(self) -> None:
        manifest = _load_manifest(self._manifest_raw)
        obs_config = manifest.get("observations") or {}
        action_type = manifest.get("action_type", "differential_drive")
        if action_type == "discrete":
            self._primitives = primitives_from_manifest(manifest)
        elif action_type in CHUNK_TYPES:
            self._chunk_config = chunk_config_from_manifest(manifest)
            self._chunk_limits = chunk_limits(self._chunk_config, self._velocity_limits)

        endpoints = generate_transport_set()

        self._cmd_vel_pub = self.create_publisher(
            geometry_msgs.msg.Twist,
            self._cmd_vel_topic,
            _CMD_VEL_QOS,
        )

        from arena_planners.observations.pipeline import Pipeline  # noqa: PLC0415

        ns = self.get_namespace()
        self._obs_manager = Pipeline.from_config(
            config=obs_config,
            node=self,
            ns=ns,
            source_frame=self._source_frame,
            target_frame=self._target_frame,
            simulation_ns=self._simulation_namespace,
        )

        self._interval, self._follow_interval = await self._snap_intervals()
        self._replan_every_ticks = max(1, round(self._replan_period_s / self._interval))
        if self._global_plan_action:
            from nav2_msgs.action import ComputePathToPose  # noqa: PLC0415

            plan_timeout = self._deadline_s if self._deadline_s > 0.0 else _GLOBAL_PLAN_CALL_TIMEOUT_S
            self._plan_client = self.create_action_client_wrapper(
                ComputePathToPose,
                self._global_plan_action,
                timeout=plan_timeout,
            )
        self._beat = LockstepBeat(self, "planner", grace_s=None, sleep=asyncio.sleep)

        self._proc = PlannerProcess(self._planner_command, endpoints)
        self._proc.start()

        self._data_push = ZmqPushTransport(endpoints.obs.endpoint, mode="bind")
        self._data_pull = ZmqPullTransport(endpoints.action.endpoint, mode="bind")
        self._control_push = ZmqPushTransport(endpoints.control.endpoint, mode="bind", control=True)
        self._control_pull = ZmqPullTransport(endpoints.ctrl_ack.endpoint, mode="bind", control=True)

        init_frame = Init(
            protocol_version=PROTOCOL_VERSION,
            schema_version=SCHEMA_VERSION,
            obs_schema=obs_config,
            action_schema={"action_type": action_type},
            planner_config=manifest.get("config") or {},
            run_id=self._run_id,
        )

        patience = self._patience(f"connect (command={self._planner_command!r})")
        while not self._control_push.poll(timeout_ms=200):
            if not self._proc.is_alive():
                rc = self._proc.returncode
                raise RuntimeError(
                    f"planner subprocess exited before connecting (returncode={rc}); command={self._planner_command!r}"
                )
            patience.check()
            await asyncio.sleep(0)
        self._control_push.send_frame(encode_frame(init_frame))

        patience = self._patience("init_ack")
        init_ack_buf: bytes | None = None
        while True:
            if self._control_pull.poll(timeout_ms=200):
                init_ack_buf = self._control_pull.recv_frame()
                break
            if not self._proc.is_alive():
                rc = self._proc.returncode
                raise RuntimeError(
                    f"planner subprocess exited before init_ack (returncode={rc}); command={self._planner_command!r}"
                )
            patience.check()
            await asyncio.sleep(0)
        init_ack = decode_frame(init_ack_buf)
        if not isinstance(init_ack, InitAck):
            raise ProtocolError(f"expected init_ack, got {init_ack!r}")

        caps: dict = init_ack.capabilities if isinstance(init_ack.capabilities, dict) else {}
        self._heartbeat_period_s = float(caps.get("heartbeat_period_s", 0.0))

        self._io_stop.clear()
        self._io_thread = threading.Thread(target=self._io_loop, name="planner-io", daemon=True)
        self._io_thread.start()

    async def teardown(self) -> None:
        if self._control_push is not None and self._dead is None:
            try:
                self._control_push.send_frame(encode_frame(Shutdown()))
                bye = await self._await_bye(0.5)
                if bye is not None and not isinstance(bye, Bye):
                    self.get_logger().warning(f"expected bye, got {bye!r}")
            except Exception as exc:
                self.get_logger().warning(f"shutdown handshake failed: {exc}")

        self._io_stop.set()
        if self._io_thread is not None:
            self._io_thread.join(timeout=3.0)

        rc: int = 0
        if self._proc is not None:
            rc = self._proc.stop()

        for sock in (
            self._data_push,
            self._data_pull,
            self._control_push,
            self._control_pull,
        ):
            if sock is not None:
                sock.close()

        if self._obs_manager is not None:
            self._obs_manager.shutdown()
        if self._plan_client is not None:
            self._plan_client.client.destroy()
            self._plan_client = None

        if rc not in (0, -signal.SIGTERM, -signal.SIGKILL):
            raise RuntimeError(f"planner subprocess exited with code {rc}")

    async def _await_bye(self, timeout_s: float) -> Frame | None:
        """The planner's reply to Shutdown, read through the I/O thread while it owns control_pull."""
        if self._io_thread is not None and self._io_thread.is_alive():
            with contextlib.suppress(TimeoutError):
                return await asyncio.wait_for(self._ack_queue.get(), timeout=timeout_s)
            return None
        if self._control_pull is not None and self._control_pull.poll(round(timeout_s * 1000)):
            return decode_frame(self._control_pull.recv_frame())
        return None

    # ------------------------------------------------------------------
    # I/O thread
    # ------------------------------------------------------------------

    def _io_loop(self) -> None:
        """Dedicated I/O thread: routes data_pull to action_queue, control_pull to ack_queue.
        Heartbeats arrive on control_pull and update last-seen."""
        loop = self.event_loop
        while not self._io_stop.is_set():
            if self._data_pull is not None and self._data_pull.poll(timeout_ms=10):
                try:
                    frame = decode_frame(self._data_pull.recv_frame())
                    if isinstance(frame, Action):
                        loop.call_soon_threadsafe(self._action_queue.put_nowait, frame)
                    elif isinstance(frame, Error):
                        self._mark_dead(f"planner error {frame.code}: {frame.msg}")
                    else:
                        self.get_logger().warning(f"unexpected frame on data channel: {frame!r}")
                except Exception as exc:
                    self.get_logger().error(f"IO thread data decode error: {exc}")

            if self._control_pull is not None and self._control_pull.poll(timeout_ms=0):
                try:
                    frame = decode_frame(self._control_pull.recv_frame())
                    if isinstance(frame, Heartbeat):
                        self._last_heartbeat_ns = frame.monotonic_ns
                    else:
                        loop.call_soon_threadsafe(self._ack_queue.put_nowait, frame)
                except Exception as exc:
                    self.get_logger().error(f"IO thread control decode error: {exc}")

            if not self._proc or not self._proc.is_alive():
                rc = self._proc.returncode if self._proc else None
                self._mark_dead(f"planner process exited (returncode={rc})")
                break

    def _mark_dead(self, reason: str) -> None:
        if self._dead is not None:
            return
        self._dead = reason
        self.get_logger().error(reason)
        self.event_loop.call_soon_threadsafe(self._action_queue.put_nowait, _PlannerDiedError(reason))

    # ------------------------------------------------------------------
    # Per-tick main loop
    # ------------------------------------------------------------------

    async def run_loop(self) -> None:
        """Drive the obs/action cycle under the `planner/<robot>` lockstep beat,
        pulsing each tick with the obs stamp its action was computed for."""
        assert self._obs_manager is not None
        assert self._beat is not None
        assert self._data_push is not None

        self.get_logger().info(f"run_loop entered interval_s={self._interval:.4f} deadline_s={self._deadline_s:g}")

        try:
            loop = self.event_loop
            outer_done = asyncio.Event()
            follow = loop.create_task(self._follow_loop(outer_done))
            timing = {"sim": 0.0, "plan": 0.0, "collect": 0.0, "action": 0.0}
            pulsed_at = loop.time()
            try:
                await self._beat.acquire(self._interval)
                while not outer_done.is_set():
                    self._reanchor_requested = False
                    skip_zero_dt = self._skip_initial_rate_tick
                    self._skip_initial_rate_tick = False
                    with self.sim_time_rate(1.0 / self._interval) as (
                        done,
                        rate_events,
                    ):
                        self._active_rate_done = done
                        self._active_rate_queue = rate_events
                        while not done.is_set():
                            dt = await rate_events.get()
                            if self._reanchor_requested:
                                break
                            if skip_zero_dt and dt == 0.0:
                                skip_zero_dt = False
                                continue
                            skip_zero_dt = False

                            tick_start = loop.time()
                            timing["sim"] += tick_start - pulsed_at

                            t = self.sim_time
                            if not self._driving and not self._episode_active and self._pending_phase_reset is None:
                                self._beat.pulse(stamp=t.to_msg())
                                pulsed_at = loop.time()
                                continue

                            await self._await_tick_observations(t)
                            if self._pre_tick_hook is not None:
                                await self._pre_tick_hook(t)
                            if self._pending_phase_reset is not None:
                                ep_id, init_state = self._pending_phase_reset
                                self._pending_phase_reset = None
                                await self._apply_in_episode_phase_reset(ep_id, init_state, t)
                            if not self._driving:
                                self._beat.pulse(stamp=t.to_msg())
                                pulsed_at = loop.time()
                                continue

                            plan_start = loop.time()
                            await self._maybe_replan(t)
                            plan_done = loop.time()
                            timing["plan"] += plan_done - plan_start

                            features = self._filter_wire_features(self._obs_manager.collect())
                            if self._execution is not None and self._advance_execution(features, t.to_seconds()):
                                self._beat.pulse(stamp=t.to_msg())
                                pulsed_at = loop.time()
                                continue
                            self._seq += 1
                            collected_at = loop.time()
                            timing["collect"] += collected_at - plan_done

                            obs_frame = Obs(
                                t_sec=t.sec,
                                t_nanosec=t.nanosec,
                                seq=self._seq,
                                features=features,
                            )
                            try:
                                self._data_push.send_frame(encode_frame(obs_frame))
                            except BridgeError as exc:
                                self._mark_dead(str(exc))

                            frame = await self._await_action()
                            timing["action"] += loop.time() - collected_at
                            if isinstance(frame, Action):
                                if frame.seq > self._seq:
                                    self.get_logger().warning(
                                        f"discarding impossible Action seq={frame.seq} > sent={self._seq}"
                                    )
                                else:
                                    self._publish_action(frame, features)
                            else:
                                self.get_logger().warning(
                                    f"unexpected non-Action frame on action queue seq={self._seq}: "
                                    f"{type(frame).__name__}={frame!r}"
                                )
                            self._beat.pulse(stamp=t.to_msg())
                            pulsed_at = loop.time()
                            if self._seq % _TIMING_LOG_EVERY == 0:
                                avg = {k: 1e3 * v / _TIMING_LOG_EVERY for k, v in timing.items()}
                                gens = " ".join(
                                    f"{k}={1e3 * v / _TIMING_LOG_EVERY:.1f}"
                                    for k, v in self._obs_manager.generator_seconds.items()
                                )
                                self.get_logger().info(
                                    f"tick wall ms (avg of {_TIMING_LOG_EVERY}): "
                                    f"sim={avg['sim']:.1f} plan={avg['plan']:.1f} "
                                    f"collect={avg['collect']:.1f} action={avg['action']:.1f} "
                                    f"[{gens}]"
                                )
                                timing = dict.fromkeys(timing, 0.0)
                                self._obs_manager.generator_seconds.clear()
            finally:
                outer_done.set()
                self._active_rate_done = None
                self._active_rate_queue = None
                follow.cancel()
                await self._beat.release()
        except BaseException as exc:
            self.get_logger().error(f"run_loop crashed: {exc!r}")
            raise

    async def _await_action(self) -> Frame:
        """Wait for this obs's action: skipping a tick would deadlock a lockstep run against the
        frozen sim, so only the deadline or the planner process exiting ends the wait. Stale actions are dropped."""
        patience = self._patience(f"action for obs seq={self._seq}")
        while True:
            try:
                frame = await asyncio.wait_for(self._action_queue.get(), timeout=patience.slice_s())
            except TimeoutError:
                if self._dead is not None:
                    raise _PlannerDiedError(self._dead) from None
                patience.check()
                continue
            if isinstance(frame, _PlannerDiedError):
                raise frame
            if isinstance(frame, Action) and frame.seq < self._seq:
                self.get_logger().warning(f"dropping stale Action seq={frame.seq} < sent={self._seq}")
                continue
            return frame

    async def _follow_loop(self, done: asyncio.Event) -> None:
        """Drive the move or chunk in progress at the follow rate, so a slow planner's robot keeps its command alive."""
        assert self._obs_manager is not None
        with self.sim_time_rate(1.0 / self._follow_interval) as (_, events):
            while not done.is_set():
                await events.get()
                if self._execution is None:
                    continue
                features = self._filter_wire_features(self._obs_manager.collect())
                self._advance_execution(features, self.sim_time.to_seconds())

    async def _probe_sim_physics_dt_ns(self) -> int:
        sim_ns = self._simulation_namespace.rstrip("/")
        candidates: list[str] = []
        if sim_ns:
            candidates.append(f"{sim_ns}/flatsim/get_parameters")
        candidates.append("/flatsim/get_parameters")
        for srv_name in dict.fromkeys(candidates):
            client = self.create_client_wrapper(GetParameters, srv_name, timeout=0.5)
            try:
                if not client.client.service_is_ready():
                    continue
                response = await client.call_timeout(GetParameters.Request(names=["physics_dt"]))
            except Exception:
                continue
            finally:
                self.destroy_client(client.client)
            values = response.values if response is not None else []
            if values and values[0].type == ParameterType.PARAMETER_DOUBLE and values[0].double_value > 0.0:
                return max(0, round(float(values[0].double_value) * 1_000_000_000))
        return 0

    async def _snap_intervals(self) -> tuple[float, float]:
        """Planner tick and follow tick snapped to whole physics steps so lockstep chunks and ticks coincide."""
        requested = 1.0 / self._rate.value
        follow = min(requested, 1.0 / _FOLLOW_RATE_HZ)
        self._physics_dt_ns = await self._probe_sim_physics_dt_ns()
        client = self.create_client_wrapper(GetParameters, "/arena/get_parameters", timeout=_PHYSICS_DT_TIMEOUT_S)
        dt: float | None = None
        try:
            response = await client.call_timeout(GetParameters.Request(names=["physics_dt"]))
        except Exception as exc:
            self.get_logger().warning(f"physics_dt read failed ({exc}), planner tick stays {requested:.4f}s")
        else:
            values = response.values if response is not None else []
            if values and values[0].type == ParameterType.PARAMETER_DOUBLE and values[0].double_value > 0.0:
                dt_val = float(values[0].double_value)
                dt = dt_val
                self._physics_dt_ns = max(0, round(dt_val * 1_000_000_000))
            else:
                self.get_logger().warning(f"physics_dt unavailable on /arena, planner tick stays {requested:.4f}s")
        finally:
            self.destroy_client(client.client)
        if dt is None:
            return requested, follow
        interval = max(1, round(requested / dt)) * dt
        if abs(interval - requested) > 1e-9:
            self.get_logger().info(
                f"planner_rate_hz={self._rate.value:g} snapped to {1.0 / interval:.3f} Hz "
                f"({interval:.4f}s, physics_dt={dt:g})"
            )
        return interval, max(1, round(follow / dt)) * dt

    # ------------------------------------------------------------------
    # Outbound control messages
    # ------------------------------------------------------------------

    def _send_control(self, frame: Frame) -> None:
        assert self._control_push is not None
        if self._dead is not None:
            raise _PlannerDiedError(self._dead)
        try:
            self._control_push.send_frame(encode_frame(frame))
        except BridgeError as exc:
            self._mark_dead(str(exc))
            raise _PlannerDiedError(str(exc)) from exc

    @property
    def is_driving(self) -> bool:
        return self._driving

    @property
    def episode_active(self) -> bool:
        return self._episode_active

    def set_episode_active(self, active: bool) -> None:
        self._episode_active = bool(active)
        if not self._episode_active:
            self._pending_phase_reset = None

    def current_pose_2d(self) -> tuple[float, float, float] | None:
        return self._current_pose_for_plan()

    def stage_phase_reset(
        self,
        episode_id: str,
        initial_state: dict | None = None,
    ) -> None:
        """Stage an in-episode phase transition so Reset and replan run atomically on the next planner tick."""
        self._pending_phase_reset = (episode_id, initial_state)

    def inject_observation(self, key: str, msg: object) -> None:
        if self._obs_manager is not None:
            self._obs_manager.inject(key, msg)

    async def await_global_planner_ready(self, timeout_s: float = 30.0) -> None:
        if self._plan_client is None:
            return
        deadline = self.event_loop.time() + timeout_s
        costmap = self._obs_manager.collector("costmap") if self._obs_manager is not None else None
        while self.event_loop.time() < deadline:
            server_ready = self._plan_client.client.server_is_ready()
            costmap_ready = costmap is None or not costmap.stale
            if server_ready and costmap_ready:
                return
            await asyncio.sleep(_GLOBAL_PLAN_READY_POLL_S)
        self.get_logger().warning("global planner or costmap not ready before timeout; proceeding")

    async def request_cancel(self) -> None:
        """Send Cancel and await CancelAck."""
        self._driving = False
        self._pending_phase_reset = None
        self._plan_due = False
        self._stop_execution()
        self._send_control(Cancel())
        frame = await self._drain_until(CancelAck)
        if not isinstance(frame, CancelAck):
            raise ProtocolError(f"expected cancel_ack, got {frame!r}")

    async def request_reset(
        self,
        episode_id: str,
        initial_state: dict | None = None,
    ) -> None:
        """Send Reset and await ResetAck; warn if round-trip exceeds one sim step."""
        t_before = self.sim_time
        self._pending_phase_reset = None
        self._stop_execution()
        if self._obs_manager is not None:
            self._obs_manager.reset()
        self._seed_goal_pose(initial_state, t_before)
        self._send_control(Reset(episode_id=episode_id, initial_state=initial_state))
        frame = await self._drain_until(ResetAck)
        if not isinstance(frame, ResetAck):
            raise ProtocolError(f"expected reset_ack, got {frame!r}")
        self._signal = ""
        self._plan_due = self._plan_client is not None and self._active_goal_pose is not None
        self._ticks_since_plan = 0
        self._driving = True
        self._episode_active = True
        self._trigger_reanchor()
        await asyncio.sleep(0)
        t_after = self.sim_time
        step_s = self._interval
        elapsed = (t_after - t_before).to_seconds()
        if elapsed > step_s:
            self.get_logger().warning(f"reset round-trip {elapsed:.3f}s > one sim step {step_s:.3f}s")

    def _trigger_reanchor(self) -> None:
        if self._active_rate_done is None or self._active_rate_queue is None:
            return
        self._reanchor_requested = True
        self._skip_initial_rate_tick = True
        self._active_rate_done.set()
        self._active_rate_queue.put_nowait(0.0)

    async def _apply_in_episode_phase_reset(
        self,
        episode_id: str,
        initial_state: dict | None,
        t: Time,
    ) -> None:
        self._execution = None
        if self._obs_manager is not None:
            self._obs_manager.invalidate(self._global_plan_key)
        self._seed_goal_pose(initial_state, t)
        self._send_control(Reset(episode_id=episode_id, initial_state=initial_state))
        frame = await self._drain_until(ResetAck)
        if not isinstance(frame, ResetAck):
            raise ProtocolError(f"expected reset_ack, got {frame!r}")
        self._signal = ""
        self._plan_due = self._plan_client is not None and self._active_goal_pose is not None
        self._ticks_since_plan = 0
        self._driving = True
        self._episode_active = True

    def _seed_goal_pose(self, initial_state: dict | None, t: Time) -> None:
        goal_dict = (initial_state or {}).get("goal_pose")
        if not isinstance(goal_dict, dict) or "x" not in goal_dict or "y" not in goal_dict:
            self._active_goal_pose = None
            return
        yaw = float(goal_dict.get("theta", 0.0))
        msg = geometry_msgs.msg.PoseStamped()
        msg.header.frame_id = self._target_frame
        msg.header.stamp = t.to_msg()
        msg.pose.position.x = float(goal_dict["x"])
        msg.pose.position.y = float(goal_dict["y"])
        msg.pose.orientation.z = math.sin(yaw * 0.5)
        msg.pose.orientation.w = math.cos(yaw * 0.5)
        self._active_goal_pose = msg
        if self._obs_manager is not None:
            self._obs_manager.inject("goal_pose", msg)

    async def _await_tick_observations(self, t: Time) -> None:
        if self._obs_manager is None:
            return
        t_ns = t.to_nanoseconds()
        if t_ns <= 0:
            return
        from arena_planners.observations.data_sources.tf import RobotPoseTFGenerator  # noqa: PLC0415

        odom = self._obs_manager.collector("robot_state")
        tf_gen = self._obs_manager.generator("robot_pose_from_tf") or self._obs_manager.generator("robot_pose")
        tf_pose = tf_gen if isinstance(tf_gen, RobotPoseTFGenerator) else None
        rclpy_t = t.to_rclpy()

        def _ready() -> bool:
            if odom is not None:
                step_ns = self._physics_dt_ns or odom.msg_step_ns or 0
                max_age_ns = max(_OBS_STAMP_EPS_NS, step_ns - _OBS_STAMP_EPS_NS)
                if odom.stale or odom.msg_stamp_ns is None or odom.msg_stamp_ns < (t_ns - max_age_ns):
                    return False
                return True
            if tf_pose is not None and tf_pose.ready and not tf_pose.has_transform_at(rclpy_t):
                return False
            return True

        if _ready():
            return
        if odom is not None:
            await odom.wait_until(_ready, _OBS_SYNC_WAIT_S)
            return
        deadline = self.event_loop.time() + _OBS_SYNC_WAIT_S
        while not _ready() and self.event_loop.time() < deadline:
            await asyncio.sleep(0.0005)

    def _current_pose_for_plan(self) -> tuple[float, float, float] | None:
        if self._obs_manager is None:
            return None
        tf_gen = self._obs_manager.generator("robot_pose_from_tf") or self._obs_manager.generator("robot_pose")
        if tf_gen is not None:
            pose = tf_gen.get_observation({})
            if pose is not None and len(pose) >= 3:
                return float(pose[0]), float(pose[1]), float(pose[2])
        odom = self._obs_manager.collector("robot_state")
        if odom is not None:
            state = odom.get_observation()
            if state is not None and len(state) >= 5:
                return float(state[0]), float(state[1]), float(state[4])
        return None

    async def _maybe_replan(self, t: Time) -> None:
        if self._plan_client is None or self._active_goal_pose is None or self._obs_manager is None:
            return
        if not self._plan_due and self._ticks_since_plan < self._replan_every_ticks:
            self._ticks_since_plan += 1
            return

        from action_msgs.msg import GoalStatus  # noqa: PLC0415
        from nav2_msgs.action import ComputePathToPose  # noqa: PLC0415

        goal_req = ComputePathToPose.Goal()
        goal_pose = geometry_msgs.msg.PoseStamped()
        goal_pose.header.frame_id = self._active_goal_pose.header.frame_id
        goal_pose.header.stamp = t.to_msg()
        goal_pose.pose = self._active_goal_pose.pose
        goal_req.goal = goal_pose
        if self._planner_id:
            goal_req.planner_id = self._planner_id

        pose_2d = self._current_pose_for_plan()
        if pose_2d is not None:
            rx, ry, ryaw = pose_2d
            start_pose = geometry_msgs.msg.PoseStamped()
            start_pose.header.frame_id = self._target_frame
            start_pose.header.stamp = t.to_msg()
            start_pose.pose.position.x = rx
            start_pose.pose.position.y = ry
            start_pose.pose.orientation.z = math.sin(ryaw * 0.5)
            start_pose.pose.orientation.w = math.cos(ryaw * 0.5)
            goal_req.start = start_pose
            goal_req.use_start = True
        else:
            goal_req.use_start = False

        wrapped = await self._plan_client.send_and_await(goal_req)
        if wrapped is not None and wrapped.status == GoalStatus.STATUS_SUCCEEDED:
            self._obs_manager.inject(self._global_plan_key, wrapped.result.path)
            self._plan_due = False
            self._ticks_since_plan = 1
        else:
            status = getattr(wrapped, "status", None)
            self.get_logger().warning(f"synchronous compute_path_to_pose failed (status={status})")
            self._ticks_since_plan += 1

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _filter_wire_features(self, features: dict) -> dict:
        """Drop features that aren't msgpack-serializable (raw ROS messages)."""
        out: dict = {}
        for key, value in features.items():
            if value is None or isinstance(value, (bool, int, float, str, bytes, np.ndarray, list, tuple, dict)):
                out[key] = value
                continue
            if key not in self._dropped_features_logged:
                self._dropped_features_logged.add(key)
                self.get_logger().warning(
                    f"dropping non-serializable feature {key!r}: {type(value).__module__}.{type(value).__name__} "
                    "(only emitted on first occurrence per key)"
                )
        return out

    def _patience(self, what: str) -> _Patience:
        return _Patience(self.event_loop, self.get_logger(), what, self._deadline_s)

    async def _drain_until(self, target: type) -> Frame:
        """Wait for a frame of `target` type from the ack queue."""
        patience = self._patience(target.__name__)
        while True:
            try:
                frame = await asyncio.wait_for(self._ack_queue.get(), timeout=patience.slice_s())
            except TimeoutError:
                if self._dead is not None:
                    raise _PlannerDiedError(self._dead) from None
                patience.check()
                continue
            if isinstance(frame, target):
                return frame
            self.get_logger().warning(f"discarding unexpected frame while waiting for {target.__name__}: {frame!r}")

    @property
    def signal(self) -> str:
        """Latest signal the planner sent since the last reset, empty if none."""
        return self._signal

    def _publish_action(self, action: Action, features: dict) -> None:
        if action.signal:
            self._signal = action.signal
        if self._cmd_vel_pub is None:
            return
        if not self._driving:
            self._cmd_vel_pub.publish(geometry_msgs.msg.Twist())
            return
        if action.action_type == "discrete":
            self._start_move(action.command, float(action.amount), features)
            return
        if action.action_type in CHUNK_TYPES:
            self._start_chunk(action.action_type, action.chunk, features)
            return
        from arena_planners.bridge.projection import (  # noqa: PLC0415
            project_holonomic_to_diff_drive,
            unpack_differential_drive,
            unpack_omnidirectional,
        )

        msg = geometry_msgs.msg.Twist()
        if action.action_type == "differential_drive":
            try:
                v, omega = unpack_differential_drive(action.action)
            except ValueError as exc:
                self.get_logger().warning(str(exc))
                return
            msg.linear.x = v
            msg.angular.z = omega
        elif action.action_type == "omnidirectional":
            try:
                vx, vy, omega_in = unpack_omnidirectional(action.action)
            except ValueError as exc:
                self.get_logger().warning(str(exc))
                return
            robot_pose = features.get("robot_pose") if features else None
            if robot_pose is None or len(robot_pose) < 3:
                self.get_logger().warning("cannot apply omnidirectional action: robot_pose missing or malformed")
                return
            theta = float(robot_pose[2])
            if self._is_holonomic:
                cos_t = math.cos(theta)
                sin_t = math.sin(theta)
                msg.linear.x = vx * cos_t + vy * sin_t
                msg.linear.y = -vx * sin_t + vy * cos_t
                msg.angular.z = omega_in
            else:
                step_dt_s = 1.0 / float(self._rate.value)
                v, omega = project_holonomic_to_diff_drive(vx, vy, omega_in, theta, step_dt_s)
                msg.linear.x = v
                msg.angular.z = omega
        else:
            self.get_logger().warning(f"unknown action_type {action.action_type!r}")
            return
        self._clamp_to_limits(msg)
        self._cmd_vel_pub.publish(msg)

    def _start_move(self, command: str, amount: float, features: dict) -> None:
        """Begin `command` and drive its first tick, or hold still for an empty or unusable command."""
        pose = self._robot_pose(features)
        if command and pose is None:
            self.get_logger().warning(f"cannot start discrete {command!r}: robot_pose missing or malformed")
        elif command and pose is not None:
            t_s = self.sim_time.to_seconds()
            try:
                move = start_move(command, pose, t_s, self._primitives, self._move_limits, amount)
            except ValueError as exc:
                self.get_logger().warning(f"{exc}, holding still")
            else:
                self._execution = move
                self._advance_execution(features, t_s)
                return
        self._publish_twist(0.0, 0.0)

    def _start_chunk(self, kind: str, entries: list[list[float]], features: dict) -> None:
        """Begin a `kind` chunk and drive its first tick, or hold still for an empty or unusable chunk."""
        if len(entries):
            t_s = self.sim_time.to_seconds()
            try:
                chunk = start_chunk(
                    kind,
                    entries,
                    self._robot_pose(features),
                    t_s,
                    self._chunk_config,
                    self._chunk_limits,
                )
            except ValueError as exc:
                self.get_logger().warning(f"cannot start {kind} chunk: {exc}, holding still")
            else:
                self._execution = chunk
                self._advance_execution(features, t_s)
                return
        self._publish_twist(0.0, 0.0)

    def _advance_execution(self, features: dict, t_s: float) -> bool:
        """Publish this tick's twist for the move or chunk in progress, True while it continues."""
        execution = self._execution
        assert execution is not None
        pose = self._robot_pose(features)
        if isinstance(execution, Move):
            step = step_move(execution, pose, t_s)
            what = f"discrete {execution.command!r}"
        else:
            step = step_chunk(execution, pose, t_s)
            what = f"{execution.kind} chunk"
        if step.timed_out:
            self.get_logger().warning(f"{what} timed out at sim t={t_s:.2f}s, ending it where the robot stands")
        if step.done:
            self._execution = None
        keeps_last_twist = step.done and not step.timed_out and not isinstance(execution, Move)
        if not keeps_last_twist:
            self._publish_twist(step.v, step.omega)
        return not step.done

    def _stop_execution(self) -> None:
        """Drop the move or chunk in progress and stop the robot."""
        self._execution = None
        self._publish_twist(0.0, 0.0)

    def _publish_twist(self, v: float, omega: float) -> None:
        if self._cmd_vel_pub is None:
            return
        msg = geometry_msgs.msg.Twist()
        msg.linear.x = v
        msg.angular.z = omega
        self._clamp_to_limits(msg)
        self._cmd_vel_pub.publish(msg)

    @staticmethod
    def _robot_pose(features: dict) -> typing.Sequence[float] | None:
        pose = features.get("robot_pose") if features else None
        return pose if pose is not None and len(pose) >= 3 else None

    def _clamp_to_limits(self, msg: geometry_msgs.msg.Twist) -> None:
        """Scale the whole twist into the velocity envelope; one factor, so curvature is preserved."""
        if not self._velocity_limits:
            return

        def _scale(value: float, key: str) -> float:
            lo, hi = self._velocity_limits.get(key, (-math.inf, math.inf))
            if value > hi > 0.0:
                return hi / value
            if value < lo < 0.0:
                return lo / value
            return 1.0

        scale = min(
            _scale(msg.linear.x, "linear"),
            _scale(msg.linear.y, "lateral"),
            _scale(msg.angular.z, "angular"),
        )
        msg.linear.x *= scale
        msg.linear.y *= scale
        msg.angular.z *= scale
