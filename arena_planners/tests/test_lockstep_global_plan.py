"""Unit and ROS integration tests for lockstep-deterministic global planning in arena_planners."""

from __future__ import annotations

import asyncio
import pathlib
import sys
from unittest.mock import MagicMock

import geometry_msgs.msg
import nav_msgs.msg
import numpy as np
import pytest
import rclpy
import rclpy.action
import rclpy.executors
import rclpy.parameter
import rosgraph_msgs.msg
from nav2_msgs.action import ComputePathToPose

from arena_planners.bridge.edge_node import PlannerEdgeNode
from arena_planners.observations.data_sources.collectors import (
    OccupancyGridCollector,
    PathCollector,
    PoseStampedCollector,
)
from arena_planners.observations.data_sources.subgoal import SubgoalGenerator
from arena_planners.observations.data_sources.tf import RobotPoseTFGenerator
from arena_planners.observations.pipeline import Pipeline

_FIXTURE_PLANNER = str(pathlib.Path(__file__).parent / "fixtures" / "toy_planner" / "planner.py")


def test_subgoal_generator_requires_plan_by_default() -> None:
    gen = SubgoalGenerator("subgoal", lookahead=2.0)
    robot_pose = np.array([1.0, 2.0, 0.5], dtype=np.float32)
    goal_pose = np.array([10.0, 2.0, 0.0], dtype=np.float32)

    out_none = gen.get_observation(
        {
            "global_plan": None,
            "robot_pose_from_tf": robot_pose,
            "goal_pose": goal_pose,
            "costmap": None,
        }
    )
    assert out_none is not None
    np.testing.assert_allclose(out_none, robot_pose)

    gen_fallback = SubgoalGenerator("subgoal_fb", lookahead=2.0, require_plan=False)
    out_fb = gen_fallback.get_observation(
        {
            "global_plan": np.empty((0, 3), dtype=np.float32),
            "robot_pose_from_tf": robot_pose,
            "goal_pose": goal_pose,
            "costmap": None,
        }
    )
    assert out_fb is not None
    np.testing.assert_allclose(out_fb, goal_pose)


def test_occupancy_grid_collector_persists_across_pipeline_reset() -> None:
    node = MagicMock()
    node.create_subscription.return_value = MagicMock()

    pipeline = Pipeline(node)
    costmap = OccupancyGridCollector("costmap", topic="global_costmap/costmap")
    plan = PathCollector("global_plan", topic="plan")
    goal = PoseStampedCollector("goal_pose", topic="goal_pose")
    pipeline.add("costmap", costmap)
    pipeline.add("global_plan", plan)
    pipeline.add("goal_pose", goal)

    grid_msg = nav_msgs.msg.OccupancyGrid()
    grid_msg.info.width = 4
    grid_msg.info.height = 4
    grid_msg.info.resolution = 0.5
    grid_msg.data = [0] * 16
    costmap.update(grid_msg)

    path_msg = nav_msgs.msg.Path()
    ps = geometry_msgs.msg.PoseStamped()
    ps.pose.position.x = 3.0
    ps.pose.orientation.w = 1.0
    path_msg.poses.append(ps)
    pipeline.inject("global_plan", path_msg)

    assert not costmap.stale
    assert not plan.stale

    pipeline.reset()
    assert not costmap.stale
    assert plan.stale

    pipeline.inject("global_plan", path_msg)
    assert not plan.stale
    pipeline.invalidate("global_plan")
    assert plan.stale


def test_robot_pose_tf_generator_prefers_sim_time_stamp() -> None:
    if not rclpy.ok():
        rclpy.init()
    node = rclpy.create_node(
        "test_tf_sim_stamp",
        parameter_overrides=[rclpy.parameter.Parameter("use_sim_time", value=True)],
    )
    try:
        gen = RobotPoseTFGenerator(
            "robot_pose_from_tf",
            node=node,
            source_frame="base_link",
            target_frame="map",
        )
        t1 = geometry_msgs.msg.TransformStamped()
        t1.header.frame_id = "map"
        t1.child_frame_id = "base_link"
        t1.header.stamp.sec = 10
        t1.header.stamp.nanosec = 0
        t1.transform.translation.x = 1.25
        t1.transform.rotation.w = 1.0

        t2 = geometry_msgs.msg.TransformStamped()
        t2.header.frame_id = "map"
        t2.child_frame_id = "base_link"
        t2.header.stamp.sec = 11
        t2.header.stamp.nanosec = 0
        t2.transform.translation.x = 9.75
        t2.transform.rotation.w = 1.0

        gen._tf_buffer.set_transform(t1, "test")
        gen._tf_buffer.set_transform(t2, "test")
        node.get_clock().set_ros_time_override(rclpy.time.Time(seconds=10, nanoseconds=0))

        pose = gen.get_observation({})
        assert pose is not None
        assert float(pose[0]) == pytest.approx(1.25)
    finally:
        node.destroy_node()


def test_planner_edge_node_synchronous_plan_barrier_and_staged_phase_reset() -> None:
    if not rclpy.ok():
        rclpy.init()

    async def _scenario() -> None:
        executor = rclpy.executors.MultiThreadedExecutor(num_threads=2)
        server_node = rclpy.create_node("mock_planner_server")
        clock_pub = server_node.create_publisher(rosgraph_msgs.msg.Clock, "/clock", 10)
        odom_pub = server_node.create_publisher(nav_msgs.msg.Odometry, "/test_robot/odom", 10)

        plan_requests: list[tuple[float, float, bool, float, float]] = []

        def _execute_cb(
            goal_handle: rclpy.action.server.ServerGoalHandle,
        ) -> ComputePathToPose.Result:
            req: ComputePathToPose.Goal = goal_handle.request
            plan_requests.append(
                (
                    req.goal.pose.position.x,
                    req.goal.pose.position.y,
                    bool(req.use_start),
                    req.start.pose.position.x,
                    req.start.pose.position.y,
                )
            )
            goal_handle.succeed()
            res = ComputePathToPose.Result()
            p0 = geometry_msgs.msg.PoseStamped()
            p0.pose.position.x = req.start.pose.position.x if req.use_start else 0.0
            p0.pose.position.y = req.start.pose.position.y if req.use_start else 0.0
            p0.pose.orientation.w = 1.0
            p1 = geometry_msgs.msg.PoseStamped()
            p1.pose.position.x = req.goal.pose.position.x
            p1.pose.position.y = req.goal.pose.position.y
            p1.pose.orientation.w = 1.0
            res.path.poses = [p0, p1]
            return res

        action_server = rclpy.action.ActionServer(
            server_node,
            ComputePathToPose,
            "/test_robot/compute_path_to_pose",
            _execute_cb,
        )

        manifest = {
            "action_type": "differential_drive",
            "observations": {
                "datasources": {
                    "robot_state": {
                        "type": "nav_msgs/Odometry",
                        "params": {"topic": "odom"},
                    },
                    "goal_pose": {
                        "type": "geometry_msgs/PoseStamped",
                        "params": {"topic": "goal_pose"},
                    },
                    "global_plan": {
                        "type": "nav_msgs/Path",
                        "params": {"topic": "plan"},
                    },
                }
            },
        }
        edge = PlannerEdgeNode(
            node_name="test_edge",
            manifest=manifest,
            planner_command=[sys.executable, _FIXTURE_PLANNER],
            cmd_vel_topic="cmd_vel",
            namespace="/test_robot",
            global_plan_action="compute_path_to_pose",
            replan_period_s=0.3,
            parameter_overrides=[
                rclpy.parameter.Parameter("use_sim_time", value=True),
                rclpy.parameter.Parameter("planner_rate_hz", value=10.0),
            ],
        )
        executor.add_node(server_node)
        executor.add_node(edge)

        import threading

        spin_stop = threading.Event()

        def _spin() -> None:
            while not spin_stop.is_set() and rclpy.ok():
                executor.spin_once(timeout_sec=0.01)

        spin_thread = threading.Thread(target=_spin, daemon=True)
        spin_thread.start()

        cmds: list[geometry_msgs.msg.Twist] = []
        server_node.create_subscription(geometry_msgs.msg.Twist, "/test_robot/cmd_vel", cmds.append, 10)

        def _publish_sim_step(sec_f: float, rx: float) -> None:
            sec = int(sec_f)
            nsec = round((sec_f - sec) * 1e9)
            odom = nav_msgs.msg.Odometry()
            odom.header.stamp.sec = sec
            odom.header.stamp.nanosec = nsec
            odom.pose.pose.position.x = rx
            odom.pose.pose.orientation.w = 1.0
            odom_pub.publish(odom)
            clk = rosgraph_msgs.msg.Clock()
            clk.clock.sec = sec
            clk.clock.nanosec = nsec
            clock_pub.publish(clk)

        run_task: asyncio.Task | None = None
        pulses: list[tuple[int, int, int]] = []

        class _SpyBeat:
            async def acquire(self, _period_s: float) -> None:
                return None

            async def release(self) -> None:
                return None

            def pulse(self, stamp: object = None) -> None:
                sec = getattr(stamp, "sec", 0)
                nsec = getattr(stamp, "nanosec", 0)
                pulses.append((int(sec) * 1_000_000_000 + int(nsec), len(plan_requests), len(cmds)))

        try:
            await edge.setup()
            for _ in range(50):
                if odom_pub.get_subscription_count() > 0 and clock_pub.get_subscription_count() > 0:
                    break
                await asyncio.sleep(0.01)
            await edge.await_global_planner_ready(timeout_s=2.0)
            edge._beat = _SpyBeat()  # type: ignore[assignment]
            edge._interval = 0.1
            edge._replan_every_ticks = 3
            run_task = asyncio.create_task(edge.run_loop())
            for _ in range(50):
                _publish_sim_step(1.0, 0.5)
                if len(pulses) >= 1:
                    break
                await asyncio.sleep(0.01)
            assert len(pulses) >= 1

            await edge.request_reset("phase_1", {"goal_pose": {"x": 8.0, "y": 2.0, "theta": 0.0}})
            _publish_sim_step(1.0, 0.5)
            await asyncio.sleep(0.02)
            cmds.clear()
            pulses.clear()

            # Tick 1 at t=1.1 -> immediate plan for phase_1 from start x=0.5 before pulse
            _publish_sim_step(1.1, 0.5)
            for _ in range(50):
                if len(pulses) >= 1 and len(cmds) >= 1:
                    break
                await asyncio.sleep(0.01)
            assert len(cmds) == 1
            assert len(plan_requests) == 1
            assert pulses[0][1] == 1
            assert plan_requests[0] == pytest.approx((8.0, 2.0, True, 0.5, 0.0))
            assert edge._obs_manager is not None
            obs_after_t1 = edge._obs_manager.collect()
            assert obs_after_t1["global_plan"] is not None
            assert len(obs_after_t1["global_plan"]) == 2

            # Tick 2 at t=1.2 -> no replan yet (replan_every_ticks=3)
            _publish_sim_step(1.2, 0.6)
            for _ in range(50):
                if len(pulses) >= 2 and len(cmds) >= 2:
                    break
                await asyncio.sleep(0.01)
            assert len(plan_requests) == 1

            # Stage in-episode phase transition before Tick 3 -> atomic reset + replan on Tick 3
            edge.stage_phase_reset("phase_2", {"goal_pose": {"x": -4.0, "y": 5.0, "theta": 0.0}})
            _publish_sim_step(1.3, 0.7)
            for _ in range(50):
                if len(pulses) >= 3 and len(cmds) >= 3:
                    break
                await asyncio.sleep(0.01)
            assert len(plan_requests) == 2
            assert pulses[2][1] == 2
            assert plan_requests[1] == pytest.approx((-4.0, 5.0, True, 0.7, 0.0))
            obs_after_t3 = edge._obs_manager.collect()
            assert float(obs_after_t3["global_plan"][-1][0]) == pytest.approx(-4.0)
        finally:
            if run_task is not None:
                run_task.cancel()
                with pytest.raises((asyncio.CancelledError, Exception)):
                    await run_task
            await edge.teardown()
            spin_stop.set()
            spin_thread.join(timeout=2.0)
            action_server.destroy()
            executor.shutdown()
            edge.destroy_node()
            server_node.destroy_node()

    asyncio.run(_scenario())


def test_pipeline_inject_shields_source_from_async_topic_callbacks() -> None:
    callbacks: dict[str, object] = {}

    def _fake_create_sub(_msg_type: object, topic: str, cb: object, _qos: object) -> object:
        callbacks[topic] = cb
        return MagicMock()

    node = MagicMock()
    node.create_subscription.side_effect = _fake_create_sub

    pipeline = Pipeline(node)
    goal = PoseStampedCollector("goal_pose", topic="/robot/goal_pose")
    pipeline.add("goal_pose", goal)

    injected = geometry_msgs.msg.PoseStamped()
    injected.pose.position.x = 12.5
    injected.pose.position.y = -3.0
    injected.pose.orientation.w = 1.0
    assert pipeline.inject("goal_pose", injected)

    # Simulate an out-of-order DDS message arriving after synchronous injection
    stale_dds = geometry_msgs.msg.PoseStamped()
    stale_dds.pose.position.x = 99.0
    stale_dds.pose.position.y = 99.0
    stale_dds.pose.orientation.w = 1.0
    cb = callbacks["/robot/goal_pose"]
    assert callable(cb)
    cb(stale_dds)

    obs = pipeline.collect()["goal_pose"]
    assert obs is not None
    assert float(obs[0]) == pytest.approx(12.5)
    assert float(obs[1]) == pytest.approx(-3.0)


def test_vectorized_lookahead_clear_matches_scalar_is_clear() -> None:
    from arena_planners.geometry import lookahead_clear_on_path
    from arena_planners.observations.utils.costmap import CostmapGrid

    rng = np.random.default_rng(42)
    grid_data = (rng.integers(0, 100, size=(120, 160), dtype=np.int8)).copy()
    grid_data[40:45, 50:70] = 100
    costmap = CostmapGrid(data=grid_data, resolution=0.05, origin_x=-1.0, origin_y=-1.0)

    xs = np.linspace(0.0, 5.0, 200)
    ys = 0.8 * np.sin(xs) + 1.0
    path = np.column_stack([xs, ys])

    for rx, ry in [(0.2, 1.1), (1.4, 1.7), (2.3, 1.4), (3.8, 0.5)]:
        pose = np.array([rx, ry, 0.0], dtype=np.float32)
        fast = lookahead_clear_on_path(path, pose, 2.0, costmap.is_clear)
        scalar = lookahead_clear_on_path(path, pose, 2.0, lambda x, y: costmap.is_clear(x, y))
        assert fast == scalar
