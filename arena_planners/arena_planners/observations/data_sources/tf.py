"""TF-based pose generator. Only generator the bridge ships natively."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import rclpy
import rclpy.duration
import rclpy.node
import rclpy.time
import tf2_ros

from ..utils.pose import euler_from_quaternion, pose3d_to_pose2d
from ..utils.types import Pose2D, Pose2DType
from .base import Generator

if TYPE_CHECKING:
    from .collectors import OdometryCollector


class RobotPoseTFGenerator(Generator[Pose2D]):
    """Robot 2D pose (x, y, theta) from the TF tree."""

    requires: dict = {}

    def __init__(
        self,
        name: str,
        node: rclpy.node.Node | None = None,
        source_frame: str = "",
        target_frame: str = "map",
        odom_collector: OdometryCollector | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(name, **kwargs)
        if node is None:
            raise ValueError("RobotPoseTFGenerator requires a ROS 2 node.")
        if not source_frame:
            raise ValueError("RobotPoseTFGenerator requires a non-empty source_frame.")

        self._node = node
        self._source_frame = source_frame
        self._target_frame = target_frame
        self._odom_collector = odom_collector
        self._tf_buffer = tf2_ros.Buffer(node=node)
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, node)
        self._last_pose: Pose2D | None = None
        self._ready = False

    def bind_odom_collector(self, collector: OdometryCollector | None) -> None:
        self._odom_collector = collector

    def reset(self) -> None:
        self._last_pose = None

    @property
    def ready(self) -> bool:
        return self._ready

    def has_transform_at(self, stamp: rclpy.time.Time) -> bool:
        try:
            return bool(
                self._tf_buffer.can_transform(
                    self._target_frame,
                    self._source_frame,
                    stamp,
                    timeout=rclpy.duration.Duration(seconds=0.0),
                )
            )
        except (
            tf2_ros.LookupException,
            tf2_ros.ConnectivityException,
            tf2_ros.ExtrapolationException,
        ):
            return False

    def latest_transform_stamp_ns(self) -> int | None:
        try:
            tf_stamped = self._tf_buffer.lookup_transform(
                self._target_frame,
                self._source_frame,
                rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.0),
            )
            s = tf_stamped.header.stamp
            return int(s.sec) * 1_000_000_000 + int(s.nanosec)
        except (
            tf2_ros.LookupException,
            tf2_ros.ConnectivityException,
            tf2_ros.ExtrapolationException,
        ):
            return None

    def _query_stamp(self) -> tuple[rclpy.time.Time, rclpy.duration.Duration]:
        now = self._node.get_clock().now()
        if now.nanoseconds > 0 and self.has_transform_at(now):
            return now, rclpy.duration.Duration(seconds=0.0)
        return rclpy.time.Time(), rclpy.duration.Duration(seconds=0.1)

    def _pose_from_odom(self) -> Pose2D | None:
        if self._odom_collector is None:
            return None
        odom_msg = self._odom_collector.latest_msg
        if odom_msg is None:
            return None
        odom_frame = odom_msg.header.frame_id.lstrip("/")
        child_frame = odom_msg.child_frame_id.lstrip("/")
        src_clean = self._source_frame.lstrip("/")
        tgt_clean = self._target_frame.lstrip("/")
        if not odom_frame or (child_frame and child_frame != src_clean):
            return None
        op = pose3d_to_pose2d(odom_msg.pose.pose)
        if odom_frame == tgt_clean:
            self._ready = True
            return np.array((op.x, op.y, op.theta), dtype=Pose2DType)
        try:
            tf_stamped = self._tf_buffer.lookup_transform(
                self._target_frame,
                odom_frame,
                rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.0),
            )
            self._ready = True
            tr = tf_stamped.transform.translation
            rot = tf_stamped.transform.rotation
            _, _, dyaw = euler_from_quaternion([rot.x, rot.y, rot.z, rot.w])
            c = math.cos(dyaw)
            s = math.sin(dyaw)
            x = tr.x + c * op.x - s * op.y
            y = tr.y + s * op.x + c * op.y
            theta = math.atan2(math.sin(dyaw + op.theta), math.cos(dyaw + op.theta))
            return np.array((x, y, theta), dtype=Pose2DType)
        except (
            tf2_ros.LookupException,
            tf2_ros.ConnectivityException,
            tf2_ros.ExtrapolationException,
        ):
            return None

    def _generate(self, **kwargs: Any) -> Pose2D | None:
        odom_pose = self._pose_from_odom()
        if odom_pose is not None:
            self._last_pose = odom_pose
            return self._last_pose

        if not self._ready:
            try:
                self._tf_buffer.can_transform(
                    self._target_frame,
                    self._source_frame,
                    rclpy.time.Time(),
                    timeout=rclpy.duration.Duration(seconds=1.0),
                )
                self._ready = True
            except (
                tf2_ros.LookupException,
                tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException,
            ) as exc:
                self._node.get_logger().warn(
                    f"Waiting for transform {self._source_frame!r} -> {self._target_frame!r}: {exc}"
                )
                return self._last_pose

        try:
            stamp, timeout = self._query_stamp()
            tf_stamped = self._tf_buffer.lookup_transform(
                self._target_frame,
                self._source_frame,
                stamp,
                timeout=timeout,
            )
            t = tf_stamped.transform.translation
            r = tf_stamped.transform.rotation
            _, _, theta = euler_from_quaternion([r.x, r.y, r.z, r.w])
            self._last_pose = np.array((t.x, t.y, theta), dtype=Pose2DType)
        except (
            tf2_ros.LookupException,
            tf2_ros.ConnectivityException,
            tf2_ros.ExtrapolationException,
        ) as exc:
            self._node.get_logger().warn(
                f"Could not get transform {self._source_frame!r} -> {self._target_frame!r}: {exc}"
            )
        return self._last_pose
