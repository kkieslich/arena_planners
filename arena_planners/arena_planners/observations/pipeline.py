"""KISS observation pipeline: YAML-declared collectors + (optional) TF generator -> dict.

Each planner ships a YAML naming its sources by ROS message type or by built-in
generator name (currently just RobotPoseTFGenerator). The pipeline subscribes,
preprocesses, and on collect() returns the latest value per source. reset()
marks every collector stale.

Future sensor combination plugs in here as additional Generator subclasses (which
already exist via the Generator base class in data_sources.base).
"""

from __future__ import annotations

import time
from typing import Any

from arena_rclpy_mixins import Namespace
from rclpy.node import Node
from rclpy.qos import QoSProfile

from .data_sources.base import Collector, DataSource, Generator
from .data_sources.collectors import (
    ArenaPedestrianCollector,
    CompressedImageCollector,
    ImageCollector,
    LaserScanCollector,
    OccupancyGridCollector,
    OdometryCollector,
    PathCollector,
    PoseStampedCollector,
    TwistCollector,
)
from .data_sources.subgoal import SubgoalGenerator
from .data_sources.tf import RobotPoseTFGenerator

_TYPE_REGISTRY: dict[str, type[DataSource]] = {
    "sensor_msgs/LaserScan": LaserScanCollector,
    "sensor_msgs/Image": ImageCollector,
    "sensor_msgs/CompressedImage": CompressedImageCollector,
    "nav_msgs/Odometry": OdometryCollector,
    "nav_msgs/Path": PathCollector,
    "nav_msgs/OccupancyGrid": OccupancyGridCollector,
    "geometry_msgs/PoseStamped": PoseStampedCollector,
    "geometry_msgs/Twist": TwistCollector,
    "arena_people_msgs/Pedestrians": ArenaPedestrianCollector,
    "RobotPoseTFGenerator": RobotPoseTFGenerator,
    "SubgoalGenerator": SubgoalGenerator,
}


class Pipeline:
    def __init__(self, node: Node, ns: str | Namespace = "", simulation_ns: str | Namespace = "") -> None:
        self._node = node
        self._ns = Namespace(ns)
        # Env-level topics (arena_peds) resolve at the simulation namespace, which the edge node's
        # own namespace nests too deep to derive by dirname, so the caller passes it explicitly.
        self._sim_ns = Namespace(simulation_ns) if simulation_ns else self._ns.simulation_ns
        self._collectors: dict[str, Collector] = {}
        self._generators: dict[str, Generator] = {}
        self._injected_sources: set[int] = set()
        self._sub_handles: list = []
        self.generator_seconds: dict[str, float] = {}

    def add(self, name: str, source: DataSource, qos: QoSProfile | int | None = None) -> None:
        if isinstance(source, Collector):
            self._collectors[name] = source
            base_ns = self._sim_ns if source.simulation_scoped else self._ns
            topic = source.topic if source.topic.startswith("/") or not self._ns else str(base_ns(source.topic))
            qos_value = qos if qos is not None else 10

            def _on_topic_msg(msg: Any, _source: Collector = source) -> None:
                if id(_source) in self._injected_sources:
                    return
                _source.update(msg)

            self._sub_handles.append(
                self._node.create_subscription(source.message_type, topic, _on_topic_msg, qos_value)
            )
        elif isinstance(source, Generator):
            self._generators[name] = source
        else:
            raise TypeError(f"unsupported data source type {type(source).__name__}")

    def alias(self, alias: str, target: str) -> None:
        if target in self._collectors:
            self._collectors[alias] = self._collectors[target]
        elif target in self._generators:
            self._generators[alias] = self._generators[target]
        else:
            raise KeyError(f"alias {alias!r} -> unknown target {target!r}")

    def collect(self) -> dict[str, Any]:
        out: dict[str, Any] = {name: c.get_observation() for name, c in self._collectors.items()}
        computed: dict[int, Any] = {}
        for name, gen in self._generators.items():
            if id(gen) not in computed:
                start = time.perf_counter()
                computed[id(gen)] = gen.get_observation(out)
                self.generator_seconds[name] = self.generator_seconds.get(name, 0.0) + time.perf_counter() - start
            out[name] = computed[id(gen)]
        return out

    def reset(self) -> None:
        for collector in {id(c): c for c in self._collectors.values()}.values():
            if collector.persist_across_reset and not collector.stale:
                continue
            collector.stale = True
        for generator in {id(g): g for g in self._generators.values()}.values():
            generator.reset()

    def collector(self, name: str) -> Collector | None:
        return self._collectors.get(name)

    def generator(self, name: str) -> Generator | None:
        return self._generators.get(name)

    def inject(self, name: str, msg: Any) -> bool:
        collector = self._collectors.get(name)
        if collector is None:
            return False
        self._injected_sources.add(id(collector))
        collector.update(msg)
        return True

    def invalidate(self, name: str) -> None:
        collector = self._collectors.get(name)
        if collector is not None:
            collector.stale = True

    def shutdown(self) -> None:
        for sub in self._sub_handles:
            self._node.destroy_subscription(sub)
        self._sub_handles.clear()
        self._injected_sources.clear()

    @classmethod
    def from_config(
        cls,
        config: dict[str, Any],
        node: Node,
        ns: str | Namespace = "",
        source_frame: str = "",
        target_frame: str = "map",
        simulation_ns: str | Namespace = "",
    ) -> Pipeline:
        """Build a pipeline from a YAML-shaped dict.

        Shape:
            aliases: {alias_name: source_name, ...}
            datasources:
              <name>:
                type: <ros_msg_type_string or generator_class_name>
                params:
                  topic: <topic_name>       # for collectors
                  sensor: <SensorType>      # instead of topic; the robot adapter binds it
                  ...                       # generator-specific kwargs
        """
        p = cls(node, ns=ns, simulation_ns=simulation_ns)
        aliases = config.get("aliases", {}) or {}

        for name, ds_config in (config.get("datasources") or {}).items():
            type_str = ds_config["type"]
            params = dict(ds_config.get("params") or {})
            cls_ = _TYPE_REGISTRY.get(type_str)
            if cls_ is None:
                raise KeyError(f"unknown observation type {type_str!r}; registered: {sorted(_TYPE_REGISTRY)}")

            if issubclass(cls_, Collector):
                if "sensor" in params:
                    raise KeyError(
                        f"datasource {name!r} declares sensor {params['sensor']!r}; "
                        "only the robot adapter can bind that to a topic"
                    )
                topic = params.pop("topic", name)
                source = cls_(name, topic=topic, **params)
            else:
                source = cls_(
                    name,
                    node=node,
                    source_frame=source_frame,
                    target_frame=target_frame,
                    **params,
                )
            p.add(name, source)

        for alias, target in aliases.items():
            p.alias(alias, target)

        odom_col = next((c for c in p._collectors.values() if isinstance(c, OdometryCollector)), None)
        if odom_col is not None:
            for gen in p._generators.values():
                if isinstance(gen, RobotPoseTFGenerator):
                    gen.bind_odom_collector(odom_col)

        return p
