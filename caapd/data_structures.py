from __future__ import annotations

from dataclasses import dataclass, asdict, field
from typing import Dict, List, Tuple, Any

NodeId = str
ArcKey = Tuple[NodeId, NodeId]
TimeArcKey = Tuple[NodeId, NodeId, int]


@dataclass
class Request:
    request_id: str
    origin: NodeId
    destination: NodeId
    release_time: int
    latest_arrival: int
    payload_kg: float
    battery_budget: float
    revenue: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Arc:
    tail: NodeId
    head: NodeId
    travel_time: int
    capacity: int
    length_m: float
    layer: int = 0

    def key(self) -> ArcKey:
        return (self.tail, self.head)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Instance:
    name: str
    track: str
    seed: int
    nodes: List[NodeId]
    arcs: List[Arc]
    requests: List[Request]
    time_horizon: int
    time_step_minutes: int
    ground_holding_only: bool
    params: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "track": self.track,
            "seed": self.seed,
            "nodes": self.nodes,
            "arcs": [a.to_dict() for a in self.arcs],
            "requests": [r.to_dict() for r in self.requests],
            "time_horizon": self.time_horizon,
            "time_step_minutes": self.time_step_minutes,
            "ground_holding_only": self.ground_holding_only,
            "params": self.params,
        }


@dataclass
class PathRecord:
    request_id: str
    node_time_path: List[Tuple[NodeId, int]]
    time_arcs: List[TimeArcKey]
    physical_arcs: List[ArcKey]
    total_time: int
    total_energy: float
    total_cost: float
    reduced_cost: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
