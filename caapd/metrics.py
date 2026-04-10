from __future__ import annotations

from typing import Dict, List, Tuple
import math

from .data_structures import Instance, PathRecord



def shortest_straight_distance_ratio(path_distance: float, instance: Instance, path: PathRecord) -> float:
    if len(path.node_time_path) < 2:
        return 1.0
    # Proxy: use number of flying arcs as baseline lower bound.
    baseline = max(1, len([a for a in path.time_arcs if a[0] != a[1]]))
    return path_distance / baseline



def operational_metrics(paths: List[PathRecord]) -> Dict[str, float]:
    if not paths:
        return {
            "system_total_cost": 0.0,
            "avg_ground_holding": 0.0,
            "avg_utilization_proxy": 0.0,
        }
    total_cost = sum(p.total_cost for p in paths)
    holding_counts = [sum(1 for u, v, _ in p.time_arcs if u == v) for p in paths]
    total_time_arcs = sum(len(p.time_arcs) for p in paths)
    fly_arcs = sum(sum(1 for u, v, _ in p.time_arcs if u != v) for p in paths)
    return {
        "system_total_cost": total_cost,
        "avg_ground_holding": sum(holding_counts) / len(holding_counts),
        "avg_utilization_proxy": fly_arcs / max(1, total_time_arcs),
    }
