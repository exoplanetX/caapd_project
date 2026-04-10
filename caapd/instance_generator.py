from __future__ import annotations

import json
import os
import random
from typing import Any, Dict, List

import networkx as nx

from .data_structures import Arc, Instance, Request



def _grid_nodes(rows: int, cols: int, layers: int) -> List[str]:
    return [f"L{l}_R{r}_C{c}" for l in range(layers) for r in range(rows) for c in range(cols)]



def _grid_arcs(rows: int, cols: int, layers: int, cell_length_m: float, travel_time: int, capacity: int) -> List[Arc]:
    arcs: List[Arc] = []
    for l in range(layers):
        for r in range(rows):
            for c in range(cols):
                u = f"L{l}_R{r}_C{c}"
                # Directed horizontal corridor (eastbound)
                if c + 1 < cols:
                    v = f"L{l}_R{r}_C{c+1}"
                    arcs.append(Arc(u, v, travel_time, capacity, cell_length_m, l))
                # Directed vertical corridor alternating by row for sparsity
                if r + 1 < rows and (c + l) % 2 == 0:
                    v = f"L{l}_R{r+1}_C{c}"
                    arcs.append(Arc(u, v, travel_time, capacity, cell_length_m, l))
                # Layer switch (upward only at subset of nodes)
                if l + 1 < layers and (r + c) % 3 == 0:
                    v = f"L{l+1}_R{r}_C{c}"
                    arcs.append(Arc(u, v, 1, capacity, 0.0, l))
    return arcs



def _corridor_nodes(num_corridors: int, corridor_length: int, layers: int) -> List[str]:
    return [f"L{l}_K{k}_P{p}" for l in range(layers) for k in range(num_corridors) for p in range(corridor_length)]



def _corridor_arcs(num_corridors: int, corridor_length: int, layers: int, cell_length_m: float, travel_time: int, capacity: int) -> List[Arc]:
    arcs: List[Arc] = []
    for l in range(layers):
        for k in range(num_corridors):
            for p in range(corridor_length - 1):
                u = f"L{l}_K{k}_P{p}"
                v = f"L{l}_K{k}_P{p+1}"
                arcs.append(Arc(u, v, travel_time, capacity, cell_length_m, l))
            # corridor cross-links at middle points
            if k + 1 < num_corridors:
                mid = corridor_length // 2
                u = f"L{l}_K{k}_P{mid}"
                v = f"L{l}_K{k+1}_P{mid}"
                arcs.append(Arc(u, v, 1, capacity, 100.0, l))
        for k in range(num_corridors):
            for p in range(0, corridor_length, max(2, corridor_length // 3)):
                if l + 1 < layers:
                    arcs.append(Arc(f"L{l}_K{k}_P{p}", f"L{l+1}_K{k}_P{p}", 1, capacity, 0.0, l))
    return arcs



def _build_graph(nodes: List[str], arcs: List[Arc]) -> nx.DiGraph:
    g = nx.DiGraph()
    g.add_nodes_from(nodes)
    for a in arcs:
        g.add_edge(a.tail, a.head, travel_time=a.travel_time)
    return g



def _sample_requests(nodes: List[str], arcs: List[Arc], cfg: Dict[str, Any], num_requests: int, rng: random.Random) -> List[Request]:
    """Generate only requests that are directionally reachable and minimally feasible.

    The network is directed, so random origin/destination sampling can easily produce
    impossible requests. This routine filters candidates by checking:
    1) destination is reachable from origin in the directed graph,
    2) the shortest travel time fits the request deadline window,
    3) the shortest-path minimum energy fits within the sampled battery budget.
    """
    requests: List[Request] = []
    g = _build_graph(nodes, arcs)

    payload_low, payload_high = cfg["payload_kg"]
    batt_low, batt_high = cfg["battery_budget_min"]
    rel_low, rel_high = cfg["release_time"]
    slack_low, slack_high = cfg["latest_arrival_slack"]

    p_empty = cfg["P_empty"]
    beta = cfg["beta"]

    attempts = 0
    max_attempts = max(1000, num_requests * 200)

    while len(requests) < num_requests and attempts < max_attempts:
        attempts += 1
        origin = rng.choice(nodes)

        # For directed networks, only sample destinations that are reachable from origin.
        reachable = [n for n in nx.descendants(g, origin) if n != origin]
        if not reachable:
            continue

        destination = rng.choice(reachable)

        try:
            shortest_path = nx.shortest_path(g, origin, destination, weight="travel_time")
            shortest_tt = sum(g[u][v]["travel_time"] for u, v in zip(shortest_path[:-1], shortest_path[1:]))
        except nx.NetworkXNoPath:
            continue

        release = rng.randint(rel_low, rel_high)
        slack = rng.randint(slack_low, slack_high)
        latest = min(cfg["time_horizon"], release + max(slack, shortest_tt))

        # Ensure the request has at least enough time to traverse the shortest path.
        if latest - release < shortest_tt:
            continue

        payload = round(rng.uniform(payload_low, payload_high), 3)
        power = p_empty + beta * payload
        min_energy = round(power * shortest_tt, 3)

        # Ensure the sampled battery is enough for the shortest feasible path.
        lower_batt = max(batt_low, min_energy + 0.5)
        if lower_batt > batt_high:
            continue

        battery = round(rng.uniform(lower_batt, batt_high), 3)
        revenue = round(rng.uniform(10.0, 30.0), 3)

        requests.append(
            Request(
                request_id=f"req_{len(requests)}",
                origin=origin,
                destination=destination,
                release_time=release,
                latest_arrival=latest,
                payload_kg=payload,
                battery_budget=battery,
                revenue=revenue,
            )
        )

    if len(requests) < num_requests:
        raise ValueError(
            f"Could only generate {len(requests)} feasible requests out of {num_requests}. "
            f"Consider increasing time_horizon, latest_arrival_slack, or battery_budget_min."
        )

    return requests



def generate_instance(cfg: Dict[str, Any], replication_seed: int | None = None) -> Instance:
    seed = cfg["seed"] if replication_seed is None else replication_seed
    rng = random.Random(seed)
    cell_length = cfg["cell_length_m"]
    travel_time = max(1, round(cell_length / cfg["drone_speed_m_per_min"]))
    capacity = cfg["arc_capacity"]
    if cfg["track"] == "grid":
        nodes = _grid_nodes(cfg["rows"], cfg["cols"], cfg["layers"])
        arcs = _grid_arcs(cfg["rows"], cfg["cols"], cfg["layers"], cell_length, travel_time, capacity)
    elif cfg["track"] == "corridor":
        nodes = _corridor_nodes(cfg["num_corridors"], cfg["corridor_length"], cfg["layers"])
        arcs = _corridor_arcs(cfg["num_corridors"], cfg["corridor_length"], cfg["layers"], cell_length, travel_time, capacity)
    else:
        raise ValueError(f"Unknown track: {cfg['track']}")

    requests = _sample_requests(nodes, arcs, cfg, cfg["num_requests"], rng)
    params = {
        "cost_time": cfg["cost_time"],
        "cost_energy": cfg["cost_energy"],
        "cost_tardiness": cfg["cost_tardiness"],
        "P_empty": cfg["P_empty"],
        "beta": cfg["beta"],
        "online_arrival_rate": cfg.get("online_arrival_rate", 0.25),
        "online_threshold": cfg.get("online_threshold", 0.0),
        "num_online_requests": cfg.get("num_online_requests", 0),
    }
    return Instance(
        name=f"{cfg['name']}_seed{seed}",
        track=cfg["track"],
        seed=seed,
        nodes=nodes,
        arcs=arcs,
        requests=requests,
        time_horizon=cfg["time_horizon"],
        time_step_minutes=cfg["time_step_minutes"],
        ground_holding_only=cfg["ground_holding_only"],
        params=params,
    )



def save_instance(instance: Instance, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(instance.to_dict(), f, ensure_ascii=False, indent=2)



def load_instance(path: str) -> Instance:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    arcs = [Arc(**a) for a in data["arcs"]]
    requests = [Request(**r) for r in data["requests"]]
    return Instance(
        name=data["name"],
        track=data["track"],
        seed=data["seed"],
        nodes=data["nodes"],
        arcs=arcs,
        requests=requests,
        time_horizon=data["time_horizon"],
        time_step_minutes=data["time_step_minutes"],
        ground_holding_only=data["ground_holding_only"],
        params=data["params"],
    )
