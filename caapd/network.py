from __future__ import annotations

from typing import Dict, List, Tuple
import math
import networkx as nx

from .data_structures import Instance, Request, ArcKey, TimeArcKey


def payload_power(payload_kg: float, P_empty: float, beta: float) -> float:
    return P_empty + beta * payload_kg



def build_physical_graph(instance: Instance) -> nx.DiGraph:
    g = nx.DiGraph()
    for node in instance.nodes:
        g.add_node(node)
    for arc in instance.arcs:
        g.add_edge(
            arc.tail,
            arc.head,
            travel_time=arc.travel_time,
            capacity=arc.capacity,
            length_m=arc.length_m,
            layer=arc.layer,
        )
    return g



def compute_arc_energy(instance: Instance, req: Request, tail: str, head: str) -> float:
    params = instance.params
    g = build_physical_graph(instance)
    data = g[tail][head]
    power = payload_power(req.payload_kg, params["P_empty"], params["beta"])
    return power * data["travel_time"]



def compute_arc_cost(instance: Instance, req: Request, tail: str, head: str) -> float:
    params = instance.params
    g = build_physical_graph(instance)
    data = g[tail][head]
    energy = compute_arc_energy(instance, req, tail, head)
    return params["cost_time"] * data["travel_time"] + params["cost_energy"] * energy



def build_time_expanded_graph(instance: Instance, req: Request) -> nx.DiGraph:
    g_phys = build_physical_graph(instance)
    tg = nx.DiGraph()
    H = instance.time_horizon
    for node in instance.nodes:
        for t in range(H + 1):
            tg.add_node((node, t))

    for u, v, data in g_phys.edges(data=True):
        tau = int(data["travel_time"])
        for t in range(H + 1):
            t2 = t + tau
            if t < req.release_time:
                continue
            if t2 > H or t2 > req.latest_arrival:
                continue
            energy = compute_arc_energy(instance, req, u, v)
            cost = compute_arc_cost(instance, req, u, v)
            tg.add_edge((u, t), (v, t2), energy=energy, travel_time=tau, cost=cost, type="fly")

    if instance.ground_holding_only:
        for t in range(req.release_time, min(req.latest_arrival, H)):
            tg.add_edge((req.origin, t), (req.origin, t + 1), energy=0.0, travel_time=1, cost=0.0, type="hold")
    return tg



def request_shortest_path(instance: Instance, req: Request) -> Tuple[List[Tuple[str, int]], float, float]:
    """Feasible shortest path under time-expanded network, ignoring capacities."""
    tg = build_time_expanded_graph(instance, req)
    source_candidates = [(req.origin, t) for t in range(req.release_time, instance.time_horizon + 1)]
    target_candidates = [(req.destination, t) for t in range(req.release_time, req.latest_arrival + 1) if (req.destination, t) in tg]
    best_path = None
    best_cost = math.inf
    best_energy = math.inf
    for s in source_candidates:
        if s not in tg:
            continue
        for d in target_candidates:
            try:
                path = nx.shortest_path(tg, s, d, weight="cost")
                cost = nx.path_weight(tg, path, weight="cost")
                energy = sum(tg[u][v]["energy"] for u, v in zip(path[:-1], path[1:]))
                if energy <= req.battery_budget and cost < best_cost:
                    best_path, best_cost, best_energy = path, cost, energy
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                continue
    if best_path is None:
        raise ValueError(f"No feasible path for request {req.request_id}")
    return best_path, best_cost, best_energy



def node_time_to_time_arcs(path: List[Tuple[str, int]]) -> List[TimeArcKey]:
    return [(u[0], v[0], u[1]) for u, v in zip(path[:-1], path[1:])]
