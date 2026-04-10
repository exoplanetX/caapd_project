from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import heapq

from .data_structures import Instance, PathRecord, Request
from .network import build_time_expanded_graph, node_time_to_time_arcs


@dataclass(order=True)
class Label:
    priority: float
    node: Tuple[str, int]
    reduced_cost: float
    actual_cost: float
    energy: float
    prev: Optional["Label"] = None


def _reconstruct(label: Label, req: Request) -> PathRecord:
    nodes: List[Tuple[str, int]] = []
    cur: Optional[Label] = label
    while cur is not None:
        nodes.append(cur.node)
        cur = cur.prev
    nodes.reverse()
    time_arcs = node_time_to_time_arcs(nodes)
    physical_arcs = [(u, v) for u, v, _ in time_arcs if u != v]
    return PathRecord(
        request_id=req.request_id,
        node_time_path=nodes,
        time_arcs=time_arcs,
        physical_arcs=physical_arcs,
        total_time=nodes[-1][1] - nodes[0][1],
        total_energy=label.energy,
        total_cost=label.actual_cost,
        reduced_cost=label.reduced_cost,
    )


def exact_labeling_pricing(
    instance: Instance,
    req: Request,
    dual_prices: Dict[Tuple[str, str, int], float],
    dual_assign: float = 0.0,
    threshold: float = -1e-6,
) -> Optional[PathRecord]:
    tg = build_time_expanded_graph(instance, req)
    start = (req.origin, req.release_time)
    if start not in tg:
        return None

    pq: List[Label] = []
    start_label = Label(priority=-dual_assign, node=start, reduced_cost=-dual_assign, actual_cost=0.0, energy=0.0, prev=None)
    heapq.heappush(pq, start_label)

    # best maps state -> (best_reduced_cost, best_energy)
    best: Dict[Tuple[str, int], Tuple[float, float]] = {start: (-dual_assign, 0.0)}

    best_record: Optional[PathRecord] = None
    while pq:
        lab = heapq.heappop(pq)
        node = lab.node

        if node[0] == req.destination:
            rec = _reconstruct(lab, req)
            if rec.reduced_cost <= threshold:
                return rec
            if best_record is None or rec.reduced_cost < best_record.reduced_cost:
                best_record = rec

        for succ in tg.successors(node):
            data = tg[node][succ]
            e2 = lab.energy + float(data["energy"])
            if e2 > req.battery_budget:
                continue

            actual_add = float(data["cost"])
            rc_add = actual_add
            if data["type"] == "fly":
                # Gurobi Pi for <= constraints in minimization is typically <= 0.
                # Reduced cost is c - sigma - sum(pi a), so we subtract the raw Pi.
                rc_add -= dual_prices.get((node[0], succ[0], node[1]), 0.0)

            actual2 = lab.actual_cost + actual_add
            rc2 = lab.reduced_cost + rc_add

            key = succ
            incumbent = best.get(key)
            if incumbent is not None and incumbent[0] <= rc2 and incumbent[1] <= e2:
                continue

            best[key] = (rc2, e2)
            heapq.heappush(
                pq,
                Label(
                    priority=rc2,
                    node=succ,
                    reduced_cost=rc2,
                    actual_cost=actual2,
                    energy=e2,
                    prev=lab,
                ),
            )

    return best_record


def heuristic_pricing(
    instance: Instance,
    req: Request,
    dual_prices: Dict[Tuple[str, str, int], float],
    dual_assign: float = 0.0,
    beam_width: int = 20,
    threshold: float = -1e-6,
) -> Optional[PathRecord]:
    tg = build_time_expanded_graph(instance, req)
    start = (req.origin, req.release_time)
    if start not in tg:
        return None

    frontier: List[Label] = [Label(priority=-dual_assign, node=start, reduced_cost=-dual_assign, actual_cost=0.0, energy=0.0, prev=None)]
    best_record: Optional[PathRecord] = None

    for _ in range(instance.time_horizon + 1):
        next_frontier: List[Label] = []
        for lab in frontier:
            if lab.node[0] == req.destination:
                rec = _reconstruct(lab, req)
                if rec.reduced_cost <= threshold:
                    return rec
                if best_record is None or rec.reduced_cost < best_record.reduced_cost:
                    best_record = rec

            for succ in tg.successors(lab.node):
                data = tg[lab.node][succ]
                e2 = lab.energy + float(data["energy"])
                if e2 > req.battery_budget:
                    continue

                actual_add = float(data["cost"])
                rc_add = actual_add
                if data["type"] == "fly":
                    rc_add -= dual_prices.get((lab.node[0], succ[0], lab.node[1]), 0.0)

                next_frontier.append(
                    Label(
                        priority=lab.reduced_cost + rc_add,
                        node=succ,
                        reduced_cost=lab.reduced_cost + rc_add,
                        actual_cost=lab.actual_cost + actual_add,
                        energy=e2,
                        prev=lab,
                    )
                )

        if not next_frontier:
            break

        next_frontier.sort(key=lambda x: (x.priority, x.energy))
        frontier = next_frontier[:beam_width]

    if best_record is not None:
        return best_record

    best = min(frontier, key=lambda x: x.reduced_cost, default=None)
    return _reconstruct(best, req) if best is not None else None
