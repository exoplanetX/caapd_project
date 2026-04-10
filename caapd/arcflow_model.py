from __future__ import annotations

import time
from typing import Dict, Any, Tuple

import gurobipy as gp
from gurobipy import GRB

from .data_structures import Instance
from .network import build_time_expanded_graph
from .logging_utils import summarize_duals


def build_compact_arcflow(instance: Instance, time_limit: int | None = None) -> gp.Model:
    model = gp.Model(f"arcflow_{instance.name}")
    model.Params.OutputFlag = 0
    if time_limit is not None:
        model.Params.TimeLimit = time_limit

    # Fly variables, hold variables, and destination-arrival selector variables.
    x: Dict[Tuple[str, str, str, int], gp.Var] = {}
    y: Dict[Tuple[str, str, int], gp.Var] = {}
    z_arrive: Dict[Tuple[str, int], gp.Var] = {}
    req_graphs = {}

    for req in instance.requests:
        tg = build_time_expanded_graph(instance, req)
        req_graphs[req.request_id] = tg

        for u, v, data in tg.edges(data=True):
            if data["type"] == "fly":
                key = (req.request_id, u[0], v[0], u[1])
                x[key] = model.addVar(vtype=GRB.BINARY, name=f"x_{req.request_id}_{u[0]}_{v[0]}_{u[1]}")
            else:
                key = (req.request_id, u[0], u[1])
                y[key] = model.addVar(vtype=GRB.BINARY, name=f"y_{req.request_id}_{u[0]}_{u[1]}")

        # One arrival selector for each destination-time state.
        for node in tg.nodes():
            if node[0] == req.destination:
                z_arrive[(req.request_id, node[1])] = model.addVar(
                    vtype=GRB.BINARY,
                    name=f"z_{req.request_id}_{node[0]}_{node[1]}"
                )

    model.update()

    # Objective: sum all traversed edge costs. Hold arcs currently have zero cost in the network,
    # but we include them generically for correctness and future extensibility.
    obj = gp.LinExpr()
    for req in instance.requests:
        tg = req_graphs[req.request_id]
        for u, v, data in tg.edges(data=True):
            if data["type"] == "fly":
                obj += float(data["cost"]) * x[(req.request_id, u[0], v[0], u[1])]
            else:
                obj += float(data["cost"]) * y[(req.request_id, u[0], u[1])]
    model.setObjective(obj, GRB.MINIMIZE)

    # Flow conservation on the time-expanded graph.
    # Exactly one unit starts from the source and exactly one unit terminates at one destination-time state.
    for req in instance.requests:
        tg = req_graphs[req.request_id]
        source = (req.origin, req.release_time)

        for node in tg.nodes():
            inflow = gp.LinExpr()
            outflow = gp.LinExpr()

            for pred in tg.predecessors(node):
                data = tg[pred][node]
                if data["type"] == "fly":
                    inflow += x[(req.request_id, pred[0], node[0], pred[1])]
                else:
                    inflow += y[(req.request_id, pred[0], pred[1])]

            for succ in tg.successors(node):
                data = tg[node][succ]
                if data["type"] == "fly":
                    outflow += x[(req.request_id, node[0], succ[0], node[1])]
                else:
                    outflow += y[(req.request_id, node[0], node[1])]

            if node == source:
                # One unit is injected at the source state.
                model.addConstr(outflow - inflow == 1.0, name=f"flow_src_{req.request_id}_{node[0]}_{node[1]}")
            elif node[0] == req.destination:
                # A destination-time node can absorb flow if selected by z_arrive.
                z = z_arrive[(req.request_id, node[1])]
                model.addConstr(outflow - inflow == -z, name=f"flow_dst_{req.request_id}_{node[0]}_{node[1]}")
            else:
                # Standard conservation at all other states.
                model.addConstr(outflow - inflow == 0.0, name=f"flow_{req.request_id}_{node[0]}_{node[1]}")

        # Exactly one destination-time state is chosen as the terminal state.
        dest_states = [z_arrive[(req.request_id, t)] for (rid, t) in z_arrive if rid == req.request_id]
        model.addConstr(gp.quicksum(dest_states) == 1.0, name=f"dest_select_{req.request_id}")

        # Battery feasibility.
        energy_expr = gp.LinExpr()
        for u, v, data in tg.edges(data=True):
            if data["type"] == "fly":
                energy_expr += float(data["energy"]) * x[(req.request_id, u[0], v[0], u[1])]
        model.addConstr(energy_expr <= req.battery_budget, name=f"battery_{req.request_id}")

    # Capacity constraints on fly arcs only.
    cap_constrs = {}
    H = instance.time_horizon
    for arc in instance.arcs:
        for t in range(H + 1):
            expr = gp.LinExpr()
            for req in instance.requests:
                key = (req.request_id, arc.tail, arc.head, t)
                if key in x:
                    expr += x[key]
            if expr.size() > 0:
                cap_constrs[(arc.tail, arc.head, t)] = model.addConstr(
                    expr <= arc.capacity,
                    name=f"cap_{arc.tail}_{arc.head}_{t}"
                )

    model._x = x
    model._y = y
    model._z_arrive = z_arrive
    model._cap_constrs = cap_constrs
    return model



def solve_compact_arcflow(instance: Instance, time_limit: int | None = None) -> Dict[str, Any]:
    model = build_compact_arcflow(instance, time_limit=time_limit)
    start = time.time()
    model.optimize()
    elapsed = time.time() - start

    duals = {}
    # For MIP solves, Pi is generally unavailable; keep the try/except to avoid crashes.
    if model.Status in {GRB.OPTIMAL, GRB.TIME_LIMIT}:
        try:
            duals = {k: c.Pi for k, c in model._cap_constrs.items()}
        except Exception:
            duals = {}

    return {
        "status": int(model.Status),
        "objective": model.ObjVal if model.SolCount > 0 else None,
        "runtime": elapsed,
        "mip_gap": model.MIPGap if model.SolCount > 0 and model.IsMIP else None,
        "dual_summary": summarize_duals(duals),
        "num_vars": model.NumVars,
        "num_constrs": model.NumConstrs,
    }
