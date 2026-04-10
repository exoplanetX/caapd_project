from __future__ import annotations

import time
from typing import Dict, List, Tuple, Any

import gurobipy as gp
from gurobipy import GRB

from .data_structures import Instance, PathRecord
from .network import build_time_expanded_graph, node_time_to_time_arcs
from .logging_utils import summarize_duals



def build_compact_arcflow(instance: Instance, time_limit: int | None = None) -> gp.Model:
    model = gp.Model(f"arcflow_{instance.name}")
    model.Params.OutputFlag = 0
    if time_limit is not None:
        model.Params.TimeLimit = time_limit

    x = {}
    y = {}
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
    model.update()

    # Objective
    obj = gp.LinExpr()
    for req in instance.requests:
        tg = req_graphs[req.request_id]
        for u, v, data in tg.edges(data=True):
            if data["type"] == "fly":
                obj += data["cost"] * x[(req.request_id, u[0], v[0], u[1])]
    model.setObjective(obj, GRB.MINIMIZE)

    # Flow conservation on time-expanded network
    for req in instance.requests:
        tg = req_graphs[req.request_id]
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

            b = 0
            if node[0] == req.origin and node[1] == req.release_time:
                b = 1
            elif node[0] == req.destination and node[1] <= req.latest_arrival and not any(
                succ[0] == req.destination for succ in tg.successors(node)
            ):
                # sink states handled by global destination reach below
                b = 0
            model.addConstr(outflow - inflow >= -1, name=f"flow_lb_{req.request_id}_{node[0]}_{node[1]}")

        # source outflow = 1
        source_out = gp.LinExpr()
        source = (req.origin, req.release_time)
        if source in tg:
            for succ in tg.successors(source):
                data = tg[source][succ]
                if data["type"] == "fly":
                    source_out += x[(req.request_id, source[0], succ[0], source[1])]
                else:
                    source_out += y[(req.request_id, source[0], source[1])]
            model.addConstr(source_out == 1, name=f"source_{req.request_id}")

        # destination reach = 1
        dest_in = gp.LinExpr()
        for node in tg.nodes():
            if node[0] != req.destination:
                continue
            for pred in tg.predecessors(node):
                data = tg[pred][node]
                if data["type"] == "fly":
                    dest_in += x[(req.request_id, pred[0], node[0], pred[1])]
                else:
                    dest_in += y[(req.request_id, pred[0], pred[1])]
        model.addConstr(dest_in >= 1, name=f"dest_{req.request_id}")

        # battery
        energy_expr = gp.LinExpr()
        for u, v, data in tg.edges(data=True):
            if data["type"] == "fly":
                energy_expr += data["energy"] * x[(req.request_id, u[0], v[0], u[1])]
        model.addConstr(energy_expr <= req.battery_budget, name=f"battery_{req.request_id}")

    # capacity constraints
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
                cap_constrs[(arc.tail, arc.head, t)] = model.addConstr(expr <= arc.capacity, name=f"cap_{arc.tail}_{arc.head}_{t}")

    model._x = x
    model._y = y
    model._cap_constrs = cap_constrs
    return model



def solve_compact_arcflow(instance: Instance, time_limit: int | None = None) -> Dict[str, Any]:
    model = build_compact_arcflow(instance, time_limit=time_limit)
    start = time.time()
    model.optimize()
    elapsed = time.time() - start
    duals = {}
    if model.Status == GRB.OPTIMAL or model.Status == GRB.TIME_LIMIT:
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
