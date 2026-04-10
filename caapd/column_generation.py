from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Tuple

import gurobipy as gp
from gurobipy import GRB

from .data_structures import Instance, PathRecord
from .logging_utils import append_csv, ensure_dir, summarize_duals, write_json
from .network import request_shortest_path, node_time_to_time_arcs
from .pricing import heuristic_pricing, exact_labeling_pricing


class RootNodeColumnGeneration:
    def __init__(self, instance: Instance, result_dir: str):
        self.instance = instance
        self.result_dir = result_dir
        ensure_dir(result_dir)
        self.iter_log = os.path.join(result_dir, "cg_iteration_log.csv")
        self.paths_dir = os.path.join(result_dir, "paths")
        ensure_dir(self.paths_dir)
        self.path_pool: Dict[str, List[PathRecord]] = {}
        self.rmp: gp.Model | None = None
        self.lambda_vars: Dict[Tuple[str, int], gp.Var] = {}
        self.cap_constrs: Dict[Tuple[str, str, int], gp.Constr] = {}
        self.assign_constrs: Dict[str, gp.Constr] = {}
        self.slack_vars: Dict[Tuple[str, str, int], gp.Var] = {}
        self.big_m = float(self.instance.params.get("cg_big_m", 1e5))

    def initialize_warm_start(self) -> None:
        for req in self.instance.requests:
            path, cost, energy = request_shortest_path(self.instance, req)
            rec = PathRecord(
                request_id=req.request_id,
                node_time_path=path,
                time_arcs=node_time_to_time_arcs(path),
                physical_arcs=[(u, v) for u, v, _ in node_time_to_time_arcs(path) if u != v],
                total_time=path[-1][1] - path[0][1],
                total_energy=energy,
                total_cost=cost,
                reduced_cost=0.0,
            )
            self.path_pool[req.request_id] = [rec]
            write_json(os.path.join(self.paths_dir, f"{req.request_id}_warmstart.json"), rec.to_dict())

    def build_rmp(self) -> None:
        self.rmp = gp.Model(f"rmp_{self.instance.name}")
        self.rmp.Params.OutputFlag = 0
        self.rmp.ModelSense = GRB.MINIMIZE

        self.lambda_vars = {}
        self.assign_constrs = {}
        self.cap_constrs = {}
        self.slack_vars = {}

        obj = gp.LinExpr()

        for req in self.instance.requests:
            req_paths = self.path_pool[req.request_id]
            for p_idx, p in enumerate(req_paths):
                var = self.rmp.addVar(lb=0.0, ub=1.0, vtype=GRB.CONTINUOUS, name=f"lam_{req.request_id}_{p_idx}")
                self.lambda_vars[(req.request_id, p_idx)] = var
                obj += p.total_cost * var

        for req in self.instance.requests:
            expr = gp.quicksum(self.lambda_vars[(req.request_id, p_idx)] for p_idx in range(len(self.path_pool[req.request_id])))
            self.assign_constrs[req.request_id] = self.rmp.addConstr(expr == 1.0, name=f"assign_{req.request_id}")

        for arc in self.instance.arcs:
            for t in range(self.instance.time_horizon + 1):
                expr = gp.LinExpr()
                for req in self.instance.requests:
                    for p_idx, p in enumerate(self.path_pool[req.request_id]):
                        if (arc.tail, arc.head, t) in p.time_arcs:
                            expr += self.lambda_vars[(req.request_id, p_idx)]
                if expr.size() > 0:
                    s = self.rmp.addVar(lb=0.0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS, name=f"slack_{arc.tail}_{arc.head}_{t}")
                    self.slack_vars[(arc.tail, arc.head, t)] = s
                    obj += self.big_m * s
                    self.cap_constrs[(arc.tail, arc.head, t)] = self.rmp.addConstr(
                        expr <= arc.capacity + s,
                        name=f"cap_{arc.tail}_{arc.head}_{t}"
                    )

        self.rmp.setObjective(obj)
        self.rmp.update()

    def _get_duals(self) -> tuple[Dict[str, float], Dict[Tuple[str, str, int], float]]:
        assert self.rmp is not None
        self.rmp.optimize()

        if self.rmp.Status != GRB.OPTIMAL:
            raise RuntimeError(
                f"RMP did not solve to optimality. status={self.rmp.Status}, "
                f"solcount={self.rmp.SolCount}. "
                f"This usually means the warm-start RMP is infeasible or numerically unstable."
            )

        dual_assign = {k: constr.Pi for k, constr in self.assign_constrs.items()}
        dual_cap = {k: constr.Pi for k, constr in self.cap_constrs.items()}
        return dual_assign, dual_cap

    def solve(self, max_iterations: int = 50, heuristic_beam: int = 15) -> Dict[str, Any]:
        self.initialize_warm_start()
        self.build_rmp()
        start = time.time()

        for it in range(1, max_iterations + 1):
            dual_assign, dual_cap = self._get_duals()
            cols_generated = 0
            sub_t0 = time.time()
            heuristic_cols = 0
            exact_cols = 0

            for req in self.instance.requests:
                sigma = dual_assign.get(req.request_id, 0.0)

                rec = heuristic_pricing(
                    self.instance,
                    req,
                    dual_cap,
                    dual_assign=sigma,
                    beam_width=heuristic_beam,
                    threshold=-1e-6,
                )
                source = "heuristic"

                if rec is None or rec.reduced_cost >= -1e-6:
                    rec = exact_labeling_pricing(
                        self.instance,
                        req,
                        dual_cap,
                        dual_assign=sigma,
                        threshold=-1e-6,
                    )
                    source = "exact"

                if rec is not None and rec.reduced_cost < -1e-6:
                    # Avoid duplicates by node-time path
                    existing = {tuple(p.node_time_path) for p in self.path_pool[req.request_id]}
                    if tuple(rec.node_time_path) not in existing:
                        self.path_pool[req.request_id].append(rec)
                        cols_generated += 1
                        if source == "heuristic":
                            heuristic_cols += 1
                        else:
                            exact_cols += 1

            sub_time = time.time() - sub_t0

            # Rebuild only if columns were added; otherwise current RMP is final
            if cols_generated > 0:
                self.build_rmp()
                self.rmp.optimize()

            total_slack = sum(v.X for v in self.slack_vars.values()) if self.slack_vars else 0.0
            max_slack = max((v.X for v in self.slack_vars.values()), default=0.0)

            append_csv(self.iter_log, {
                "Iteration_ID": it,
                "RMP_Obj_Value": self.rmp.ObjVal,
                "Columns_Generated": cols_generated,
                "Columns_From_Heuristic": heuristic_cols,
                "Columns_From_Exact": exact_cols,
                "Subproblem_Time": sub_time,
                "Total_Slack": total_slack,
                "Max_Slack": max_slack,
                **summarize_duals(dual_cap),
            })

            if cols_generated == 0:
                break

        _, dual_cap = self._get_duals()
        total_time = time.time() - start
        summary = {
            "Total_CPU_Time": total_time,
            "Total_Columns_in_Pool": sum(len(v) for v in self.path_pool.values()),
            "RMP_Objective": self.rmp.ObjVal if self.rmp is not None and self.rmp.SolCount > 0 else None,
            "Num_Capacity_Constraints": len(self.cap_constrs),
            "Num_Slack_Variables": len(self.slack_vars),
            "Total_Slack_Final": sum(v.X for v in self.slack_vars.values()) if self.slack_vars else 0.0,
            "Dual_Summary_Final": summarize_duals(dual_cap),
        }
        write_json(os.path.join(self.result_dir, "cg_summary.json"), summary)
        return summary
