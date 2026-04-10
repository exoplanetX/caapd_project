from __future__ import annotations

import argparse
import json
import os

from caapd.instance_generator import generate_instance, save_instance, load_instance
from caapd.logging_utils import write_json, ensure_dir
from caapd.plots import plot_convergence, plot_dual_summary


def cmd_generate(args):
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    for rep in range(cfg.get("num_replications", 1)):
        seed = cfg["seed"] + rep
        inst = generate_instance(cfg, replication_seed=seed)
        out = os.path.join("output", "instances", f"{inst.name}.json")
        save_instance(inst, out)
        print(out)


def cmd_solve_arcflow(args):
    from caapd.arcflow_model import solve_compact_arcflow
    inst = load_instance(args.instance)
    result = solve_compact_arcflow(inst, time_limit=args.time_limit)
    outdir = os.path.join("output", "results", inst.name, "arcflow")
    ensure_dir(outdir)
    write_json(os.path.join(outdir, "summary.json"), result)
    print(os.path.join(outdir, "summary.json"))


def cmd_solve_cg(args):
    from caapd.column_generation import RootNodeColumnGeneration
    inst = load_instance(args.instance)
    outdir = os.path.join("output", "results", inst.name, "cg")
    solver = RootNodeColumnGeneration(inst, outdir)
    result = solver.solve(max_iterations=args.max_iterations, heuristic_beam=args.heuristic_beam)
    print(result)


def cmd_online(args):
    from caapd.online_admission import evaluate_online
    inst = load_instance(args.instance)
    cg_dir = os.path.join("output", "results", inst.name, "cg")
    # use final dual snapshot from last iteration log if available; here proxied from summary as empty dict fallback
    dual_prices = {}
    log_path = os.path.join(cg_dir, "cg_iteration_log.csv")
    if os.path.exists(log_path):
        # For the scaffold, we do not persist all duals. Online module can still run with empty or later-persisted duals.
        dual_prices = {}
    result = evaluate_online(inst, dual_prices, seed=inst.seed + 99)
    outdir = os.path.join("output", "results", inst.name, "online")
    ensure_dir(outdir)
    write_json(os.path.join(outdir, "summary.json"), result)
    print(os.path.join(outdir, "summary.json"))


def cmd_plots(args):
    outputs = []
    try:
        outputs.append(plot_convergence(args.result_dir))
        outputs.append(plot_dual_summary(args.result_dir))
    except Exception as e:
        print(f"plot error: {e}")
    for x in outputs:
        print(x)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("generate")
    p.add_argument("--config", required=True)
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("solve_arcflow")
    p.add_argument("--instance", required=True)
    p.add_argument("--time_limit", type=int, default=None)
    p.set_defaults(func=cmd_solve_arcflow)

    p = sub.add_parser("solve_cg")
    p.add_argument("--instance", required=True)
    p.add_argument("--max_iterations", type=int, default=50)
    p.add_argument("--heuristic_beam", type=int, default=15)
    p.set_defaults(func=cmd_solve_cg)

    p = sub.add_parser("online")
    p.add_argument("--instance", required=True)
    p.set_defaults(func=cmd_online)

    p = sub.add_parser("plots")
    p.add_argument("--result_dir", required=True)
    p.set_defaults(func=cmd_plots)

    args = parser.parse_args()
    args.func(args)
