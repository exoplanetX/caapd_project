# CAAP-D computational scaffold (Python + Gurobi)

This project is a research scaffold for the **Collaborative Airspace Allocation Problem for Drones (CAAP-D)** in high-density time-space networks.

It contains:
- a **dual-track instance generator**
  - Track A: structured grid benchmark instances for scalability tests
  - Track B: GIS-ready corridor instances for case-study style experiments
- a **compact Arc-Flow MILP** baseline implemented with `gurobipy`
- a **root-node column-generation scaffold** for the path-based reformulation
- an **online admission module** driven by offline dual prices
- a **logging pipeline** aligned with the metrics planned in the research notes:
  - CG execution logs
  - global performance metrics
  - operational and physical state data
  - online admission data
- plotting utilities for the core paper figures

## Recommended workflow

1. Generate instances:
   ```bash
   python run_experiments.py generate --config configs/grid_small.json
   ```
2. Solve the compact Arc-Flow baseline:
   ```bash
   python run_experiments.py solve_arcflow --instance output/instances/grid_small_seed1.json
   ```
3. Run root-node column generation:
   ```bash
   python run_experiments.py solve_cg --instance output/instances/grid_small_seed1.json
   ```
4. Evaluate online admission using offline dual prices:
   ```bash
   python run_experiments.py online --instance output/instances/grid_small_seed1.json
   ```
5. Build figures from logs:
   ```bash
   python run_experiments.py plots --result_dir output/results/grid_small_seed1
   ```

## Project structure

- `caapd/instance_generator.py` — benchmark data generation
- `caapd/arcflow_model.py` — compact MILP baseline
- `caapd/pricing.py` — DAG labeling / pricing routines
- `caapd/column_generation.py` — root-node column generation scaffold
- `caapd/online_admission.py` — reduced-cost-based online admission
- `caapd/logging_utils.py` — CSV / JSON metric collection
- `caapd/plots.py` — core paper plots
- `run_experiments.py` — command-line entry point

## Notes

- The compact Arc-Flow model is directly runnable.
- The column-generation module is implemented as a **research scaffold**: it supports path generation, RMP logging, dual extraction, and online admission, but the full branch-and-price tree exploration is left as an extension point.
- This is deliberate. The notes emphasize first stabilizing the base model, exact algorithm core, logging, and data pipeline before adding more aggressive extensions.
