from __future__ import annotations

import json
import os
import pandas as pd
import matplotlib.pyplot as plt


def plot_convergence(result_dir: str) -> str:
    path = os.path.join(result_dir, "cg_iteration_log.csv")
    df = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(df["Iteration_ID"], df["RMP_Obj_Value"])
    ax.set_xlabel("Iterations")
    ax.set_ylabel("RMP Objective Value")
    ax.set_title("Algorithm Convergence Plot")
    out = os.path.join(result_dir, "plot_convergence.png")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out



def plot_dual_summary(result_dir: str) -> str:
    path = os.path.join(result_dir, "cg_iteration_log.csv")
    df = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(df["Iteration_ID"], df["dual_max"], label="max dual")
    ax.plot(df["Iteration_ID"], df["dual_mean"], label="mean dual")
    ax.set_xlabel("Iterations")
    ax.set_ylabel("Dual summary")
    ax.legend()
    ax.set_title("Dual Price Summary")
    out = os.path.join(result_dir, "plot_dual_summary.png")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out
