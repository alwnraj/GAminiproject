"""Run the M4 standard, sharing and crowding experiments and plot mean fitness curves."""

import csv
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ga import run_ga


def main():
    output = Path("results/m4")
    output.mkdir(parents=True, exist_ok=True)
    metrics = ("fitness_max", "fitness_mean", "fitness_min")
    labels = ("Maximum", "Average", "Minimum")
    curve_rows = []
    summary_rows = []

    for method in ("standard", "sharing", "crowding"):
        figure, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True,
                                    layout="constrained")
        for ax, (pc, pm) in zip(axes.flat, product((0.5, 0.9), (0.01, 0.05))):
            runs = [run_ga("M4", method, pc, pm, seed) for seed in range(10)]
            means = {key: np.mean([run[key] for run in runs], axis=0)
                     for key in metrics}
            for key, label in zip(metrics, labels):
                ax.plot(means[key], label=label)
            for generation in range(len(means["fitness_max"])):
                curve_rows.append([method, pc, pm, generation,
                                   *(means[key][generation] for key in metrics)])
            summary_rows.append([method, pc, pm,
                                 *(means[key][-1] for key in metrics)])
            ax.set_title(f"Pc = {pc}, Pm = {pm}")
            ax.set_xlabel("Generation")
            ax.set_ylabel("Raw fitness")
            ax.set_ylim(0, 1.05)
            ax.grid(alpha=0.25)
        axes[0, 0].legend()
        figure.suptitle(f"M4: {method} (mean of 10 runs)")
        figure.savefig(output / f"{method}_fitness.png", dpi=160)
        plt.close(figure)

    with (output / "fitness_curves.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "crossover_rate", "mutation_rate", "generation", *metrics])
        writer.writerows(curve_rows)
    with (output / "final_fitness.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "crossover_rate", "mutation_rate", *metrics])
        writer.writerows(summary_rows)
    print(f"Saved M4 plots and averages to {output}")


if __name__ == "__main__":
    main()
