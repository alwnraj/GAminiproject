"""Export per-benchmark files from the full experiment results."""

import csv
from pathlib import Path
from shutil import copyfile


def _read_rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def _write_rows(path, columns, rows):
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(rows)


def export_results(full_dir=Path("results/full"), output_root=Path("results")):
    full_dir, output_root = Path(full_dir), Path(output_root)
    summary = _read_rows(full_dir / "summary.csv")
    curves = _read_rows(full_dir / "curves.csv")
    individual = _read_rows(full_dir / "individual_runs.csv")
    best = _read_rows(full_dir / "best_runs.csv")

    for benchmark in ("M1", "M4"):
        out = output_root / benchmark.lower()
        out.mkdir(parents=True, exist_ok=True)
        selected = lambda rows: [r for r in rows if r["benchmark"] == benchmark]
        base = ("method", "Pc", "Pm")
        fitness = ("Fmax", "Favg", "Fmin")
        peaks = ("mean_peaks", "peak_sd", "all_peaks_pct",
                 *(f"peak{i}_fraction" for i in range(1, 6)))
        _write_rows(out / "final_fitness.csv",
                    ("method", "crossover_rate", "mutation_rate",
                     "fitness_max", "fitness_mean", "fitness_min"),
                    ([r[k] for k in (*base, *fitness)] for r in selected(summary)))
        _write_rows(out / "peak_summary.csv",
                    ("method", "crossover_rate", "mutation_rate", *peaks),
                    ([r[k] for k in (*base, *peaks)] for r in selected(summary)))
        curve_base = (*base, "generation")
        _write_rows(out / "fitness_curves.csv",
                    ("method", "crossover_rate", "mutation_rate", "generation",
                     "fitness_max", "fitness_mean", "fitness_min"),
                    ([r[k] for k in (*curve_base, "fitness_max", "fitness_mean", "fitness_min")]
                     for r in selected(curves)))
        _write_rows(out / "peak_curves.csv",
                    ("method", "crossover_rate", "mutation_rate", "generation", "mean_peaks"),
                    ([r[k] for k in (*curve_base, "peak_count")] for r in selected(curves)))
        run_fields = (*base, "seed", "fitness_max", "fitness_mean", "fitness_min", "peak_count",
                      *(f"peak{i}" for i in range(1, 6)))
        _write_rows(out / "individual_runs.csv", run_fields,
                    ([r[k] for k in run_fields] for r in selected(individual)))
        best_fields = (*base, "seed", "initial_peaks", "final_peaks", "Fmax")
        _write_rows(out / "best_runs.csv", best_fields,
                    ([r[k] for k in best_fields] for r in selected(best)))
        for name in ("standard_fitness", "sharing_fitness", "crowding_fitness",
                     "peak_history", "populations"):
            copyfile(full_dir / f"{benchmark}_{name}.png", out / f"{name}.png")


if __name__ == "__main__":
    export_results()
