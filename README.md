# Genetic Algorithms for Multimodal Optimization

Compare standard GA, fitness sharing and deterministic crowding on M1 and M4.

## Run

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python run_experiments.py
```

The runner executes 2 functions × 3 methods × 4 parameter settings × 10 seeds = 240 runs. It writes `results/full/summary.csv` (configuration means, peak count SD and all-peak rates), `individual_runs.csv`, `curves.csv`, `best_runs.csv`, `run_data.npz` (per-run histories and endpoint populations), and figures. The runner also exports matching `results/m1/` and `results/m4/` folders, each containing `standard_fitness.png`, `sharing_fitness.png`, `crowding_fitness.png`, `final_fitness.csv`, `fitness_curves.csv`, `peak_summary.csv`, `peak_curves.csv`, `peak_history.png`, `populations.png`, `best_runs.csv`, and `individual_runs.csv`. The CSV fitness schema matches the original M1 files. `python plot_m1.py` or `python plot_m4.py` regenerates the fitness-only plots and CSVs for one benchmark (120 runs). For all peak results and combined files, run `python run_experiments.py`. `python export_results.py` recreates the per-benchmark folders from the existing full results without rerunning experiments. To run one experiment:

```python
from ga import run_ga
r = run_ga('M4', 'crowding', 0.5, 0.01, seed=0)
print(r['fitness_max'][-1], r['peak_count'][-1])
```

All methods use the same 10-bit encoding, population size 50, 200 generations, and seed-specific initial population. Peak occupancy is measured within ±0.01 of the five local maxima detected on a grid of 100001 points. Best runs are ranked by final peak count, final maximum fitness, then lowest seed; any remaining tie is resolved by the first parameter combination in the runner's fixed iteration order. Marker area increases with duplicate count in population plots. All fitness metrics are raw, not shared.

`report.pdf` contains the final report; the editable Word version is `report.docx`. The appendix includes the core additions; full source is in `ga.py`, `run_experiments.py`, `plot_m1.py`, `plot_m4.py`, `export_results.py`, and `test_ga.py`.
