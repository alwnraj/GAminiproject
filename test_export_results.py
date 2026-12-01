"""Check that full experiment outputs export to per-benchmark files."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from export_results import export_results


class ExportResultsTests(unittest.TestCase):
    def test_export_filters_benchmarks_and_preserves_fields(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            full = root / "full"
            full.mkdir()
            fixtures = {
                "summary.csv": (
                    "benchmark,method,Pc,Pm,Fmax,Favg,Fmin,mean_peaks,peak_sd,all_peaks_pct,peak1_fraction,peak2_fraction,peak3_fraction,peak4_fraction,peak5_fraction\n"
                    "M1,standard,0.5,0.01,0.9,0.5,0.1,2,1,0,1,1,0,0,0\n"
                    "M4,sharing,0.9,0.05,0.8,0.4,0.0,3,1,0,1,1,1,0,0\n"),
                "curves.csv": (
                    "benchmark,method,Pc,Pm,generation,fitness_max,fitness_mean,fitness_min,peak_count\n"
                    "M1,standard,0.5,0.01,0,0.9,0.5,0.1,2\n"
                    "M4,sharing,0.9,0.05,0,0.8,0.4,0.0,3\n"),
                "individual_runs.csv": (
                    "benchmark,method,Pc,Pm,seed,fitness_max,fitness_mean,fitness_min,peak_count,peak1,peak2,peak3,peak4,peak5\n"
                    "M1,standard,0.5,0.01,0,0.9,0.5,0.1,2,1,1,0,0,0\n"
                    "M4,sharing,0.9,0.05,0,0.8,0.4,0.0,3,1,1,1,0,0\n"),
                "best_runs.csv": (
                    "benchmark,method,Pc,Pm,seed,initial_peaks,final_peaks,Fmax\n"
                    "M1,standard,0.5,0.01,0,1,2,0.9\n"
                    "M4,sharing,0.9,0.05,0,2,3,0.8\n"),
            }
            for name, data in fixtures.items():
                (full / name).write_text(data)
            for benchmark in ("M1", "M4"):
                for figure in ("standard_fitness", "sharing_fitness", "crowding_fitness",
                               "peak_history", "populations"):
                    (full / f"{benchmark}_{figure}.png").write_bytes(b"figure")

            export_results(full, root / "exported")
            for benchmark, method in (("m1", "standard"), ("m4", "sharing")):
                out = root / "exported" / benchmark
                with (out / "fitness_curves.csv").open(newline="") as file:
                    rows = list(csv.DictReader(file))
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["method"], method)
                self.assertEqual(rows[0]["fitness_max"], "0.9" if benchmark == "m1" else "0.8")
                self.assertTrue((out / "crowding_fitness.png").is_file())


if __name__ == "__main__":
    unittest.main()
