"""Focused checks for benchmark evaluation, operators, and fitness sharing."""

import unittest

import numpy as np

from ga import (benchmark_fitness, crowding_generation, decode, make_children,
                peak_locations, peak_occupancy, run_ga, shared_fitness)


class GeneticAlgorithmTests(unittest.TestCase):
    def test_benchmarks_and_decoding(self):
        np.testing.assert_allclose(decode(np.array([[0] * 10, [1] * 10])), [0, 1])
        np.testing.assert_allclose(benchmark_fitness(np.array([0.1, 0.3, 0.5, 0.7, 0.9]), "M1"), 1)
        self.assertAlmostEqual(float(benchmark_fitness(0.08, "M4")),
                               np.sin(5 * np.pi * (0.08**0.75 - 0.05)) ** 6)

    def test_sharing_penalizes_nearby_individuals(self):
        points = np.array([0.0, 0.0, 0.5])
        np.testing.assert_allclose(shared_fitness(points, np.ones(3)), [0.5, 0.5, 1])

    def test_mutation_occurs_without_crossover_for_both_children(self):
        parents = np.zeros((2, 10), dtype=np.uint8)
        children = make_children(parents, 0, 1, np.random.default_rng(1))
        np.testing.assert_array_equal(children, np.ones((2, 10)))

    def test_reproducibility_initial_population_and_raw_statistics(self):
        standard = run_ga("M4", "standard", 0.9, 0.05, 7, generations=8)
        sharing = run_ga("M4", "sharing", 0.5, 0.01, 7, generations=8)
        repeat = run_ga("M4", "sharing", 0.5, 0.01, 7, generations=8)
        np.testing.assert_array_equal(standard["initial_population"], sharing["initial_population"])
        np.testing.assert_array_equal(sharing["final_population"], repeat["final_population"])
        fitness = benchmark_fitness(sharing["final_population"], "M4")
        self.assertEqual(len(sharing["fitness_mean"]), 9)
        self.assertAlmostEqual(sharing["fitness_min"][-1], fitness.min())
        self.assertAlmostEqual(sharing["fitness_mean"][-1], fitness.mean())
        self.assertAlmostEqual(sharing["fitness_max"][-1], fitness.max())

    def test_peak_count(self):
        for benchmark in ('M1', 'M4'):
            peaks = peak_locations(benchmark)
            self.assertEqual(len(peaks), 5)
            self.assertEqual(peak_occupancy(peaks, benchmark).sum(), 5)
            self.assertEqual(peak_occupancy(np.repeat(peaks[0], 50), benchmark).sum(), 1)
        self.assertEqual(peak_occupancy(np.array([0.0]), 'M1').sum(), 0)

    def test_crowding_preserves_order_statistics(self):
        for benchmark in ('M1', 'M4'):
            r = run_ga(benchmark, 'crowding', .9, .05, 7, generations=50)
            repeat = run_ga(benchmark, 'crowding', .9, .05, 7, generations=50)
            np.testing.assert_array_equal(r['final_population'], repeat['final_population'])
            np.testing.assert_array_equal(r['initial_population'], run_ga(benchmark, 'standard', .5, .01, 7, generations=0)['initial_population'])
            for key in ('fitness_max', 'fitness_mean', 'fitness_min'):
                self.assertTrue(np.all(np.diff(r[key]) >= -1e-12))
            self.assertEqual(len(r['final_population']), 50)
            self.assertEqual(r['peak_count'][-1], peak_occupancy(r['final_population'], benchmark).sum())

    def test_crowding_no_variation(self):
        rng = np.random.default_rng(4)
        parents = rng.integers(0, 2, size=(50,10), dtype=np.uint8)
        survivors = crowding_generation(parents, 'M1', 0, 0, rng)
        np.testing.assert_array_equal(np.sort(decode(parents)), np.sort(decode(survivors)))

if __name__ == "__main__":
    unittest.main()
