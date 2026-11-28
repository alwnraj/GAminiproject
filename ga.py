"""Standard genetic algorithm and fitness sharing for the M1/M4 project.

The representation and operators are adapted from the supplied example
notebook. Individuals are 10-bit unsigned integers mapped onto [0, 1].
"""

import numpy as np


BIT_LENGTH = 10
MAX_INTEGER = 2**BIT_LENGTH - 1


def decode(population):
    """Decode rows of bits to points in [0, 1], including both endpoints."""
    weights = 2 ** np.arange(BIT_LENGTH - 1, -1, -1)
    return np.asarray(population) @ weights / MAX_INTEGER


def benchmark_fitness(x, benchmark):
    """Evaluate the unadjusted objective function at one or more points."""
    x = np.asarray(x)
    if benchmark == "M1":
        return np.sin(5 * np.pi * x) ** 6
    if benchmark == "M4":
        return np.exp(-2 * np.log(2) * ((x - 0.08) / 0.854) ** 2) * (
            np.sin(5 * np.pi * (x**0.75 - 0.05)) ** 6
        )
    raise ValueError("benchmark must be 'M1' or 'M4'")


def shared_fitness(points, fitness, radius=0.1, alpha=1.0):
    """Penalize crowded points using phenotypic distance and fitness sharing."""
    if radius <= 0 or alpha <= 0:
        raise ValueError("sharing radius and alpha must be positive")
    distances = np.abs(points[:, None] - points[None, :])
    sharing = np.where(distances < radius, 1 - (distances / radius) ** alpha, 0)
    return fitness / sharing.sum(axis=1)


def make_children(parents, crossover_rate, mutation_rate, rng):
    """Create two children; mutation also applies when crossover is skipped."""
    children = parents.copy()
    for i in range(0, len(children), 2):
        if rng.random() < crossover_rate:
            cut = rng.integers(1, BIT_LENGTH)
            children[i, cut:] = parents[i + 1, cut:]
            children[i + 1, cut:] = parents[i, cut:]
    children ^= (rng.random(children.shape) < mutation_rate).astype(np.uint8)
    return children


def run_ga(benchmark, method, crossover_rate, mutation_rate, seed,
           population_size=50, generations=200):
    """Run a standard GA or a GA using fitness sharing.

    Roulette selection uses raw fitness for the standard GA and shared fitness
    for sharing. Both use generational replacement without elitism. Returned
    fitness statistics always use raw benchmark values.
    """
    if benchmark not in ("M1", "M4"):
        raise ValueError("benchmark must be 'M1' or 'M4'")
    if method not in ("standard", "sharing"):
        raise ValueError("method must be 'standard' or 'sharing'")
    if not (0 <= crossover_rate <= 1 and 0 <= mutation_rate <= 1):
        raise ValueError("crossover and mutation rates must be in [0, 1]")
    if population_size < 2 or population_size % 2:
        raise ValueError("population_size must be a positive even number")
    if generations < 0:
        raise ValueError("generations must be nonnegative")

    initial_seed, evolution_seed = np.random.SeedSequence(seed).spawn(2)
    initial_rng = np.random.default_rng(initial_seed)
    rng = np.random.default_rng(evolution_seed)
    population = initial_rng.integers(0, 2, size=(population_size, BIT_LENGTH),
                                      dtype=np.uint8)
    initial_population = decode(population)
    history = {"fitness_min": [], "fitness_mean": [], "fitness_max": []}

    for generation in range(generations + 1):
        points = decode(population)
        fitness = benchmark_fitness(points, benchmark)
        history["fitness_min"].append(float(fitness.min()))
        history["fitness_mean"].append(float(fitness.mean()))
        history["fitness_max"].append(float(fitness.max()))
        if generation == generations:
            break

        selection_fitness = (shared_fitness(points, fitness)
                             if method == "sharing" else fitness)
        total = selection_fitness.sum()
        probabilities = selection_fitness / total if total > 0 else None
        selected = rng.choice(population_size, population_size, replace=True,
                              p=probabilities)
        population = make_children(population[selected], crossover_rate,
                                   mutation_rate, rng)

    return {
        **{name: np.asarray(values) for name, values in history.items()},
        "initial_population": initial_population,
        "final_population": points,
        "settings": {
            "benchmark": benchmark, "method": method,
            "crossover_rate": crossover_rate, "mutation_rate": mutation_rate,
            "seed": seed, "population_size": population_size,
            "generations": generations,
            "sharing_radius": 0.1 if method == "sharing" else None,
            "sharing_alpha": 1.0 if method == "sharing" else None,
        },
    }
