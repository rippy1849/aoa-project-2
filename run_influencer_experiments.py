import random
import time
import matplotlib.pyplot as plt
import numpy as np

# ----------------------------
# Data generation
# ----------------------------
def generate_dataset(num_sets, universe_size, avg_set_size):
    universe = list(range(universe_size))
    sets = []
    for _ in range(num_sets):
        size = max(1, int(random.gauss(avg_set_size, avg_set_size / 3)))
        s = set(random.sample(universe, min(size, universe_size)))
        sets.append(s)
    return sets, universe


# ----------------------------
# Greedy Max Coverage
# ----------------------------
def greedy_max_coverage(sets, k):
    chosen = []
    covered = set()
    remaining = sets.copy()

    for _ in range(k):
        best = max(remaining, key=lambda s: len(s - covered))
        covered |= best
        remaining.remove(best)

    return len(covered)


# ----------------------------
# Random baseline
# ----------------------------
def random_selection(sets, k, trials=20):
    best = 0
    for _ in range(trials):
        chosen = random.sample(sets, k)
        covered = set().union(*chosen)
        best = max(best, len(covered))
    return best


# ----------------------------
# Experiments
# ----------------------------
def run_experiments():
    random.seed(1)

    num_sets = 60
    universe_size = 400
    avg_set_size = 40

    ks = list(range(1, 11))

    greedy_scores = []
    random_scores = []
    greedy_times = []

    sets, U = generate_dataset(num_sets, universe_size, avg_set_size)

    for k in ks:
        # Measure greedy runtime
        start = time.perf_counter()
        greedy_scores.append(greedy_max_coverage(sets, k))
        greedy_times.append(time.perf_counter() - start)

        random_scores.append(random_selection(sets, k))

    # ----------------------------
    # Plot 1: Coverage Comparison
    # ----------------------------
    plt.figure()
    plt.plot(ks, greedy_scores, marker='o', label="Greedy")
    plt.plot(ks, random_scores, marker='o', label="Random Baseline")
    plt.xlabel("k (Number of Influencers)")
    plt.ylabel("Coverage Size")
    plt.title("Greedy vs Random Coverage")
    plt.legend()
    plt.savefig("coverage_comparison.png")
    plt.close()

    # ----------------------------
    # Plot 2: Runtime vs Expected Complexity
    # ----------------------------

    # Expected runtime: O(k * m * avg_set_size)
    m = num_sets
    s_bar = avg_set_size

    expected_runtime = [k * m * s_bar for k in ks]

    # Normalize expected runtime to match actual scale
    scale = greedy_times[-1] / expected_runtime[-1]
    expected_runtime = [scale * x for x in expected_runtime]

    plt.figure()
    plt.plot(ks, greedy_times, marker='o', label="Measured Runtime (Greedy)")
    plt.plot(ks, expected_runtime, linestyle='--', label="Expected Runtime O(k·m·|S|)")
    plt.xlabel("k (Number of Influencers)")
    plt.ylabel("Runtime (seconds)")
    plt.title("Runtime of Greedy Maximum Coverage")
    plt.legend()
    plt.savefig("runtime_comparison.png")
    plt.close()


if __name__ == "__main__":
    run_experiments()
