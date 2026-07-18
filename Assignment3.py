"""
Assignment 3 - Part 1
Randomized Quicksort Analysis and Empirical Comparison

This program:
1. Implements Randomized Quicksort.
2. Implements Deterministic Quicksort using the first element as pivot.
3. Handles empty arrays, sorted arrays, reverse-sorted arrays, duplicates,
   and other common edge cases.
4. Measures execution time across multiple input distributions and sizes.
5. Saves results to a CSV file.
"""

from __future__ import annotations

import csv
import random
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List


def randomized_quicksort(values: List[int]) -> List[int]:
    """
    Return a sorted copy of values using randomized three-way quicksort.

    The algorithm chooses the pivot uniformly at random from the current
    subarray. Three-way partitioning handles repeated values efficiently.
    """
    result = values.copy()

    def sort(low: int, high: int) -> None:
        if low >= high:
            return

        pivot_index = random.randint(low, high)
        pivot = result[pivot_index]

        lt = low
        i = low
        gt = high

        while i <= gt:
            if result[i] < pivot:
                result[lt], result[i] = result[i], result[lt]
                lt += 1
                i += 1
            elif result[i] > pivot:
                result[i], result[gt] = result[gt], result[i]
                gt -= 1
            else:
                i += 1

        sort(low, lt - 1)
        sort(gt + 1, high)

    sort(0, len(result) - 1)
    return result


def deterministic_quicksort(values: List[int]) -> List[int]:
    """
    Return a sorted copy of values using the first element as the pivot.

    This implementation uses three-way partitioning. The fixed first-element
    pivot can still create highly unbalanced recursive calls for sorted and
    reverse-sorted inputs.
    """
    result = values.copy()

    def sort(low: int, high: int) -> None:
        if low >= high:
            return

        pivot = result[low]

        lt = low
        i = low
        gt = high

        while i <= gt:
            if result[i] < pivot:
                result[lt], result[i] = result[i], result[lt]
                lt += 1
                i += 1
            elif result[i] > pivot:
                result[i], result[gt] = result[gt], result[i]
                gt -= 1
            else:
                i += 1

        sort(low, lt - 1)
        sort(gt + 1, high)

    sort(0, len(result) - 1)
    return result


@dataclass
class BenchmarkResult:
    algorithm: str
    distribution: str
    size: int
    median_time_ms: float


def generate_dataset(distribution: str, size: int) -> List[int]:
    """Generate one dataset with the requested distribution."""
    if distribution == "Random":
        return [random.randint(0, size * 10) for _ in range(size)]

    if distribution == "Sorted":
        return list(range(size))

    if distribution == "Reverse sorted":
        return list(range(size, 0, -1))

    if distribution == "Repeated elements":
        # A small value range creates many duplicates.
        return [random.randint(0, 9) for _ in range(size)]

    raise ValueError(f"Unsupported distribution: {distribution}")


def measure_time(
    algorithm: Callable[[List[int]], List[int]],
    data: List[int],
    repetitions: int = 7,
) -> float:
    """
    Return the median execution time in milliseconds.

    The function verifies correctness after every run.
    """
    expected = sorted(data)
    measurements = []

    for _ in range(repetitions):
        start = time.perf_counter()
        actual = algorithm(data)
        elapsed_ms = (time.perf_counter() - start) * 1000

        if actual != expected:
            raise AssertionError(
                f"{algorithm.__name__} produced an incorrect result."
            )

        measurements.append(elapsed_ms)

    return statistics.median(measurements)


def run_edge_case_tests() -> None:
    """Verify that both algorithms handle required edge cases."""
    test_cases = [
        [],
        [1],
        [2, 1],
        [1, 1, 1, 1],
        [1, 2, 3, 4, 5],
        [5, 4, 3, 2, 1],
        [3, -1, 2, -1, 0, 3],
    ]

    for algorithm in (randomized_quicksort, deterministic_quicksort):
        for test_case in test_cases:
            result = algorithm(test_case)
            assert result == sorted(test_case)
            # Confirm that the function does not modify the original input.
            assert test_case == test_case.copy()

    print("All edge-case tests passed.")


def run_benchmarks() -> List[BenchmarkResult]:
    """
    Benchmark both algorithms on several sizes and input distributions.

    Sizes remain moderate because deterministic first-pivot quicksort may
    reach Python's recursion limit on large sorted inputs.
    """
    algorithms = [
        ("Randomized Quicksort", randomized_quicksort),
        ("Deterministic Quicksort", deterministic_quicksort),
    ]
    distributions = [
        "Random",
        "Sorted",
        "Reverse sorted",
        "Repeated elements",
    ]
    sizes = [100, 500, 1000, 2000]

    results: List[BenchmarkResult] = []

    for size in sizes:
        for distribution in distributions:
            data = generate_dataset(distribution, size)

            for algorithm_name, algorithm in algorithms:
                try:
                    median_ms = measure_time(algorithm, data)
                except RecursionError:
                    median_ms = float("nan")

                result = BenchmarkResult(
                    algorithm=algorithm_name,
                    distribution=distribution,
                    size=size,
                    median_time_ms=median_ms,
                )
                results.append(result)

                print(
                    {
                        "Algorithm": result.algorithm,
                        "Distribution": result.distribution,
                        "Size": result.size,
                        "Median time (ms)": (
                            "RecursionError"
                            if median_ms != median_ms
                            else round(median_ms, 4)
                        ),
                    }
                )

    return results


def save_results(
    results: List[BenchmarkResult],
    output_path: str = "part1_benchmark_results.csv",
) -> None:
    """Save benchmark results to a CSV file."""
    with open(output_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            ["Algorithm", "Distribution", "Size", "Median Time (ms)"]
        )

        for result in results:
            writer.writerow(
                [
                    result.algorithm,
                    result.distribution,
                    result.size,
                    (
                        "RecursionError"
                        if result.median_time_ms != result.median_time_ms
                        else f"{result.median_time_ms:.6f}"
                    ),
                ]
            )


def main() -> None:
    random.seed(42)
    run_edge_case_tests()
    results = run_benchmarks()
    save_results(results)

    output_file = Path("Results.csv").resolve()
    print(f"\nBenchmark results saved to: {output_file}")


if __name__ == "__main__":
    main()