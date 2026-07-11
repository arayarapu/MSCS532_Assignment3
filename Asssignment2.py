"""
Compare Merge Sort and Quick Sort using execution time and memory usage.

The program tests three input arrangements:
1. Random data
2. Already sorted data
3. Reverse-sorted data

The benchmark results are saved as benchmark_results.csv in the same folder
as this Python file. This path works on macOS, Windows, and Linux.
"""

from __future__ import annotations

import csv
import random
import statistics
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Callable, List


# Quick Sort can create a deep recursion tree when the input is already sorted
# and the last element is always selected as the pivot. Increasing the recursion
# limit prevents Python from stopping too early during this assignment test.
sys.setrecursionlimit(100_000)


def merge_sort(values: List[int]) -> List[int]:
    """Return a new sorted list using the Merge Sort algorithm."""

    # Base case: a list with zero or one element is already sorted.
    if len(values) <= 1:
        return values.copy()

    # Divide the list into two approximately equal halves.
    midpoint = len(values) // 2
    left_half = values[:midpoint]
    right_half = values[midpoint:]

    # Recursively sort both halves.
    sorted_left = merge_sort(left_half)
    sorted_right = merge_sort(right_half)

    # This list will store the final merged result.
    merged: List[int] = []

    # i tracks the current position in the left half.
    # j tracks the current position in the right half.
    i = 0
    j = 0

    # Compare the current elements from both halves and append the smaller one.
    while i < len(sorted_left) and j < len(sorted_right):
        if sorted_left[i] <= sorted_right[j]:
            merged.append(sorted_left[i])
            i += 1
        else:
            merged.append(sorted_right[j])
            j += 1

    # One half may still contain unprocessed elements.
    # These remaining elements are already sorted, so append them directly.
    merged.extend(sorted_left[i:])
    merged.extend(sorted_right[j:])

    return merged


def quick_sort(values: List[int]) -> List[int]:
    """Return a new sorted list using Quick Sort with the last item as pivot."""

    # Work on a copy so the original input list remains unchanged.
    items = values.copy()

    def partition(low: int, high: int) -> int:
        """Place the pivot in its correct position and return its index."""

        # This implementation uses the final element as the pivot.
        pivot = items[high]

        # boundary marks the end of the section containing values <= pivot.
        boundary = low - 1

        # Examine every element except the pivot.
        for current_index in range(low, high):
            if items[current_index] <= pivot:
                boundary += 1

                # Move the smaller element into the left partition.
                items[boundary], items[current_index] = (
                    items[current_index],
                    items[boundary],
                )

        # Move the pivot immediately after the smaller-value partition.
        pivot_index = boundary + 1
        items[pivot_index], items[high] = items[high], items[pivot_index]

        return pivot_index

    def sort(low: int, high: int) -> None:
        """Recursively sort the section from index low through index high."""

        # Stop when the section contains zero or one element.
        if low >= high:
            return

        # Partition the current section around a pivot.
        pivot_index = partition(low, high)

        # Recursively sort the elements before and after the pivot.
        sort(low, pivot_index - 1)
        sort(pivot_index + 1, high)

    # Sort the complete copied list.
    sort(0, len(items) - 1)

    return items


def measure(
    algorithm: Callable[[List[int]], List[int]],
    data: List[int],
    repeats: int = 3,
) -> tuple[float, float]:
    """Measure median execution time and peak memory for one algorithm."""

    execution_times_ms: List[float] = []
    peak_memory_kib: List[float] = []

    # Run each test more than once to reduce the effect of temporary system noise.
    for _ in range(repeats):
        # Begin tracking Python memory allocations.
        tracemalloc.start()

        # Record a high-resolution start time.
        start_time = time.perf_counter()

        # Run the selected sorting algorithm.
        result = algorithm(data)

        # Convert elapsed seconds to milliseconds.
        elapsed_ms = (time.perf_counter() - start_time) * 1000

        # Read the highest traced memory usage during this run.
        _, peak_bytes = tracemalloc.get_traced_memory()

        # Stop memory tracking before the next run.
        tracemalloc.stop()

        # Verify that the algorithm produced the correct result.
        if result != sorted(data):
            raise ValueError(f"{algorithm.__name__} returned an incorrect result.")

        execution_times_ms.append(elapsed_ms)
        peak_memory_kib.append(peak_bytes / 1024)

    # The median is less sensitive to an unusually slow or fast individual run.
    return (
        statistics.median(execution_times_ms),
        statistics.median(peak_memory_kib),
    )


def main() -> None:
    """Create datasets, run benchmarks, and save the results to a CSV file."""

    # A fixed seed creates the same random values each time the program runs.
    random.seed(532)

    # __file__ represents this Python script.
    # resolve().parent finds the folder that contains the script.
    # The CSV will therefore be saved beside this .py file on a Mac or any OS.
    script_folder = Path(__file__).resolve().parent
    output_path = script_folder / "benchmark_results.csv"

    # Store every benchmark result before writing the CSV file.
    results = []

    # Test several input sizes to observe how performance changes as n grows.
    for size in (100, 250, 500, 1000):
        # Create one random list for this input size.
        random_data = [random.randint(0, size * 10) for _ in range(size)]

        # Build the three required dataset arrangements.
        datasets = {
            "Random": random_data,
            "Sorted": sorted(random_data),
            "Reverse sorted": sorted(random_data, reverse=True),
        }

        # Run both algorithms on every dataset arrangement.
        for dataset_name, data in datasets.items():
            algorithms = (
                ("Merge Sort", merge_sort),
                ("Quick Sort", quick_sort),
            )

            for algorithm_name, algorithm_function in algorithms:
                median_time_ms, median_peak_kib = measure(
                    algorithm_function,
                    data,
                )

                result_row = {
                    "Algorithm": algorithm_name,
                    "Dataset": dataset_name,
                    "Size": size,
                    "Median time (ms)": round(median_time_ms, 3),
                    "Median peak memory (KiB)": round(median_peak_kib, 2),
                }

                results.append(result_row)
                print(result_row)

    # Open the CSV file and write all benchmark rows.
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print(f"\nBenchmark results saved to:\n{output_path}")


# Run main() only when this file is executed directly.
# It will not run automatically if another Python file imports these functions.
if __name__ == "__main__":
    main()
