#!/usr/bin/env python3
"""Run the Table 1 argmax benchmarks and write one compact CSV.

Examples
--------
Run all three implementations with M/N = 0.1 through N = 12,800::

    uv run python scripts/run_scaling_benchmark.py --max-n 12800

Use different limits for the slow C reference and PyTorch columns::

    uv run python scripts/run_scaling_benchmark.py --max-n 1638400 --c-max-n 204800

Run only PyTorch CPU and GPU::

    uv run python scripts/run_scaling_benchmark.py --sets cpu gpu --max-n 1638400

Run a pool-size sweep at M/N = 0.1, 0.5, and 1::

    uv run python scripts/run_scaling_benchmark.py --max-n 12800 --ratios 0.1 0.5 1

The measured kernels still run in their existing child programs. Runner setup, CSV
writing, and output parsing therefore remain outside every timed region.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
import re
import subprocess
import sys
from typing import Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
C_DIRECTORY = PROJECT_ROOT / "benchmarks" / "twosd_argmax"
C_BINARY = C_DIRECTORY / "bench_twosd"
REPETITIONS = 5
CSV_FIELDS = ("Implementation", "Device", "N", "M", "Time_ms", "Std_ms")
PYTORCH_TIMING_RE = re.compile(
    r"Full method:\s*([0-9]+(?:\.[0-9]+)?)\s+\S+\s+"
    r"([0-9]+(?:\.[0-9]+)?)\s+ms"
)
C_TIMING_RE = re.compile(r"Average time:\s*([0-9]+(?:\.[0-9]+)?)\s+ms")


class BenchmarkError(RuntimeError):
    """Raised when a benchmark child process fails or emits no timing."""


@dataclass(frozen=True)
class Result:
    implementation: str
    device: str
    n: int
    m: int
    time_ms: float
    std_ms: float

    def csv_row(self) -> tuple[str, str, int, int, str, str]:
        return (
            self.implementation,
            self.device,
            self.n,
            self.m,
            f"{self.time_ms:.2f}",
            f"{self.std_ms:.2f}",
        )


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def positive_ratio(value: str) -> Decimal:
    try:
        parsed = Decimal(value)
    except InvalidOperation as exc:
        raise argparse.ArgumentTypeError("must be a positive decimal") from exc
    if not parsed.is_finite() or parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive decimal")
    return parsed


def problem_sizes(min_n: int, max_n: int) -> list[int]:
    """Return Table 1 sizes 100 * 2**k within the requested bounds."""
    if min_n > max_n:
        raise ValueError("--min-n cannot exceed --max-n")
    sizes: list[int] = []
    n = 100
    while n <= max_n:
        if n >= min_n:
            sizes.append(n)
        n *= 2
    if not sizes:
        raise ValueError("the requested range contains no Table 1 size (100 * 2**k)")
    return sizes


def pool_size(n: int, ratio: Decimal) -> int:
    """Convert an M/N ratio to an integer M, rounding half upward."""
    return max(1, int((Decimal(n) * ratio).to_integral_value(rounding=ROUND_HALF_UP)))


def parse_c_timing(output: str) -> tuple[float, float]:
    match = C_TIMING_RE.search(output)
    if not match:
        raise BenchmarkError("twoSD C benchmark emitted no 'Average time' value")
    return float(match.group(1)), 0.0


def parse_pytorch_timing(output: str) -> tuple[float, float]:
    match = PYTORCH_TIMING_RE.search(output)
    if not match:
        raise BenchmarkError("PyTorch benchmark emitted no 'Full method' timing")
    return float(match.group(1)), float(match.group(2))


def run_child(command: Sequence[str]) -> str:
    completed = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    output = completed.stdout + completed.stderr
    if completed.returncode != 0:
        detail = output.strip() or f"exit status {completed.returncode}"
        raise BenchmarkError(f"command failed: {' '.join(command)}\n{detail}")
    return output


def build_c_binary() -> None:
    run_child(("make", "-C", str(C_DIRECTORY)))
    if not C_BINARY.is_file():
        raise BenchmarkError(f"C benchmark was not produced at {C_BINARY}")


def run_one(benchmark_set: str, n: int, m: int) -> Result:
    if benchmark_set == "c":
        output = run_child((str(C_BINARY), str(n), str(m), str(REPETITIONS)))
        time_ms, std_ms = parse_c_timing(output)
        return Result("C Reference", "CPU", n, m, time_ms, std_ms)

    device = "cpu" if benchmark_set == "cpu" else "cuda"
    output = run_child(
        (
            sys.executable,
            str(PROJECT_ROOT / "run.py"),
            "benchmark",
            "--n",
            str(n),
            "--m",
            str(m),
            "--device",
            device,
        )
    )
    time_ms, std_ms = parse_pytorch_timing(output)
    return Result("PyTorch (Full)", device.upper(), n, m, time_ms, std_ms)


def unique_in_order(values: Sequence[object]) -> list[object]:
    return list(dict.fromkeys(values))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--max-n",
        type=positive_int,
        required=True,
        help="default largest size for selected sets (sizes are 100 * 2**k)",
    )
    parser.add_argument(
        "--min-n",
        type=positive_int,
        default=100,
        help="smallest Table 1 size to run (default: 100)",
    )
    for benchmark_set in ("c", "cpu", "gpu"):
        parser.add_argument(
            f"--{benchmark_set}-max-n",
            type=positive_int,
            default=None,
            help=f"override --max-n for the {benchmark_set} set",
        )
    parser.add_argument(
        "--sets",
        nargs="+",
        choices=("c", "cpu", "gpu"),
        default=("c", "cpu", "gpu"),
        help="implementations to run (default: c cpu gpu)",
    )
    parser.add_argument(
        "--ratios",
        "--ratio",
        nargs="+",
        type=positive_ratio,
        default=(Decimal("0.1"),),
        metavar="M_OVER_N",
        help="one or more M/N ratios (default: 0.1)",
    )
    parser.add_argument(
        "--output",
        default="scaling_results.csv",
        help="CSV path, or '-' for stdout (default: scaling_results.csv)",
    )
    return parser


def run(args: argparse.Namespace) -> int:
    benchmark_sets = unique_in_order(args.sets)
    ratios = unique_in_order(args.ratios)
    max_n_by_set = {
        benchmark_set: getattr(args, f"{benchmark_set}_max_n") or args.max_n
        for benchmark_set in benchmark_sets
    }

    if "c" in benchmark_sets:
        print("Building the twoSD C benchmark...", file=sys.stderr, flush=True)
        build_c_binary()

    if args.output == "-":
        output_stream = sys.stdout
    else:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_stream = output_path.open("w", newline="", encoding="utf-8")
    close_output = output_stream is not sys.stdout
    try:
        writer = csv.writer(output_stream)
        writer.writerow(CSV_FIELDS)
        output_stream.flush()

        for benchmark_set in benchmark_sets:
            sizes = problem_sizes(args.min_n, max_n_by_set[benchmark_set])
            for ratio in ratios:
                for n in sizes:
                    m = pool_size(n, ratio)
                    print(
                        f"Running {benchmark_set}: N={n}, M={m} (M/N={ratio})",
                        file=sys.stderr,
                        flush=True,
                    )
                    result = run_one(benchmark_set, n, m)
                    writer.writerow(result.csv_row())
                    output_stream.flush()
                    print(
                        f"  {result.time_ms:.2f} +/- {result.std_ms:.2f} ms",
                        file=sys.stderr,
                        flush=True,
                    )
    finally:
        if close_output:
            output_stream.close()

    if args.output != "-":
        print(f"Wrote {args.output}", file=sys.stderr)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return run(args)
    except (BenchmarkError, OSError, ValueError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
