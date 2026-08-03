import csv
from decimal import Decimal
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest


RUNNER_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_scaling_benchmark.py"
SPEC = importlib.util.spec_from_file_location("run_scaling_benchmark", RUNNER_PATH)
assert SPEC is not None and SPEC.loader is not None
runner = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = runner
SPEC.loader.exec_module(runner)


class ScalingRunnerTests(unittest.TestCase):
    def test_csv_contract_has_only_benchmark_fields(self):
        self.assertEqual(
            runner.CSV_FIELDS,
            ("Implementation", "Device", "N", "M", "Time_ms", "Std_ms"),
        )

    def test_problem_sizes_obey_requested_bounds(self):
        self.assertEqual(runner.problem_sizes(100, 800), [100, 200, 400, 800])
        self.assertEqual(runner.problem_sizes(201, 799), [400])

    def test_problem_sizes_reject_empty_range(self):
        with self.assertRaises(ValueError):
            runner.problem_sizes(101, 199)

    def test_pool_size_uses_m_over_n_ratio(self):
        self.assertEqual(runner.pool_size(100, Decimal("0.1")), 10)
        self.assertEqual(runner.pool_size(100, Decimal("0.5")), 50)
        self.assertEqual(runner.pool_size(100, Decimal("1")), 100)
        self.assertEqual(runner.pool_size(100, Decimal("10")), 1000)

    def test_selected_set_and_ratios_write_compact_csv(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "results.csv"
            args = runner.build_parser().parse_args(
                [
                    "--sets",
                    "cpu",
                    "--max-n",
                    "200",
                    "--ratios",
                    "0.1",
                    "0.5",
                    "--output",
                    str(output),
                ]
            )
            original_run_one = runner.run_one
            runner.run_one = lambda benchmark_set, n, m: runner.Result(
                "PyTorch (Full)", "CPU", n, m, 1.25, 0.05
            )
            try:
                self.assertEqual(runner.run(args), 0)
            finally:
                runner.run_one = original_run_one

            with output.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.reader(stream))
            self.assertEqual(rows[0], list(runner.CSV_FIELDS))
            self.assertEqual([int(row[3]) for row in rows[1:]], [10, 20, 50, 100])

    def test_parse_c_timing(self):
        self.assertEqual(runner.parse_c_timing("Average time: 12.34 ms"), (12.34, 0.0))

    def test_parse_pytorch_timing_accepts_both_plus_minus_encodings(self):
        self.assertEqual(
            runner.parse_pytorch_timing("Full method: 12.34 ± 0.56 ms"),
            (12.34, 0.56),
        )
        self.assertEqual(
            runner.parse_pytorch_timing("Full method: 12.34 Â± 0.56 ms"),
            (12.34, 0.56),
        )


if __name__ == "__main__":
    unittest.main()
