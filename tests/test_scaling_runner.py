import csv
from decimal import Decimal
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock


RUNNER_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_scaling_benchmark.py"
SPEC = importlib.util.spec_from_file_location("run_scaling_benchmark", RUNNER_PATH)
assert SPEC is not None and SPEC.loader is not None
runner = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = runner
SPEC.loader.exec_module(runner)


class ScalingRunnerTests(unittest.TestCase):
    def test_sizes_ratios_and_csv_contract(self):
        self.assertEqual(
            runner.CSV_FIELDS,
            ("Implementation", "Device", "N", "M", "Time_ms", "Std_ms"),
        )
        self.assertEqual(runner.problem_sizes(201, 799), [400])
        self.assertEqual(runner.pool_size(100, Decimal("0.1")), 10)
        self.assertEqual(runner.pool_size(100, Decimal("10")), 1000)

    def test_compact_csv_honors_sets_limits_and_ratios(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "results.csv"
            args = runner.build_parser().parse_args(
                [
                    "--sets", "c", "cpu",
                    "--max-n", "400",
                    "--c-max-n", "200",
                    "--ratios", "0.1", "0.5",
                    "--output", str(output),
                ]
            )

            def fake_run(benchmark_set, n, m):
                implementation = "C Reference" if benchmark_set == "c" else "PyTorch (Full)"
                return runner.Result(implementation, "CPU", n, m, 1.25, 0.05)

            with mock.patch.object(runner, "build_c_binary"), mock.patch.object(
                runner, "run_one", side_effect=fake_run
            ):
                self.assertEqual(runner.run(args), 0)

            with output.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            c_sizes = sorted(
                {int(row["N"]) for row in rows if row["Implementation"] == "C Reference"}
            )
            cpu_sizes = sorted(
                {int(row["N"]) for row in rows if row["Implementation"] != "C Reference"}
            )
            ratios = {Decimal(row["M"]) / Decimal(row["N"]) for row in rows}
            self.assertEqual(c_sizes, [100, 200])
            self.assertEqual(cpu_sizes, [100, 200, 400])
            self.assertEqual(ratios, {Decimal("0.1"), Decimal("0.5")})
            self.assertEqual(len(rows), 10)

    def test_timing_parsers(self):
        self.assertEqual(runner.parse_c_timing("Average time: 12.34 ms"), (12.34, 0.0))
        self.assertEqual(
            runner.parse_pytorch_timing("Full method: 12.34 ± 0.56 ms"),
            (12.34, 0.56),
        )


if __name__ == "__main__":
    unittest.main()
