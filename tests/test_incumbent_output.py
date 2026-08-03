import logging
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))

from scripts.run_incumbent_benders_solver import BendersSolver


def make_solver(config):
    solver = BendersSolver.__new__(BendersSolver)
    solver.config = config
    solver.x_incumbent = np.array([1.0, 2.0])
    solver.logger = logging.getLogger("test_incumbent_output")
    return solver


def test_default_incumbent_filename_uses_core_problem_name(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    solver = make_solver({"smps_core_file": "smps_data/ssn/ssn.mps"})

    solver._save_incumbent()

    output = tmp_path / "ssn_incumbent.h5"
    assert output.exists()
    with h5py.File(output, "r") as hf:
        np.testing.assert_array_equal(hf["/solution/primal/x"][:], solver.x_incumbent)
        assert hf["/solution/primal/x"].attrs["problem_name"] == "ssn"


def test_explicit_incumbent_filename_takes_precedence(tmp_path):
    output = tmp_path / "chosen.h5"
    solver = make_solver({
        "smps_core_file": "smps_data/ssn/ssn.mps",
        "incumbent_output_h5": str(output),
    })

    solver._save_incumbent()

    assert output.exists()
