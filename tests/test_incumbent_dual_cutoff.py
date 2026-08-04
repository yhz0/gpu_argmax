import logging
import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))

from scripts.run_incumbent_benders_solver import BendersSolver


class RecordingArgmax:
    def __init__(self):
        self.added_pi = []
        self.finalize_calls = 0

    def add_pi(self, pi, rc, vbasis, cbasis):
        self.added_pi.append(pi.copy())
        return True

    def finalize_dual_additions(self):
        self.finalize_calls += 1


def test_update_argmax_duals_excludes_improvements_below_cutoff():
    solver = BendersSolver.__new__(BendersSolver)
    solver.config = {
        "argmax_tol_cutoff": 1e-4,
        "num_duals_to_add_per_iteration": 4,
    }
    solver.logger = logging.getLogger("test_incumbent_dual_cutoff")
    solver.argmax_op = RecordingArgmax()

    pi_all = np.arange(8).reshape(4, 2)
    companion = np.arange(4).reshape(4, 1)
    score_improvements = np.array([1e-3, 1e-4, 9e-5, -1e-2])

    coverage_fraction, added_count, _ = solver._update_argmax_duals(
        pi_all,
        companion,
        companion,
        companion,
        score_improvements,
    )

    assert coverage_fraction == 0.5
    assert added_count == 2
    np.testing.assert_array_equal(solver.argmax_op.added_pi, pi_all[:2])
    assert solver.argmax_op.finalize_calls == 1
