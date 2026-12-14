"""Server correctness checks only. No benchmark timings or optimization runs."""

from contextlib import closing
from pathlib import Path
import sys

import h5py
import numpy as np
import scipy.sparse as sp
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.argmax_operation import ArgmaxOperation
from src.config_loader import ConfigLoader
from src.smps_reader import SMPSReader
from twosd_argmax import TwoSDArgmax


def check_selection(op, x, sample, pi, rc, C, r_bar, *, exact):
    # Independent direct evaluation in full row coordinates.
    rhs = np.broadcast_to(r_bar, (len(sample), len(r_bar))).copy()
    rhs[:, op.r_sparse_indices_cpu] += sample
    lb = op.lb_y_full[op.bounded_mask]
    ub = op.ub_y_full[op.bounded_mask]
    bound = -np.maximum(rc, 0) @ lb + np.maximum(-rc, 0) @ ub
    values = (rhs - C @ x) @ pi.T + bound
    reference = values.max(axis=1)
    winners = values.argmax(axis=1)
    idx, scores = op.find_optimal_basis_fast(x)
    subset = np.array([len(sample) - 1, 1, 0, 1])
    partial, selected, optimal = op.find_optimal_basis_with_subset(x, subset)
    np.testing.assert_array_equal(optimal, np.zeros(len(subset), dtype=bool))
    for label, rows, actual, ids in (
        ("full", np.arange(len(sample)), scores, idx),
        ("subset", subset, partial, selected),
    ):
        expected = reference[rows]
        if np.any(ids < 0) or np.any(ids >= len(pi)):
            raise AssertionError("Invalid zero-based pool index")
        error = np.abs(actual - expected)
        gap = expected - values[rows, ids]
        different = np.count_nonzero(ids != winners[rows])
        print(f"{type(op).__name__} {label}: max error {error.max():.3g}, "
              f"{different} different winners, max loss {gap.max():.3g}")
        if exact:
            np.testing.assert_array_equal(ids, winners[rows])
            np.testing.assert_array_equal(actual, expected)
        else:
            # SSN is degenerate. Different bases can attain the same value.
            tol = 1e-9 if isinstance(op, TwoSDArgmax) else 1e-3
            np.testing.assert_allclose(actual, expected, atol=tol, rtol=tol)
            np.testing.assert_allclose(values[rows, ids], expected, atol=tol, rtol=tol)

    alpha, beta = op.calculate_cut_coefficients(idx)
    expected_alpha = ((rhs * pi[idx]).sum(axis=1) + bound[idx]).mean()
    expected_beta = -(C.T @ pi[idx].mean(axis=0))
    np.testing.assert_allclose(alpha, expected_alpha, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(beta, expected_beta, atol=1e-5, rtol=1e-5)
    return idx, np.r_[alpha, beta]


def compare(ops, *args, exact):
    (first, cut1), (second, cut2) = [check_selection(op, *args, exact=exact) for op in ops]
    print(f"CPU/GPU winner differences: {np.count_nonzero(first != second)}, "
          f"max cut difference {np.max(np.abs(cut1 - cut2)):.3g}")
    if exact or np.array_equal(first, second):
        np.testing.assert_allclose(cut1, cut2, atol=1e-8, rtol=1e-8)


def check_synthetic():
    C = sp.csr_matrix([[1., 0.], [0., 1.], [1., -1.]])
    r_bar = np.array([1., 2., -1.])
    sample = np.array([[1., 0.], [4., 1.], [-1., -2.], [0., 3.], [2., 1.]])
    pi = np.array([[1., 0., 0.], [0., 0., 1.], [0., 0., 0.], [0., 1., -1.]])
    rc = np.array([[1., 0.], [0., -1.], [0., 0.], [0., 0.]])
    ops = [cls(NUM_STAGE2_ROWS=3, NUM_STAGE2_VARS=2, X_DIM=2, MAX_PI=3,
               MAX_OMEGA=len(sample), r_sparse_indices=np.array([0, 2]),
               r_bar=r_bar, sense=np.array(["="] * 3), C=C, D=sp.eye(3, 2),
               lb_y=np.array([1., 0.]), ub_y=np.array([4., 2.]),
               scenario_batch_size=2, device="cuda", enable_optimality_check=False)
           for cls in (ArgmaxOperation, TwoSDArgmax)]

    def add(op, i):
        vb = np.array([-(i // 2), -(i % 2)], dtype=np.int8)
        return op.add_pi(pi[i], rc[i], vb, np.zeros(3, dtype=np.int8))

    with closing(ops[1]):
        for op in ops:
            op.add_scenarios(sample)
            for i in range(3):
                if not add(op, i):
                    raise AssertionError("Unexpected duplicate")
            op.finalize_dual_additions()
        # Includes exact ties, a non-contiguous subset and a change of x.
        for x in (np.zeros(2), np.array([2., -1.])):
            compare(ops, x, sample, pi[:3], rc[:3], C, r_bar, exact=True)
        for op in ops:
            op.update_lru_on_access(np.array([2, 0, 0]))
            if add(op, 0) or not add(op, 3):
                raise AssertionError("Incorrect deduplication or replacement")
            op.finalize_dual_additions()
            np.testing.assert_array_equal(op.vbasis_cpu[1], [-1, -1])
        slots = [0, 3, 2]
        compare(ops, np.zeros(2), sample, pi[slots], rc[slots], C, r_bar, exact=True)


def check_ssn():
    cfg = ConfigLoader.load_yaml_config("configs/ssn_config.yaml")
    reader = SMPSReader(cfg["smps_core_file"], cfg["smps_time_file"], cfg["smps_sto_file"])
    reader.load_and_extract()
    np.random.seed(42)
    sample = reader.get_short_delta_r(reader.sample_stochastic_rhs_batch(32))
    ops = [cls.from_smps_reader(reader, 100, len(sample), device="cuda",
                                enable_optimality_check=False)
           for cls in (ArgmaxOperation, TwoSDArgmax)]
    with closing(ops[1]):
        for op in ops:
            op.add_scenarios(sample)
        with h5py.File(cfg["input_h5_basis_file"], "r") as f:
            x = f["solution/primal/x"][:]
            pi = f["solution/dual/pi_s"][:]
            rc = np.zeros((len(pi), ops[0].NUM_BOUNDED_VARS))  # solver warm start
            kept = []
            for i, (vb, cb) in enumerate(zip(f["basis/vbasis_y_all"], f["basis/cbasis_y_all"])):
                accepted = [op.add_pi(pi[i], rc[i], vb, cb) for op in ops]
                if accepted[0] != accepted[1]:
                    raise AssertionError("Pool membership differs")
                if accepted[0]:
                    kept.append(i)
        for op in ops:
            op.finalize_dual_additions()
        compare(ops, x, sample, pi[kept], rc[kept], reader.C, reader.r_bar, exact=False)


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemExit("Run on the CUDA server with the SSN warm start")
    check_synthetic()
    check_ssn()
    print("Matched selection checks passed")
