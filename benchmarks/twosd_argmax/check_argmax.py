#!/usr/bin/env python3
"""
Correctness gate for the twoSD argmax micro-benchmark.

Reads the `./bench_twosd_check --dump N M` stream on stdin and independently
recomputes, in NumPy, the score each scenario should argmax over:

    scores[n, m] = sigma_pib[m] - piCbarX[m] + dot(lambda[m], omega[n])

This is exactly the PyTorch operation (a dense GEMM + a per-dual constant + max),
so a PASS confirms the extracted C kernel computes the same math. Run BEFORE
trusting any timing.

Usage:
    make check && ./bench_twosd_check --dump 8 5 1 | python3 check_argmax.py
"""
import sys
import numpy as np

ATOL = 1e-6   # absolute tolerance (double vs double; FMA/contraction differences are ~1e-13)


def main() -> int:
    N = M = K = None
    lam = pib = pcb = None
    om = None
    c_istar, c_val = {}, {}

    for line in sys.stdin:
        t = line.split()
        if not t:
            continue
        tag = t[0]
        if tag == "DUMP":
            N, M, K = int(t[1]), int(t[2]), int(t[3])
            lam = np.zeros((M, K)); pib = np.zeros(M); pcb = np.zeros(M)
            om = np.zeros((N, K))
        elif tag == "LAMBDA":
            lam[int(t[1])] = np.array(t[2:2 + K], dtype=float)
        elif tag == "SIGMA":
            m = int(t[1]); pib[m] = float(t[2]); pcb[m] = float(t[3])
        elif tag == "OMEGA":
            om[int(t[1])] = np.array(t[2:2 + K], dtype=float)
        elif tag == "RESULT":
            n = int(t[1]); c_istar[n] = int(t[2]); c_val[n] = float(t[3])

    if N is None:
        print("FAIL: no DUMP header found on stdin", file=sys.stderr)
        return 2

    scores = om @ lam.T + (pib - pcb)[None, :]      # N x M
    py_istar = scores.argmax(axis=1)
    py_val = scores.max(axis=1)

    bad_val = bad_idx = ties = 0
    for n in range(N):
        if not np.isclose(py_val[n], c_val[n], atol=ATOL, rtol=0):
            bad_val += 1
            if bad_val <= 5:
                print(f"  value mismatch n={n}: C={c_val[n]:.10f} py={py_val[n]:.10f}")
        if py_istar[n] != c_istar[n]:
            # Acceptable only if it is a near-tie (two duals within tolerance).
            if abs(scores[n, py_istar[n]] - scores[n, c_istar[n]]) < ATOL:
                ties += 1
            else:
                bad_idx += 1
                if bad_idx <= 5:
                    print(f"  index mismatch n={n}: C={c_istar[n]} py={py_istar[n]} "
                          f"(gap={scores[n, py_istar[n]] - scores[n, c_istar[n]]:.2e})")

    ok = (bad_val == 0 and bad_idx == 0)
    print(f"{'PASS' if ok else 'FAIL'}: N={N} M={M} K={K} | "
          f"value_mismatches={bad_val} index_mismatches={bad_idx} near_ties={ties}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
