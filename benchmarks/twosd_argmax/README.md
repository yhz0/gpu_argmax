# twoSD argmax micro-benchmark (honest C baseline for Table 1)

A standalone, **CPLEX-free** benchmark that times the *real* USC `twoSD` argmax — the
same operation the PyTorch benchmark times — so that Table 1's "C baseline" reflects
production-grade decomposition code rather than a purpose-built micro-kernel.

It computes, for `N` scenarios against a pool of `M` dual vertices:

```
Q(omega_n) = max_m  pi_m^T ( r(omega_n) - Cbar x )     (the SD argmax)
```

via twoSD's own `calcDelta` (builds `pi^T (delta r)` for all M duals — genuine
scatter-gather) + `computeIstar` (the O(M) per-scenario argmax).

## Build & run

```sh
make                       # bench_twosd  (-O3 -march=native)
./bench_twosd 1000 100 5   # N M [reps]   -> prints "Average time: <ms>"

# correctness gate (run before trusting any timing):
make check                                         # bench_twosd_check (-O0, IEEE-faithful)
./bench_twosd_check --dump 8 5 1 | python3 check_argmax.py   # -> PASS
```

`gcc` + `make` + Python/NumPy only. No GPU, no CPLEX, no Gurobi. SSN-shaped constants
(`m_2 = 175`, `K = 86`) match `../argmax.c` and the PyTorch SSN benchmark.

## Provenance & license

- `stocUpdate.c`, `utility.c`, `utils.h`, `stoc.h`, `smps.h`, `prob.h` are derived from the
  **USC `twoSD`** distribution and are governed by **`LICENSE.USC`** (University of Southern
  California, **non-commercial** — *not* MIT). `stocUpdate.c` is copied with two solver-coupled
  functions excluded (`stochasticUpdates`, `computeMU`) and `#include <limits.h>` added; it is
  otherwise verbatim.
- `solver.h` is a minimal stub replacing the real CPLEX-dependent header.
- `bench_main.c`, `Makefile`, `check_argmax.py`, this `README.md` are new project code (MIT).

## Methodology & honesty notes

The benchmark is designed so every modeling choice biases toward a **conservative** (smaller,
honest) GPU speedup — never a strawman of the baseline.

1. **Times `calcDelta` + `computeIstar` together**, matching the PyTorch timed region which
   computes `pi^T (delta r)` (the GEMM) *inside* its measurement. Timing the argmax selection
   alone would omit the GEMM-equivalent work and make twoSD look artificially fast.
2. **The constant (bar) term is timed.** `piCbarX = pi^T Cbar x` is rebuilt over the M-dual
   pool once per rep *inside* the timed region, mirroring PyTorch computing its constant
   (`active_pi @ h_bar`, `Cx`) once per call. It is O(M·cntCcols), negligible vs the dominant
   O(M·N·K), but never hoisted out.
3. **Warm-reuse timing matches PyTorch, not `argmax.c`.** The pool and scenario buffers are
   built once and reused across reps (as PyTorch reuses resident tensors), so reps measure the
   steady-state kernel. This differs from `../argmax.c`, which regenerates data and pays a cold
   cache every rep — **do not naively compare the two C numbers** without accounting for this.
4. **δ is rebuilt every call by design.** This measures "argmax a *fresh* batch of N scenarios,"
   exactly matching PyTorch recomputing `scenario @ pi^T` each call. The M·N `expandVector` /
   `vXvSparse` operations equal what production twoSD's `calcDelta` does to build δ — faithful,
   not inflated. Production `twoSD` *amortizes* δ across SD iterations (its hot loop calls only
   `computeIstar` over cached δ), so this from-scratch number is a deliberately conservative
   accounting of the baseline.
5. **Kernel-only scope.** Synthetic random pools bypass twoSD's pool-build dedup
   (`calcLambda`/`calcSigma`/`newBasisType`); those costs lie outside *both* timed regions. This
   benchmarks the **argmax step** — the key part of an SD iteration — not a full iteration
   (LRU eviction, dual selection, cut calculation are excluded on both sides).
6. **Precision.** twoSD is inherently `double`; the PyTorch benchmark is `float32` (which favors
   PyTorch on memory bandwidth). The `check_argmax.py` gate is double-vs-double and validates the
   *math*, not the float32 path. The float64-PyTorch apples-to-apples column and the Table 1
   precision caption are produced in the later EXP pass on the GPU machine.

## Status

Local build + smoke + correctness only. Not yet wired into `../../scripts/run_scaling_benchmark.sh`
(PROJECT_ROOT auto-detect + new `C_BINARY` path) and not yet swept for the full Table 1 — those are
the EXP-campaign steps.
