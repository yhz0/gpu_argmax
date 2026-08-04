# Canonical twoSD C argmax baseline for Table 1

A standalone, **CPLEX-free** benchmark that times the reference `twoSD` argmax — the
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
./bench_twosd_check --dump 8 5 1 | uv run python check_argmax.py   # -> PASS
```

`gcc`, `make`, and the repository's `uv` environment are sufficient. No GPU,
CPLEX, or Gurobi is used. SSN-shaped constants (`m_2 = 175`, `K = 86`) match
the PyTorch SSN benchmark.

## Implementation and license

The benchmark retains the reference `twoSD` computational path. In
`stocUpdate.c`, the solver-coupled functions `stochasticUpdates` and
`computeMU` are excluded and `<limits.h>` is included. `solver.h` is a minimal
stub replacing the CPLEX-dependent header. This benchmark is distributed under
the repository's MIT license.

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
3. **Warm-reuse timing matches PyTorch.** The pool and scenario buffers are built once and reused
   across reps (as PyTorch reuses resident tensors), so reps measure the steady-state kernel.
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
## Status

This directory is the definitive C baseline for the revision and is wired into
`../../scripts/run_scaling_benchmark.py`. The older `benchmarks/argmax.c` micro-kernel and its
pre-revision results are not used. The definitive Table 1 campaign was run on
Karush; its archived output is
[`../results/table1_karush_20260803.csv`](../results/table1_karush_20260803.csv).
