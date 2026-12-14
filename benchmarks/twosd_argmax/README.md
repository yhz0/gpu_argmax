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

## Matched SSN comparison for Appendix B

Run only on the Linux CUDA server. Use a single allocation for both runs, with
Gurobi licensed for the LP workers, GCC, Make and the repository CUDA environment.
From the repository root, build the library and prepare the initial SAA file.
Skip the SAA command if the intended SSN warm start already exists.

```sh
uv sync --extra cu126
make -C benchmarks/twosd_argmax shared
uv run --extra cu126 python run.py build_saa \
  --core-file smps_data/ssn/ssn.mps --time-file smps_data/ssn/ssn.tim \
  --sto-file smps_data/ssn/ssn.sto --num-scenarios 100 --random-seed 42 --num-threads 8
```

### Check before measuring

```sh
uv run --extra cu126 python benchmarks/twosd_argmax/check_matched.py
uv run --extra cu126 python -m pytest tests/test_argmax.py tests/test_lru.py \
  tests/test_incumbent_dual_cutoff.py tests/test_incumbent_output.py
```

Require the checks to pass. The synthetic case requires exact scores and first-slot
tie breaking, checks both signs of reduced costs, changes the decision and evicts
a basis. The small SSN case reports score errors, alternate winners and cut
differences. Review any differences before measuring. Distinct bases at equal
value can yield different cuts. Both checks use a direct NumPy reference.
These checks run in a separate process and supply no benchmark timings.

### Measure once

```sh
uv run --extra cu126 python benchmarks/twosd_argmax/run_matched.py logs/matched_ssn
```

Use a new output directory. The runner uses up to 192 CPUs in the affinity mask
for LP workers. Set `--workers N` to match the allocation if needed. Use one
thread per LP worker and one thread for the legacy C loop. Keep host RAM below
1.5 TB. At capacity the C delta rows and flags take about 78.1 GiB plus other
solver and worker allocations. The 24-hour estimate is for sizing only.
There is no timeout, timing pilot, replication or validation phase.

The runner saves the seed-42 array of 204,800 SSN deviations once. It checks
the sample and initial HDF5 hashes before each run, first GPU, then C. Each
run starts in a fresh process.
Both use 300 iterations, 2,048 systematic LP scenarios per iteration (three
passes), at most 1,024 new duals per iteration and 20,480 slots. The solver
retains its existing warm-start convention of zero initial reduced costs.

Only selection and its cache differ. Both use the existing GPU cut aggregation
and Python basis pool. PyTorch selection uses FP32 with the solver's TF32
setting. The serial twoSD path uses double precision, calls `calcDelta` once per
changed slot, recomputes the decision term per call and uses `computeIstar` for
each requested observation. Cache maintenance and transfers count toward argmax time.

### Reporting checklist

- Confirm both `gpu.jsonl` and `c.jsonl` have 300 iterations. Compare the input
  hashes, host, CPU affinity, workers, numerical settings, pool histories and
  final objectives in `gpu.json` and `c.json`. Each HDF5 file retains the incumbent
  and cuts. The last regularized objective precedes the final cut update. The
  incumbent model value follows it and has no proximal term.
- Report `total_s` from solver initialization through the final model evaluation,
  excluding common input preparation, result serialization and validation.
  Report `argmax_s` separately. It sums setup, batched dual updates, subset and
  full-sample selection with CUDA synchronization. The initialization breakdown
  is already included. Peak solver RSS is the Linux high-water mark. Tree RSS
  is sampled at iteration boundaries and can double-count shared pages.
- Use `speedups.json` for C/GPU ratios only after both runs complete. Label the
  end-to-end and argmax ratios separately. Record numerical discrepancies.
- Add this matched comparison alongside the original legacy results in Appendix B.
  Use only matched timings for the speedup. Verify Appendix B in the assembled
  submission PDF before finalizing the response to Comment 3.
