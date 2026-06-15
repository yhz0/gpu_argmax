# Provisional Table-1 reproduction on a consumer CPU (i9-14900KF, no GPU)

**Date:** 2026-06-15 · **Data:** `i9_provisional_results.csv` · **Status:** provisional / not for the paper as-is.

## Purpose
Sanity-check, on hardware we have locally, whether the dense-GEMM reformulation's advantage over
the C argmax survives away from the paper's server + GPU setup. This is **not** the production
Table 1 (no GPU here, different CPU); it is a portability/scaling check.

## Setup
- **Machine:** Intel i9-14900KF, 32 threads (WSL2, 15 GB RAM), **no GPU, no CPLEX, no Gurobi license**
  (Gurobi run in restricted mode for SSN read; `GRB_LICENSE_FILE` unset).
- **Problem:** SSN shape, `m_2 = 175`, `K = 86`, `M = N/10` (same aspect ratio as the paper).
- **Three implementations, same op (argmax of `pi^T (r - C x)` over the dual pool):**
  - `oldC` = the existing `../argmax.c` microkernel (float32, variable-part only, single-thread).
  - `newC` = our new `bench_twosd` (the real twoSD argmax; double; full scatter-gather + bars;
    single-thread). This is the honest D7 baseline.
  - `pytorch_cpu` = `run.py benchmark --device cpu` (dense GEMM via BLAS, 16 threads, float32,
    mean of 10 runs, no warmup — the paper's methodology).
- **Paper reference columns** (`paper_pytorch_cpu_ms_EPYC`, `paper_pytorch_gpu_ms_H100`) are the
  published Table 1 values (dual EPYC 9654 + H100), copied for comparison only.

## System information

| Component | Value |
|---|---|
| CPU | Intel Core i9-14900KF (native 8 P-cores + 16 E-cores; **32 logical CPUs** under WSL2 — `lscpu`: 16 cores/socket x 2 threads/core) |
| L3 cache | 36 MiB |
| Memory | 15 GiB RAM + 4 GiB swap |
| OS / kernel | Ubuntu 24.04.1 LTS on WSL2, kernel `6.18.33.1-microsoft-standard-WSL2` |
| Compiler | gcc 13.3.0 |
| Build flags | newC (twoSD): `-O3 -march=native`; oldC (`argmax.c`): `-O3 -march=native -ffast-math` |
| C threading | single-threaded (both C kernels) |
| Python | 3.13.13 (via uv 0.11.6) |
| PyTorch | 2.12.0+cpu |
| BLAS / parallel backend | Intel MKL 2024.2, MKL-DNN v3.11.2, ATen OpenMP backend |
| PyTorch threads used | **16** (`torch.get_num_threads()=16`, `mkl_get_max_threads()=16`; `OMP_NUM_THREADS`/`MKL_NUM_THREADS` not set) |
| GPU | none |
| Gurobi | restricted mode (SSN read only; `GRB_LICENSE_FILE` unset) |

> PyTorch-CPU ran on **16 threads** (torch's default heuristic) despite 32 logical CPUs being
> available; the paper's EPYC-9654 run used up to 96. The C baselines are single-threaded. This
> thread-count asymmetry is the main reason the i9 CPU-vs-CPU multiple is smaller than the paper's
> (see caveats). Numbers are wall-clock for the timed argmax kernel only, as emitted by each tool.

## How to reproduce
```sh
# C baselines:
make                                   # builds bench_twosd
cd .. && make                          # builds argmax_benchmark (old kernel)
# sweep both: ./argmax_benchmark N M 5  and  ./twosd_argmax/bench_twosd N M reps   (M=N/10)
# PyTorch-CPU (from gpu_argmax/):
env -u GRB_LICENSE_FILE uv run --extra cpu python run.py benchmark --n N --m M --device cpu
```
`newC` was measured up to N=25,600 and at N=102,400 (≈139 s, single-thread); the N=51,200 and
204,800 rows are **extrapolated** via the verified O(N²)-at-fixed-ratio scaling
(time ≈ 1.32e-5·N² ms; the extrapolated N=102,400 value matched the direct measurement to 0.9%).

## Findings — the speedup holds qualitatively
- **Crossover + widening gap reproduced** (CPU-only). C wins at small N (PyTorch has a ~3–5 ms
  threading/dispatch floor); `newC` crosses over by N≈800, and from N≥3,200 PyTorch-CPU pulls away
  with the gap growing monotonically: **8× → 217×** (`newC/pytorch_cpu`), and **≈1× → 26×** vs `oldC`.
- **Fairer baseline = larger win.** `newC` is ~8–9× slower than `oldC` (e.g. 2,143 vs 244 ms at
  N=12,800) — the intended D7 effect; it makes the reformulation's advantage bigger, not smaller.
- **Cross-hardware reproducibility (useful for the technical editor):** our i9 PyTorch-CPU lands within
  **1.1–1.3×** of the paper's EPYC numbers at every large N (e.g. 656 vs 589 ms at N=102,400).

## Honest caveats
- **The "orders of magnitude" headline is a GPU claim and is NOT tested here** (no GPU). Using the
  paper's GPU column as the GPU point, GPU-vs-`newC` would be ≈11,800× at N=204,800 — consistent with,
  but not a reproduction of, the paper.
- The i9's CPU-vs-CPU multiple is *smaller* than the paper's because its ~6 GHz single thread makes the
  serial C faster while only 16 BLAS threads (vs EPYC's 96) make PyTorch-CPU slower — both shrink the
  ratio. Direction is robust; magnitude is hardware-dependent.
- Small-N PyTorch is noisy (std 9–16 ms; cold first call, no warmup); ignore it for the conclusion,
  which lives at large N where the GEMM dominates.
