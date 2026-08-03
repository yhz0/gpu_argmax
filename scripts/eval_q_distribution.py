#!/usr/bin/env python
"""Evaluate the exact recourse cost Q(x̄, ω) over many i.i.d. scenarios at a fixed x̄.

This produces the per-scenario data behind manuscript Figure 2 (the SSN KDE of
Q(x̄, ω̃) with its heavy right tail). It is a *separate, manual* step from the solver:
it loads a fixed first-stage solution x̄ (the near-optimal incumbent saved by
``run_incumbent_benders_solver._save_incumbent``, dataset ``/solution/primal/x``), draws
a large fresh sample (the paper uses 2,000,000), and solves the exact second-stage LP for
each scenario via the parallel Gurobi worker pool — the same engine the control-variate
validator uses (``ControlVariateValidator._compute_exact_values`` → ``solve_batch``).

The exact LP path is deliberate: Figure 2 is the distribution of the *exact* Q, not the
GPU argmax approximation Q̂. Because it is 2M exact LP solves, this is an EXPENSIVE run and
is meant to run on the compute machine (Gurobi license + many cores), not locally — though
it is correct at any ``--num-scenarios`` for a smoke test.

Output: an HDF5 file with one dataset ``/q`` (float64, per-scenario Q; failed solves kept
as NaN so indices stay aligned) plus summary attributes. Plot it with
``scripts/plotting/plot_ssn_kde.py``.

Usage
-----
    uv run python scripts/eval_q_distribution.py \
        --config configs/ssn_config.yaml \
        --xbar-h5 ssn_incumbent.h5 \
        --num-scenarios 2000000 --seed 20240601 \
        --output q_ssn_2M.h5
"""

import argparse
import os
import sys

import numpy as np
import h5py

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir))
sys.path.append(PROJECT_ROOT)

from src.smps_reader import SMPSReader  # noqa: E402
from src.parallel_second_stage_worker import ParallelSecondStageWorker  # noqa: E402
from src.config_loader import ConfigLoader  # noqa: E402


def resolve_smps_paths(args) -> tuple[str, str, str, int, str]:
    """Return (core, time, sto, num_workers, instance) from --config or explicit flags."""
    if args.config:
        cfg = ConfigLoader.load_yaml_config(args.config)
        core = cfg["smps_core_file"]
        time_f = cfg["smps_time_file"]
        sto = cfg["smps_sto_file"]
        workers = args.num_workers or cfg.get("num_workers") or os.cpu_count()
        instance = args.instance or cfg.get("instance_name") or "instance"
    else:
        if not (args.core_file and args.time_file and args.sto_file):
            sys.exit("error: provide --config OR all of --core-file/--time-file/--sto-file")
        core, time_f, sto = args.core_file, args.time_file, args.sto_file
        workers = args.num_workers or os.cpu_count()
        instance = args.instance or os.path.basename(core).split(".")[0]
    return core, time_f, sto, int(workers), instance


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_argument_group("problem source (use --config OR the three file flags)")
    src.add_argument("--config", default=None, help="instance YAML (gives SMPS paths + num_workers)")
    src.add_argument("--core-file")
    src.add_argument("--time-file")
    src.add_argument("--sto-file")
    p.add_argument("--xbar-h5", required=True, help="HDF5 holding the fixed x̄")
    p.add_argument("--xbar-dataset", default="/solution/primal/x", help="dataset path for x̄ inside --xbar-h5")
    p.add_argument("--num-scenarios", type=int, default=2_000_000)
    p.add_argument("--seed", type=int, default=20240601)
    p.add_argument("--batch-size", type=int, default=100_000, help="scenarios solved per worker batch")
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--instance", default=None, help="label stored in the output (default from config)")
    p.add_argument("--output", required=True, help="output HDF5 path (e.g. q_ssn_2M.h5)")
    args = p.parse_args()

    core, time_f, sto, num_workers, instance = resolve_smps_paths(args)

    print(f"Loading SMPS instance '{instance}' ...")
    reader = SMPSReader(core_file=core, time_file=time_f, sto_file=sto)
    reader.load_and_extract()

    with h5py.File(args.xbar_h5, "r") as hf:
        if args.xbar_dataset not in hf:
            sys.exit(f"error: dataset {args.xbar_dataset} not found in {args.xbar_h5}")
        xbar = np.asarray(hf[args.xbar_dataset][:], dtype=np.float64)
    expected = len(reader.c) if reader.c is not None else len(reader.stage1_var_names)
    if xbar.shape[0] != expected:
        sys.exit(f"error: x̄ length {xbar.shape[0]} != first-stage dimension {expected}")
    print(f"Loaded x̄ ({xbar.shape[0]} first-stage vars) from {args.xbar_h5}")

    # Sample the FULL set in one seeded stream so the result is deterministic and
    # independent of --batch-size (sampling is global np.random based).
    np.random.seed(args.seed)
    N = args.num_scenarios
    print(f"Sampling {N:,} scenarios (seed={args.seed}) ...")
    rhs = reader.sample_stochastic_rhs_batch(num_samples=N)
    short_delta_r = reader.get_short_delta_r(rhs)
    del rhs

    q = np.empty(N, dtype=np.float64)
    worker = ParallelSecondStageWorker.from_smps_reader(reader, num_workers)
    print(f"Solving exact second-stage LPs over {num_workers} workers "
          f"in batches of {args.batch_size:,} ...")
    try:
        for lo in range(0, N, args.batch_size):
            hi = min(lo + args.batch_size, N)
            obj, *_ = worker.solve_batch(
                x=xbar,
                short_delta_r_batch=short_delta_r[lo:hi],
                nontrivial_rc_only=False,
            )
            q[lo:hi] = np.asarray(obj, dtype=np.float64)
            print(f"  [{hi:,}/{N:,}] done", flush=True)
    finally:
        worker.close()

    num_failed = int(np.count_nonzero(~np.isfinite(q)))
    mean, std = float(np.nanmean(q)), float(np.nanstd(q))
    print(f"Q over {N:,} scenarios: mean={mean:.6f}, std={std:.6f}, failed(NaN)={num_failed}")

    with h5py.File(args.output, "w") as hf:
        dset = hf.create_dataset("q", data=q, compression="gzip")
        dset.attrs["description"] = "per-scenario exact Q(x_bar, omega); NaN = failed LP solve"
        hf.attrs["instance_name"] = instance
        hf.attrs["num_scenarios"] = N
        hf.attrs["seed"] = args.seed
        hf.attrs["num_failed"] = num_failed
        hf.attrs["mean"] = mean
        hf.attrs["std"] = std
        hf.attrs["xbar_source"] = os.path.abspath(args.xbar_h5)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
