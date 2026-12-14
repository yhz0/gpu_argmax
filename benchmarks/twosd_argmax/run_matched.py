"""Run the matched SSN pair once on a Linux CUDA server, from the repo root."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import logging
import multiprocessing
import os
from pathlib import Path
import platform
import resource
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
N, CAPACITY, BATCH, ITERATIONS = 204_800, 20_480, 2_048, 300
SEED = 42


def prepare(output, workers):
    import h5py
    import numpy as np
    from src.config_loader import ConfigLoader
    from src.smps_reader import SMPSReader

    config = ConfigLoader.load_yaml_config("configs/ssn_config.yaml")
    available = len(os.sched_getaffinity(0))
    if workers is None:
        workers = min(available, config["num_workers"])
    if not 1 <= workers <= available:
        raise ValueError(f"Choose 1 to {available} LP workers")
    config.update(MAX_OMEGA=N, NUM_SAMPLES_FOR_POOL=N, MAX_PI=CAPACITY,
                  num_lp_scenarios_per_iteration=BATCH, num_duals_to_add_per_iteration=1024,
                  lp_scenario_selection_strategy="systematic", max_iterations=ITERATIONS,
                  num_workers=workers, enable_validation=False)
    reader = SMPSReader(config["smps_core_file"], config["smps_time_file"], config["smps_sto_file"])
    reader.load_and_extract()
    with h5py.File(config["input_h5_basis_file"], "r") as f:
        meta = f["metadata"].attrs
        if meta["problem_name"] != "ssn" or meta["num_scenarios"] != 100:
            raise ValueError("Expected the SSN 100-scenario warm start")
        # The regular solver allows missing warm starts. This comparison requires one.
        shapes = {
            "solution/primal/x": (len(reader.x_indices),),
            "solution/dual/pi_s": (100, len(reader.row2_indices)),
            "basis/vbasis_y_all": (100, len(reader.y_indices)),
            "basis/cbasis_y_all": (100, len(reader.row2_indices)),
        }
        for key, shape in shapes.items():
            if f[key].shape != shape or not np.isfinite(f[key][:]).all():
                raise ValueError(f"Invalid warm start dataset {key}")
    output.mkdir(parents=True, exist_ok=False)
    np.random.seed(SEED)
    np.save(output / "sample.npy", reader.get_short_delta_r(reader.sample_stochastic_rhs_batch(N)))
    return config


def now():
    import torch
    if torch.cuda.is_initialized():
        torch.cuda.synchronize()
    return perf_counter()


def timed_argmax(base, times):
    def timed(phase, method):
        def measure(*args, **kwargs):
            start = now()
            result = method(*args, **kwargs)
            times[phase] += now() - start
            return result
        return measure

    class TimedArgmax(base):
        __init__ = timed("setup", base.__init__)
        add_scenarios = timed("setup", base.add_scenarios)
        find_optimal_basis_with_subset = timed("subset", base.find_optimal_basis_with_subset)
        find_optimal_basis_fast = timed("full", base.find_optimal_basis_fast)

        # Time a whole batch so CUDA synchronization never happens per dual.
        batch_start = None

        def add_pi(self, *args):
            if self.batch_start is None:
                self.batch_start = now()
            return super().add_pi(*args)

        def finalize_dual_additions(self):
            super().finalize_dual_additions()
            if self.batch_start is not None:
                times["updates"] += now() - self.batch_start
                self.batch_start = None

    return TimedArgmax


def run_one(backend, output, config):
    # Keep heavy imports out of spawned LP workers.
    import gurobipy as gp
    import h5py
    import psutil
    import torch
    from scripts.run_incumbent_benders_solver import BendersSolver
    from src.argmax_operation import ArgmaxOperation
    from twosd_argmax import TwoSDArgmax

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    config["incumbent_output_h5"] = str(output / f"{backend}.h5")
    base = TwoSDArgmax if backend == "c" else ArgmaxOperation
    process = psutil.Process()
    times = dict(setup=0., updates=0., subset=0., full=0.)
    argmax_cls = timed_argmax(base, times)

    class MeasuredSolver(BendersSolver):
        def _setup_problem(self):
            super()._setup_problem()
            if self.argmax_op.device.type != "cuda":
                raise RuntimeError("Both runs require CUDA for cut aggregation")
            self.initial_pool = self.argmax_op.num_pi
            self.initial_times = self.previous = times.copy()
            self.peak_tree_rss = 0

        def _log_iteration_data(self, metrics):
            super()._log_iteration_data(metrics)
            elapsed = {k: times[k] - self.previous[k] for k in times}
            self.previous = times.copy()
            rss = process.memory_info().rss
            for worker in process.children(recursive=True):
                try:
                    rss += worker.memory_info().rss
                except psutil.NoSuchProcess:
                    continue
            self.peak_tree_rss = max(self.peak_tree_rss, rss)
            row = dict(iteration=metrics["iteration"], pool=self.argmax_op.num_pi,
                       iteration_s=metrics["total_iteration_time"], argmax_s=elapsed,
                       master=float(metrics["cost_from_master"]), tree_rss_bytes=rss)
            print(json.dumps(row, allow_nan=False), file=log, flush=True)

        def _save_incumbent(self, last_regularized_objective, incumbent_model_value):
            self.total = now() - start
            if last_regularized_objective is None or incumbent_model_value is None:
                raise RuntimeError(f"Incomplete {backend} optimization or no final model value")
            super()._save_incumbent(last_regularized_objective, incumbent_model_value)

    with (output / f"{backend}.jsonl").open("x") as log:
        start = perf_counter()
        solver = MeasuredSolver(config, argmax_cls=argmax_cls, scenario_file=output / "sample.npy")
        try:
            solver.run()
        finally:
            if isinstance(solver.argmax_op, TwoSDArgmax):
                solver.argmax_op.close()
            if solver.parallel_worker is not None:
                solver.parallel_worker.close()

    with h5py.File(config["incumbent_output_h5"], "r") as f:
        master = f["master"].attrs
        objectives = {k: float(master[k]) for k in ("last_regularized_objective", "incumbent_model_value")}
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.machine())
    return dict(
        backend=backend, total_s=solver.total, argmax_s=sum(times.values()),
        components_s=times, initialization_s=solver.initial_times,
        initial_pool=solver.initial_pool, final_pool=solver.argmax_op.num_pi,
        peak_solver_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        sampled_peak_tree_rss_bytes=solver.peak_tree_rss,
        host=platform.node(), cpu=cpu, affinity=sorted(os.sched_getaffinity(0)),
        gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda, torch=torch.__version__,
        tf32_allowed=torch.backends.cuda.matmul.allow_tf32,
        selection_precision="float64" if backend == "c" else "float32",
        gurobi=gp.gurobi.version(), master_threads=solver.master_problem.model.Params.Threads,
        lp_threads=1, torch_threads=torch.get_num_threads(), sample_seed=SEED,
        c_selection_threads=1 if backend == "c" else None,
        config=config, **objectives)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for the sample, logs and results")
    parser.add_argument("--workers", type=int, help="LP workers (default: up to 192 allocated CPUs)")
    args = parser.parse_args()
    if not Path(__file__).with_name("libtwosd.so").is_file():
        parser.error("Build libtwosd.so with make shared first")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    config = prepare(args.output, args.workers)
    inputs = (args.output / "sample.npy", Path(config["input_h5_basis_file"]))
    runs = {}
    for backend in ("gpu", "c"):
        hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
        if runs and hashes != runs["gpu"]["input_sha256"]:
            raise RuntimeError("Matched inputs changed between runs")
        # A fresh interpreter per run includes CUDA startup and propagates failures.
        with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
            result = pool.submit(run_one, backend, args.output, config).result()
        result["input_sha256"] = hashes
        (args.output / f"{backend}.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        runs[backend] = result
    for key in ("affinity", "gpu", "master_threads", "initial_pool", "torch_threads", "tf32_allowed"):
        if runs["gpu"][key] != runs["c"][key]:
            raise SystemExit(f"Unmatched {key}. Withholding speedups.")
    ratios = {phase + "_speedup": runs["c"][phase + "_s"] / runs["gpu"][phase + "_s"]
              for phase in ("total", "argmax")}
    (args.output / "speedups.json").write_text(json.dumps(ratios, indent=2))
    print(ratios)


if __name__ == "__main__":
    main()
