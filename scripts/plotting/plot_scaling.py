#!/usr/bin/env python
"""Plot the argmax scaling benchmark (manuscript Table 1) as a log-log time-vs-N figure.

Reads the *long-format* CSV produced by ``scripts/run_scaling_benchmark.sh``:

    Implementation,Device,K,N,M,Time_ms,Std_ms,Status,Notes

with one row per (implementation, device, problem size). Three series are expected:
``C Reference / CPU``, ``PyTorch (Full) / CPU`` and ``PyTorch (Full) / CUDA``.

By default it reads the shipped results bundle
``benchmarks/scaling_results_<ts>.tar.gz`` (member ``*/scaling_results.csv``) in memory,
so no extraction to disk is needed. Pass ``--csv`` to point at a re-generated CSV.

The C baseline is only measurable up to a modest N (the real twoSD argmax becomes hours/run
at large N); beyond the last measured point the C curve is **extrapolated** from a power-law
fit (cost is analytically O(M*N*K), i.e. O(N^2) at the benchmark's fixed M=N/10) and drawn
with a distinct dashed/hollow style + an explicit "extrapolated" legend entry. Measured and
extrapolated points are never styled identically.

Notes
-----
* The canonical figure for the paper uses the CSV regenerated on the paper's hardware
  (dual EPYC 9654 + H100) with the twoSD-C baseline; this script is source-agnostic so it
  plots whichever CSV it is given.
* ``i9_provisional_results.csv`` at the repo root is a *different-machine* (i9, no GPU)
  wide-format sanity check and is NOT consumed here.

Usage
-----
    uv run --extra plot python scripts/plotting/plot_scaling.py
    uv run --extra plot python scripts/plotting/plot_scaling.py --csv path/to/scaling_results.csv
"""

import argparse
import glob
import io
import os
import sys
import tarfile

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # headless / no display needed
import matplotlib.pyplot as plt  # noqa: E402

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir, os.pardir))
DEFAULT_TARBALL = os.path.join(
    PROJECT_ROOT, "benchmarks", "scaling_results_20250904_213046.tar.gz"
)


def load_csv(csv_path: str | None, tarball_path: str) -> pd.DataFrame:
    """Load the long-format scaling CSV from an explicit path or the shipped tarball."""
    if csv_path:
        df = pd.read_csv(csv_path)
    else:
        if not os.path.exists(tarball_path):
            sys.exit(f"error: tarball not found: {tarball_path} (pass --csv instead)")
        with tarfile.open(tarball_path, "r:gz") as tar:
            members = [m for m in tar.getmembers() if m.name.endswith("scaling_results.csv")]
            if not members:
                sys.exit(f"error: no '*/scaling_results.csv' member in {tarball_path}")
            buf = io.BytesIO(tar.extractfile(members[0]).read())
        df = pd.read_csv(buf)
    if "Status" in df.columns:
        df = df[df["Status"] == "SUCCESS"].copy()
    df = df.sort_values("N")
    return df


def series_label(impl: str, device: str) -> str:
    dev = "GPU" if str(device).upper() == "CUDA" else "CPU"
    name = str(impl).replace(" (Full)", "").strip()
    return f"{name} ({dev})"


def is_c_series(impl: str) -> bool:
    return str(impl).strip().upper().startswith("C")


def fit_power_law(n: np.ndarray, t: np.ndarray, mode: str) -> tuple[float, float]:
    """Return (a, b) for Time ~= a * N**b, fit in log10 space on measured points."""
    logn, logt = np.log10(n), np.log10(t)
    if mode == "n2":  # fix exponent at 2 (the O(N^2) analytic model at M=N/10)
        b = 2.0
        a = float(np.mean(logt - b * logn))
    else:  # free linear fit of log(t) on log(n)
        b, a = np.polyfit(logn, logt, 1)
    return 10.0 ** a, float(b)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default=None, help="path to a scaling_results.csv (overrides --tarball)")
    p.add_argument("--tarball", default=DEFAULT_TARBALL, help="results bundle to read if --csv not given")
    p.add_argument("--out", default=os.path.join(PROJECT_ROOT, "benchmarks", "figures", "table1_scaling"),
                   help="output path WITHOUT extension")
    p.add_argument("--format", choices=["pdf", "png", "both"], default="both")
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--fit", choices=["free", "n2"], default="free", help="C-baseline extrapolation fit")
    p.add_argument("--extrapolate-to", type=float, default=None,
                   help="max N for the extrapolated C curve (default: max N in the data)")
    p.add_argument("--no-extrapolate", action="store_true")
    p.add_argument("--no-errorbars", action="store_true")
    args = p.parse_args()

    df = load_csv(args.csv, args.tarball)
    if df.empty:
        sys.exit("error: no SUCCESS rows to plot")

    n_max = float(df["N"].max())
    extrap_to = args.extrapolate_to or n_max

    fig, ax = plt.subplots(figsize=(7, 5))
    markers = ["o", "s", "^", "D", "v"]

    for i, ((impl, device), g) in enumerate(df.groupby(["Implementation", "Device"], sort=False)):
        g = g.sort_values("N")
        n, t = g["N"].to_numpy(float), g["Time_ms"].to_numpy(float)
        std = g["Std_ms"].to_numpy(float) if "Std_ms" in g else np.zeros_like(t)
        label = series_label(impl, device)
        marker = markers[i % len(markers)]

        if not args.no_errorbars and np.any(std > 0):
            # clip the lower bar so Time - Std stays positive on a log axis
            lower = np.minimum(std, t * 0.999)
            line = ax.errorbar(n, t, yerr=[lower, std], marker=marker, capsize=2,
                               linewidth=1.5, markersize=5, label=label)
            color = line[0].get_color()
        else:
            (ln,) = ax.plot(n, t, marker=marker, linewidth=1.5, markersize=5, label=label)
            color = ln.get_color()

        # Extrapolate the C baseline beyond its last measured N.
        if is_c_series(impl) and not args.no_extrapolate and n.max() < extrap_to and len(n) >= 2:
            a, b = fit_power_law(n, t, args.fit)
            xs = np.geomspace(n.max(), extrap_to, 50)
            ys = a * xs ** b
            ax.plot(xs, ys, linestyle="--", linewidth=1.3, color=color, alpha=0.8,
                    label=f"{label} — extrapolated (∝ N^{b:.2f})")
            ax.plot([n.max()], [t[np.argmax(n)]], marker=marker, markersize=7,
                    markerfacecolor="none", markeredgecolor=color)  # hollow anchor
            print(f"[extrapolation] {label}: Time ≈ {a:.3e} * N^{b:.3f} "
                  f"(fit={args.fit}); {n.max():.0f} → {extrap_to:.0f}")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of scenarios, N")
    ax.set_ylabel("Argmax time (ms)")
    ax.set_title("Argmax scaling: C baseline vs PyTorch CPU/GPU (M = N/10)")
    ax.grid(True, which="both", linewidth=0.3, alpha=0.5)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    exts = ["pdf", "png"] if args.format == "both" else [args.format]
    for ext in exts:
        path = f"{args.out}.{ext}"
        fig.savefig(path, dpi=args.dpi, bbox_inches="tight")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
