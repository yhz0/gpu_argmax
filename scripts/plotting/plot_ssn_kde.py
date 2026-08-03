#!/usr/bin/env python
"""Plot the SSN recourse-cost KDE (manuscript Figure 2) from per-scenario Q values.

Reads the HDF5 written by ``scripts/eval_q_distribution.py`` (dataset ``/q`` = exact
Q(x̄, ω) over a large i.i.d. sample) and renders a kernel-density estimate showing the
distribution's heavy right tail. Prints the sample mean/std so they can be checked against
the manuscript (SSN: mean ≈ 9.90, std ≈ 18.99).

Uses ``scipy.stats.gaussian_kde`` (scipy is already a core dependency) so the figure can be
produced with only matplotlib added (``uv sync --extra plot``); seaborn is not required.

Usage
-----
    uv run --extra plot python scripts/plotting/plot_ssn_kde.py \
        --input q_ssn_2M.h5 --output ssn_kde.png
"""

import argparse
import os
import sys

import numpy as np
import h5py
from scipy.stats import gaussian_kde
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="HDF5 from eval_q_distribution.py (dataset /q)")
    p.add_argument("--dataset", default="q", help="dataset name inside --input")
    p.add_argument("--output", default="ssn_kde.png")
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--xmax", type=float, default=None, help="clip the x-axis (tail) at this value")
    p.add_argument("--bw", default=None, help="gaussian_kde bw_method (e.g. 'scott', 'silverman', or a float)")
    p.add_argument("--points", type=int, default=1000, help="number of x points to evaluate the KDE on")
    p.add_argument("--max-kde-samples", type=int, default=200_000,
                   help="subsample cap for the KDE fit (gaussian_kde is O(n) per eval point)")
    args = p.parse_args()

    with h5py.File(args.input, "r") as hf:
        if args.dataset not in hf:
            sys.exit(f"error: dataset '{args.dataset}' not found in {args.input}")
        q = np.asarray(hf[args.dataset][:], dtype=np.float64)

    q = q[np.isfinite(q)]
    if q.size == 0:
        sys.exit("error: no finite Q values to plot")
    mean, std = float(q.mean()), float(q.std())
    print(f"Q sample: n={q.size:,}, mean={mean:.6f}, std={std:.6f}, "
          f"min={q.min():.4f}, max={q.max():.4f}")

    # gaussian_kde cost grows with sample size; subsample for the density fit (the full
    # sample still sets the axis range and the printed statistics).
    bw = args.bw
    if bw is not None:
        try:
            bw = float(bw)
        except ValueError:
            pass  # keep as a method string ('scott'/'silverman')
    if q.size > args.max_kde_samples:
        rng = np.random.default_rng(0)
        q_fit = rng.choice(q, size=args.max_kde_samples, replace=False)
    else:
        q_fit = q
    kde = gaussian_kde(q_fit, bw_method=bw)

    x_hi = args.xmax if args.xmax is not None else float(q.max())
    xs = np.linspace(float(q.min()), x_hi, args.points)
    density = kde(xs)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(xs, density, linewidth=1.8, color="C0")
    ax.fill_between(xs, density, alpha=0.25, color="C0")
    ax.axvline(mean, color="C3", linestyle="--", linewidth=1.0,
               label=f"mean = {mean:.2f}")
    ax.set_xlabel(r"Recourse cost $Q(\bar{x}, \omega)$")
    ax.set_ylabel("Density")
    ax.set_title(r"Empirical distribution of $Q(\bar{x}, \tilde{\omega})$ (SSN)")
    ax.margins(x=0)
    ax.text(0.97, 0.85, f"n = {q.size:,}\nstd = {std:.2f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=9)
    ax.legend(fontsize=9, frameon=False)
    fig.tight_layout()

    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
