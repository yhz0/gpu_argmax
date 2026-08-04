# GPU Argmax

## Installation

The commands below use `uv`. Conda or `pip` may also be used with the
dependencies in `pyproject.toml`.

Install `uv` with either command:

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
python -m pip install uv
```

Install the CPU or CUDA environment:

```sh
uv sync --extra cpu
uv sync --extra cu126
```

Add `--extra plot` to install figure-generation dependencies. The reported
stochastic-decomposition runs used Gurobi 13.0.2; a working Gurobi license is
required. For another CUDA version or accelerator, install the PyTorch build
for that platform. PyTorch CPU uses Apple Accelerate on Apple silicon.

The Table 1 reference environment was:

| Component | Reference campaign |
| --- | --- |
| Operating system | Ubuntu 22.04.5 LTS |
| Python | 3.13.7 |
| PyTorch | 2.12.0+cu126 |
| CUDA used to build PyTorch | 12.6 |
| CUDA runtime | 12.8.93 |
| C compiler | GCC 11.4.0 |
| CPU BLAS | Intel oneAPI MKL 2024.2, OpenMP backend |
| CPU | Two AMD EPYC 9654 processors |
| GPU | One NVIDIA H100 80 GB HBM3 |

## Run an included instance

Run from the repository root. Set `NAME` to `ssn`, `cep`, `storm`, `20`, or
`baa99-20`, and set `THREADS` for the available CPU:

```sh
NAME=ssn
THREADS=8

uv run python run.py build_saa \
  --core-file "smps_data/$NAME/$NAME.mps" \
  --time-file "smps_data/$NAME/$NAME.tim" \
  --sto-file "smps_data/$NAME/$NAME.sto" \
  --num-scenarios 100 --random-seed 42 --num-threads "$THREADS"

uv run python run.py incumbent_benders \
  --config "configs/${NAME}_config.yaml"
```

The first command writes `${NAME}_100scen_results.h5`. The second writes
`${NAME}_incumbent.h5` and, when validation is enabled, a detailed
`logs/validation_${NAME}_<timestamp>.log` according to
`configs/${NAME}_config.yaml`.
For another instance, see
[`docs/adding_a_problem.md`](docs/adding_a_problem.md). Sample size, pool size,
and algorithm settings are problem and hardware dependent.

## Reproduce the manuscript results

### Table 1 and scaling figure

The reported data are in
`benchmarks/results/table1_karush_20260803.csv`.

```sh
uv run python scripts/run_scaling_benchmark.py \
  --max-n 1638400 --c-max-n 204800 \
  --output benchmarks/results/table1_reproduced.csv

uv run --extra plot python scripts/plotting/plot_scaling.py \
  --csv benchmarks/results/table1_karush_20260803.csv \
  --out benchmarks/figures/table1_scaling \
  --format both --no-extrapolate
```

### SSN recourse-cost distribution figure

```sh
uv run python scripts/eval_q_distribution.py \
  --config configs/ssn_config.yaml \
  --xbar-h5 ssn_incumbent.h5 \
  --num-scenarios 2000000 --seed 20240601 \
  --output benchmarks/results/q_ssn_2M.h5

uv run --extra plot python scripts/plotting/plot_ssn_kde.py \
  --input benchmarks/results/q_ssn_2M.h5 \
  --output benchmarks/figures/ssn_kde.png
```

The intermediate `q_ssn_2M.h5` file is generated on demand and is not included
in the archive. The rendered manuscript figure is included as
`benchmarks/figures/ssn_kde.png`.

### Appendix pool-size sweep

```sh
uv run python scripts/run_scaling_benchmark.py \
  --sets cpu gpu --min-n 25600 --max-n 25600 \
  --ratios 0.1 0.5 1 \
  --output benchmarks/results/pool_sweep_n25600_reproduced.csv
```

### Appendix legacy end-to-end comparison

The traditional-SD output used in the Appendix B comparison is archived under
[`benchmarks/legacy_end_to_end/output`](benchmarks/legacy_end_to_end/output).
See the accompanying
[`README`](benchmarks/legacy_end_to_end/README.md) for the artifact layout and
the limits of comparing this legacy end-to-end procedure with GPU-SD.

## Manuscript table and figure map

| Result | Command or source | Output |
| --- | --- | --- |
| Table 1 | `scripts/run_scaling_benchmark.py` | `benchmarks/results/table1_karush_20260803.csv` |
| Argmax scaling figure | `scripts/plotting/plot_scaling.py` with `--no-extrapolate` | `benchmarks/figures/table1_scaling.{pdf,png}` |
| Matrix-alignment schematic | Static figure | Manuscript figure source |
| Tables 2--3 | SMPS files; `run.py smps_reader` | Printed dimensions |
| Tables 4--9 | `run.py incumbent_benders` above | `benchmarks/results/gpu_end_to_end_logs/` |
| SSN distribution figure | `eval_q_distribution.py`, then `plot_ssn_kde.py` | `benchmarks/figures/ssn_kde.png`; intermediate HDF5 generated on demand |
| Appendix pool-size table | Pool-size command above | `benchmarks/results/pool_sweep_n25600_20260803.csv` |
| Appendix legacy end-to-end table | Archived traditional-SD runs | `benchmarks/legacy_end_to_end/output/` |

## License

This repository is distributed under the MIT License; see [`LICENSE`](LICENSE).
