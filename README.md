To install:

CPU version:
```
uv pip install ".[cpu]"
```

GPU version:
```
uv pip install ".[cu126]"
```

To run:

see run.py.

To regenerate the Table 1 benchmark CSV through `N=12,800` with all three
implementations and the default `M/N=0.1` ratio:

```sh
uv run python scripts/run_scaling_benchmark.py --max-n 12800
```

Use `--sets c cpu gpu` to select implementations, `--ratios` for one or more
pool-size ratios, and `--output` to choose the CSV path. Per-set limits override
the global `--max-n`, so the asymmetric Table 1 ranges are also one command:

```sh
uv run python scripts/run_scaling_benchmark.py \
  --max-n 1638400 --c-max-n 204800 \
  --output table1.csv
```

For example, a CPU/GPU pool-size sweep is one command:

```sh
uv run python scripts/run_scaling_benchmark.py \
  --sets cpu gpu --max-n 12800 --ratios 0.1 0.5 1 \
  --output pool_sweep.csv
```
