# Legacy SD End-to-End Comparison

This directory contains the legacy stochastic decomposition implementation
and computational results reported in Appendix B.

- `src/` — Legacy SD source code and input instances.
- `output/single_iteration/` — Single-replication results.
- `output/30_iterations/` — Results from 30 replications with compromise decisions.
- `BUILD_COMMAND.txt` — Compilation command.
- `BUILD_LOG_REMOTE.txt` — Compilation log.

The legacy SD and GPU-SD experiments use different sampling schemes,
stopping criteria, and validation procedures. Their comparison provides
context for solution quality and computational effort.
