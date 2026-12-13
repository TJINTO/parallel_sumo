# KLeiden for distributed SUMO simulation

This repository contains the open-source implementation accompanying [A novel distributed parallel simulation method with dynamic partitioning using KLeiden-based community detection](https://doi.org/10.1016/j.tre.2025.104625), published in *Transportation Research Part E*, volume 207, article 104625 (2026).

KLeiden groups SUMO junctions into connected communities, adjusts their boundaries using departure counts and assigns each directed road to the rank that owns its origin. Each MPI rank loads the complete network in libsumo and simulates its share of the demand. The dynamic example redistributes eligible vehicles as the active load changes.

This release ports the research scripts into a Python package. It includes a synthetic example, static and dynamic runs, a single-engine comparison and tests. The [reproduction guide](docs/reproduction.md) identifies changes to the original scripts and the limits of the available experimental data.

## Install

Use Python 3.9 or later in a virtual environment with an MPI implementation and its matching `mpiexec` launcher on PATH. The validation environment used 64-bit Python 3.9, MS-MPI and SUMO 1.21.0. Install the project from the repository root.

```bash
python -m pip install .
python -c "import libsumo, igraph, leidenalg; from mpi4py import MPI; print(libsumo.getVersion(), MPI.get_vendor())"
```

Python dependencies include the SUMO engine, Python bindings and tools. MPI is a system dependency. Run these commands from a shell where the same Python environment is active on every rank.

## Run the example

The example contains 40 vehicles on a two-row grid. Departures switch direction halfway through the demand. Both configurations use the same initial partition and two MPI ranks.

```bash
parallel-sumo pipeline --config examples/minimal.toml --session-name static
parallel-sumo pipeline --config examples/dynamic.toml --session-name dynamic
```

Inspect `examples/runs/dynamic/outputs/summary.json`. Expect 40 terminal arrivals and zero missing, unexpected or duplicate arrivals. The summary also reports confirmed cross-rank transfers, load checks and vehicle migrations. The CLI exits with an error on a failed terminal check. Each session has a separate directory. Choose a new name on subsequent runs or omit `--session-name`.

To time single-engine and distributed SUMO without trajectory output, run the comparison separately.

```bash
parallel-sumo compare --config examples/dynamic.toml --repetitions 3 --session-name paired
```

Read `examples/runs/paired/outputs/comparison.json` for per-run counts, core times, trip errors and the ratio of median times. The example is small enough for a functional check. MPI overhead can dominate on this network.

## Use your own data

Copy [the dynamic configuration](examples/dynamic.toml), set the paths to a SUMO network and an explicit vehicle route file, then choose the number of partitions. Relative paths resolve from the TOML file. The [data guide](datasets/datasets.md) describes the supported XML.

- Use `partition_method = "kleiden"` to select the paper implementation. Both examples set this explicitly. Existing configurations that omit this key retain the later `corridor` method.
- Use `partition_seed = 42` for the reference seed. Set `enable_rebalance` to `false` or `true` for the static and dynamic comparisons.
- Set `rebalance_interval` to the desired number of one-second simulation steps between checks. The example uses 32 steps to exercise migration on the small grid.

For separate preparation and execution, use a new session name.

```bash
parallel-sumo prepare --config examples/dynamic.toml --session-name prepared
parallel-sumo run --session-dir examples/runs/prepared
```

## Tests and implementation

```bash
python -m pip install -e ".[dev]"
python -m pytest -q tests/test_kleiden.py
python -m pytest -q
```

The integration tests use MPI and SUMO. Some optional tests require external networks. See the [KLeiden implementation](src/parallel_sumo_open/kleiden.py), [dynamic scheduling](src/parallel_sumo_open/dynamic.py), [simulation loop](src/parallel_sumo_open/simulation.py) and [timing and accuracy evaluation](src/parallel_sumo_open/evaluation.py). Additional runtime experiments are documented [separately](docs/runtime.md).

## Citation and license

Hong Zhu, Xiaolong Xie, Keshuang Tang, Jialong Feng and Weixiong Rao (2026). A novel distributed parallel simulation method with dynamic partitioning using KLeiden-based community detection. *Transportation Research Part E: Logistics and Transportation Review*, 207, 104625. [DOI 10.1016/j.tre.2025.104625](https://doi.org/10.1016/j.tre.2025.104625).

See [CITATION.cff](CITATION.cff) for machine-readable citation details. The project code is released under the [MIT License](LICENSE). SUMO, the MPI implementation and other dependencies retain their own licenses.
