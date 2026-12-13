# Reproducing a KLeiden run

This package ports the KLeiden path from the authors' research scripts and adds checks for connectivity, transfers and arrivals. The [paper](https://doi.org/10.1016/j.tre.2025.104625) describes the underlying optimization model. This guide describes the code shipped here.

## Algorithm and provenance

| Stage | Research source | Packaged implementation |
| --- | --- | --- |
| Logical partition | `k_leiden_ad2.py` | [kleiden.py](../src/parallel_sumo_open/kleiden.py) |
| Annealed boundary adjustment | `algorithm_v3.py` | [adjust_boundaries](../src/parallel_sumo_open/kleiden.py) |
| Edge ownership | `get_subnet_files.py` | [subnet.py](../src/parallel_sumo_open/subnet.py) |
| Segments | `get_sub_rou_files.py` and the MPI worker | [routing.py](../src/parallel_sumo_open/routing.py) and [worker.py](../src/parallel_sumo_open/worker.py) |
| Runtime redistribution | `dynamic_sim_v3.py` | [dynamic.py](../src/parallel_sumo_open/dynamic.py) |
| Transfers and completion | `simulation_v3.py` | [simulation.py](../src/parallel_sumo_open/simulation.py) and [transfer.py](../src/parallel_sumo_open/transfer.py) |

### Initial partition

1. Build an undirected junction graph from the ordinary SUMO edges. Count each vehicle at the origin junction of its first edge. Resolve named routes per vehicle.
2. Call Leiden CPM with resolution 0.01 and a maximum community size of `floor(number_of_nodes / k)`. The original call omits the edge-weight argument. Departure counts enter the boundary step. No round-robin fallback is used in this mode.
3. Merge the smallest community with its smallest adjacent community until exactly `k` remain. Community numbers are reassigned after a merge. The connected components of the input impose a lower bound on `k`.
4. Pick the adjacent pair with the largest gap in departures. Stop when the gap is at most 10. Above that threshold, select a random boundary node with probability `exp(-gap / T)` and the heaviest boundary node otherwise. The temperature starts at 100 and cools by a factor of 0.95. This follows the original node selection rule. The configured seed initializes Leiden and a separate Python random generator.
5. Scan directed roads shorter than 100 m in network order. Move an endpoint when connectivity permits. Keep every partition nonempty and stop on a stable cut count. Check coverage, disjointness and connectedness. Write neighbor lists after adjustment.

The port bounds the original recursive adjustment loops and guards against empty communities. Ordering within a group can differ when a disconnected branch is moved. Compare the **set of junction IDs per rank**. Check `sub_net_files/partition.json` and `inputs/partitions_neighbors.json`. The prepared network copy is complete on each rank.

### Static and dynamic simulation

Both examples use the same initial KLeiden partition and the batched MPI runtime. A directed edge belongs to the partition of its origin. A route may have several segments. The worker adjusts short segment boundaries, then merges adjacent segments assigned to the same rank. A downstream acknowledgment follows an actual SUMO insertion. A waiting transfer retains its upstream vehicle to represent congestion.

The research v3 script contained a single hard-coded checkpoint. This port exposes a periodic check. An explicit `rebalance_interval` sets the warmup, check interval and minimum gap in simulation steps. In the example this value is 32. For each check the imbalance measure is the sum of absolute deviations from mean active vehicle count divided by total active count. The default threshold is 0.20.

The scheduler matches ranks with surpluses and deficits in rank order using the floor of the average active count. It assigns remaining route suffixes. Safety changes in this release include grouping eligible vehicles on one road, limiting a sender to 25% of its active fleet per check, checking destination occupancy, verifying the reconstructed pose, and rolling back failed preparation. A check may leave a residual imbalance. Active-vehicle redistribution does not change the initial ownership of future departures. The experimental persistent ownership runtime is documented in [runtime.md](runtime.md).

## Verify results

Run the commands in the [README](../README.md) from a fresh checkout. For independent runs, record the git revision, Python and dependency versions, CPU model, MPI runtime, processor mapping, input checksums, seed and configuration. Keep the network and demand fixed across conditions.

| Session file | Interpretation |
| --- | --- |
| `session.json` | Local input paths, seed, method, rank count and scheduler options |
| `sub_net_files/partition.json` | Junctions and departure counts per rank |
| `outputs/summary.json` | Last run's terminal counts, confirmed transfers and migration counters |
| `distributed_simulation_res_data.csv` | Trajectories from the ordinary pipeline, grouped by rank |
| `outputs/comparison.json` | All timing repetitions and per-repetition travel-time metrics from `compare` |
| `outputs/trips-0.json` | Native and parallel departure and arrival clocks in seconds, indexed by vehicle ID for repetition zero |

The terminal audit checks each final segment against the requested vehicle ID and terminal road. Each intermediate arrival is excluded. A completed run can include SUMO teleports. The arrival check alone establishes neither trajectory fidelity nor the absence of teleports.

The comparison uses the same network, demand, vehicle types, one-second step and departure handling for both engines. It alternates the order of the two runs. Preloading the network, decomposing routes and loading demand happen before the timers start. The distributed timer starts after a barrier, includes insertion handling, terminal tracking, synchronization and online load balancing, and stops after global termination. The maximum elapsed time across ranks is used. The native timer covers stepping and event tracking until the demand clears. Neither timed run writes trajectories. Summaries and paired trips are written after timing.

Speedup is median native core time divided by median distributed core time. A trip duration is actual arrival time minus first actual departure time. Mean signed bias uses parallel minus native duration. The mean absolute error averages absolute paired differences. These diagnostics do not estimate the paper's full set of macroscopic errors.

## Scope of validation

The included grid is a smoke test. On a separate Nanjing network with 4,578 junctions and eight ranks, the port was checked against the original partition scripts with seed 42. All junction assignments matched for both 200 and 14,400 vehicles. In a separate 200-vehicle run both the static and dynamic paths recorded 200 correct terminal arrivals. These checks used Python 3.9, SUMO 1.21.0, igraph 1.0.0, leidenalg 0.11.0 and MS-MPI. Platform, solver version, random seed and road order can affect the result.

The paper evaluates six networks. This release does not include the original OD matrices, machine calibration, automatic hardware-based selection of the optimal partition count, or scripts to regenerate all tables. Set the partition count explicitly. The examples exercise the algorithms and do not establish the paper's reported maximum speedup or error bounds.
