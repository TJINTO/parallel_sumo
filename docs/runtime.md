# Additional runtime options

These settings describe the corridor partitioner and subsequent runtime experiments. For the KLeiden release, use the [reproduction guide](reproduction.md).

Important fields:

- `network_file`: SUMO network XML
- `route_file`: route XML, or omit it and enable route generation
- `partitions`: number of distributed partitions / MPI ranks
- `session_root`: where prepared runs are materialized
- `partition_load_file` optionally supplies a JSON map of edge IDs to observed work
  (vehicle-seconds or calibrated CPU costs).
  Preparation uses these measurements to balance protected road and junction groups.
  Without this file, route counts and free-flow traversal times estimate the load.
- `mpi_args` optionally supplies launcher arguments as an array. For example,
  MS-MPI accepts `mpi_args = ["-affinity_layout", "seq:p"]`. Verify the mapping
  on the target machine: spreading ranks across physical cores can place some
  on slower efficiency cores on a hybrid CPU.

The default `neighbor_sync` runtime batches transfers per neighbor and simulation
tick, processes actual insertion ACKs before selecting the next source-lane head,
and checks global termination every 16 ticks. A blocked insertion keeps its source
vehicle on the road so the queue reaches upstream. The no-trajectory path reads
boundary-lane heads in batches and updates active vehicles from SUMO events;
teleports and collisions trigger a full vehicle-list refresh.

Set `PARALLEL_SUMO_RUNTIME_MODE=reference_legacy` or `staged_ack` to compare the
earlier protocols. Select `PARALLEL_SUMO_RUNTIME_MODE=persistent_regions` together
with `PARALLEL_SUMO_ENABLE_REBALANCE=1` to test persistent ownership migration.
This mode remains opt-in pending speed and traffic-accuracy validation. Eight MPI
ranks still mean eight SUMO engines. Connected road groups have a replicated,
versioned rank directory. A transaction
moves the complete group's active vehicles, scheduled departures and queued
incoming traffic. Subsequent inflow consults the committed directory. The source
is removed after destination pose verification at unchanged simulation time;
ordinary insertion ACKs remain deferred until an actual SUMO departure. When both
ends become local, redundant handoffs collapse and the surviving vehicle continues
inside its engine. Unsafe new stopping boundaries and spanning vehicles block a
move. Failed preparation or activation restores destination and retained guards.

This experimental mode currently requires routes without literal repeated edges
and zero/default departure position and speed (`departPos=base` is also accepted).
Unsupported requests fail before insertion; the older runtimes retain their
existing input support.

Before loading demand, connectors shorter than 15 metres and all their outgoing
continuations are placed in indivisible groups. The prepared partition map is the
seed; these connector groups may change its initial edge assignment. This prevents
an inter-rank guard on a connector shorter than a vehicle, where insertion waits
can deadlock. `PARALLEL_SUMO_REGION_MIN_BOUNDARY_LENGTH` sets this threshold.

With persistent ownership and migration enabled, the default
`PARALLEL_SUMO_REGION_POLICY=traffic` uses live group loads and original-route
inflow forecasts, including trips that start elsewhere. A common work scale
keeps OS scheduling jitter out of migration decisions. This assumes similar
processor performance across ranks. The earlier `elapsed` option uses measured
native step times and a controller cost gate. Both policies retain native
state, queue priority and rollback checks.

At the end of warmup, the traffic policy can join a busy two-way crossing
when the estimated reduction exceeds 1% of all cut visits. During the first
forecast horizon it also considers moving the busiest rank's approach to
the owner of a short receiving lane. These moves require short-entry demand
above 0.5% of cut visits and a net saving of at least half that demand.
Neither rule can raise the forecast peak load. Setting communication weight
to zero disables both rules. Regular balancing requires a peak reduction
and a group size of at least 1% of peak work. The prepared partition and
initial short-connector grouping remain unchanged.

Defaults are a 32-second warmup, checks every 64 steps, a 300-second
forecast horizon and 512-second residence/rejection cooldowns. Override with
`PARALLEL_SUMO_REGION_WARMUP`, `PARALLEL_SUMO_REGION_INTERVAL`,
`PARALLEL_SUMO_REGION_FUTURE_HORIZON`, `PARALLEL_SUMO_REGION_COMMUNICATION_WEIGHT`
(default 0.25), and `PARALLEL_SUMO_REGIONS_PER_RANK` (default 8 before connectivity
splits). Each communication phase uses one small collective batch by default.
SUMO teleports can skip boundary stops; virtual travel is therefore handed back to
the ownership boundary and queued normally downstream. Such recoveries are counted
separately and do not generate premature terminal arrivals or insertion ACKs.
Artificial boundary stops also honor the native `--time-to-teleport` waiting
timeout (normally 300 seconds): after continuous standstill, the upstream copy is
removed but its downstream insertion queue and pending ACK remain. Non-positive
native timeout disables this recovery. These `boundary_wait_recoveries` are
reported separately from SUMO-generated teleport events. This avoids turning an
ordinary congested junction into an indefinite planned stop. Regional ownership
uses SUMO's actual active-ID list so delayed removal events cannot hide a re-created
vehicle from migration planning.

In `persistent_regions`, each SUMO step starts with a fresh active-ID list.
Source removal updates that set locally. Late arrivals and migration attempts
trigger an additional read to reconcile vehicle lifetimes. With trajectories
disabled, only the selected boundary candidates and deferred guards need
sorting. The total tracked vehicle count still includes interior vehicles.
Vehicles in SUMO's native teleport buffer are checked separately because they
are absent from the visible active-ID list. Every group on their remaining route
is protected until they reappear or finish; changing that ownership while they
are hidden would let native virtual travel resume inside a foreign partition.
After a timed-out source becomes virtual, its old lane no longer blocks the next
physical head from requesting insertion. The destination retains both queued
records and admits each only when space permits.
Completed-transfer deduplication records are indexed by destination road group;
ownership transactions carry that group's records, rather than rebroadcasting
every completed handoff in the simulation.
Native virtual vehicles use SUMO's safe free-position insertion (`free`/`best`)
after a native teleport or the configured waiting timeout. An existing queued
copy is upgraded by a separate control message, without marking it inserted or
sending an ACK. Ordinary transfers continue to request position zero. Set
`PARALLEL_SUMO_REGION_NATIVE_FREE_INSERTION=0` only for the earlier entry-only
teleport comparison policy.

Explicitly selecting `neighbor_sync`, `staged_ack`, or `reference_legacy` retains
the older active-vehicle redistribution policy below for comparison.

Dynamic checks use engine CPU time with the batched runtime, and vehicle counts
when CPU measurements are unavailable. The defaults are a 300-step warmup,
300-step attempt cooldown, checks every 32 ticks, and a 20% imbalance threshold.
These are configurable through `PARALLEL_SUMO_REBALANCE_WARMUP_STEPS`,
`PARALLEL_SUMO_REBALANCE_GAP_STEPS`, `PARALLEL_SUMO_REBALANCE_CHECK_INTERVAL`, and
`PARALLEL_SUMO_REBALANCE_THRESHOLD`. `PARALLEL_SUMO_REBALANCE_MAX_FRACTION` limits
each source's migrating active vehicles (default 0.25; capped at 0.5).
An optional absolute JSON path in `PARALLEL_SUMO_REBALANCE_CPU_MODEL` supplies
nonnegative `vehicle_seconds`, `lane_seconds`, `distance`, and `edge_events`
coefficients fitted from observed engine CPU time (the vehicle base must be
positive). These estimate each road group's relative CPU work instead of assuming
every vehicle costs the same; migration budgets still count actual vehicles.

Only complete eligible road groups migrate. A destination must have no conflicting
active traffic, pending traffic, or loaded copy of a candidate. Preparation restores
position, speed, acceleration, type, speed factor, route progress and required
boundary stops without advancing simulation time. The source is removed only
after collective verification; a failed preparation rolls back the destination.
In the batched runtime the checkpoint runs after insertion ACK cleanup and before
new boundary requests, so a continuously busy road is not excluded merely because
its next handoff has already been registered. Synthetic migration departures are
tracked separately from original demand departures.
The reconstructed vehicle does not retain every internal following/lane-change
history or random-generator state, so dynamic mode remains a traffic approximation
whose accuracy should be measured on the target scenario.
