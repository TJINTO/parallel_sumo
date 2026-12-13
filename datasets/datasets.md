# Input data

The [example network](../examples/data/network.net.xml) is a synthetic grid. Generate an equivalent network with SUMO 1.21.0 from the repository root.

```bash
netgenerate --grid --grid.x-number 6 --grid.y-number 2 --grid.length 350 --no-turnarounds true -o examples/data/network.net.xml
```

The included [route file](../examples/data/routes.rou.xml) contains 20 eastbound and 20 westbound departures four seconds apart, beginning at seconds 0 and 180 respectively. The two configurations use this same demand. No external OD data are required.

## Supplying an urban network

1. Provide a SUMO `.net.xml` file and a demand `.rou.xml` containing explicit `vehicle` entries with unique IDs and numeric departure times. Use a nested `route` element or a named route reference. Route edges must exist and form valid paths. Expand flows, trips and route distributions into vehicle routes first.
2. Copy [dynamic.toml](../examples/dynamic.toml) and edit the paths and partition count. Keep the input filenames distinct. Set a writable session root.
3. Run `parallel-sumo prepare` to inspect assignments in `sub_net_files/partition.json` before launching the workers. The requested number of partitions must lie between the number of connected components and the number of junctions.
4. Keep the same generated demand file and seed for comparisons. Avoid changing routes between static and dynamic runs.

The original six-network experiment files and their OD matrices are outside this distribution. The synthetic example exercises the code path and does not reproduce the paper's numerical results. Use data for which you have redistribution permission when sharing experiments.
