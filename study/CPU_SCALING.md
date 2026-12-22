# CPU scaling on Rusty

On 21 December 2026, Slurm job `7758312` ran on the shared AMD EPYC 7742 node `worker5012` using JAX 0.6.2 and FP64. Linux granted CPUs 82 and 86–100 across two NUMA domains. Each worker pinned itself to a disjoint CPU set before importing JAX. We set the OpenMP thread count to the number of assigned cores and limited BLAS to one thread per worker.

The launch test used the flat cooling wind from the [convergence pilot](README.md) with 1,600 parcel labels. We warmed up the solver for one output interval and timed the next three. The patch test used a resampled section of the 1,024-cell shell at $t=0.5$ with prescribed face motion and a fixed timestep. Each repeat started from the same state. We compared step counts and final scalar diagnostics across layouts, using relative and absolute tolerances of $10^{-9}$ and $10^{-12}$.

## One wind

Each entry is the speedup over one CPU core for the same workload and resolution. Values below 1 mean a slowdown. One-core times give the absolute scale. The first row of each pair uses the full launch algorithm. The second uses the split operator with resampled data from the cold shell of a 1,024-cell wind. Patch times use the median of three repeats.

| Wind cells | Test | One core, ms/step | 2 cores | 4 cores | 8 cores | 16 cores |
|---:|---|---:|---:|---:|---:|---:|
| 4,096 | Launch | 3.49 | 0.84× | 0.85× | 0.81× | 0.84× |
| 4,096 | Patch | 0.97 | 0.80× | 0.80× | 0.80× | 0.98× |
| 16,384 | Launch | 16.22 | 1.11× | 1.09× | 1.18× | 1.22× |
| 16,384 | Patch | 3.94 | 0.97× | 1.00× | 1.00× | 1.00× |
| 65,536 | Launch | 71.61 | 1.05× | 1.08× | 1.16× | 1.16× |
| 65,536 | Patch | 17.07 | 1.10× | 1.16× | 1.26× | 1.25× |

**Eight cores are worth testing for the most time-sensitive 65,536-cell runs.** They shortened launch steps from 71.61 to 61.85 ms and patch steps from 17.07 to 13.59 ms. The process used the equivalent of 2.61 and 2.80 busy cores respectively. Reserving eight cores costs 6.9 and 6.4 times as many allocated core-hours for the same work. Going from eight to sixteen cores changed both times by less than 0.5%, within the observed variation.

**At 16,384 cells the physical regime matters.** In CPU pilot `7757842`, the 1,024-cell flat cooling wind spent 98.5% of its advance time in output intervals averaging more than eight fine steps per coarse step. The 1,024-cell wind at $S=1$, $\alpha=-2/3$ took zero fine steps. A launch-only benchmark can overestimate the value of additional cores for the first workload. Measure the production configuration during actual shell evolution before estimating total wall time.

The timed launch windows contained 519, 132 and 33 accepted steps in ascending resolution order, all without subcycling. Treat the 65,536-cell measurement as a short sample. Variations in node load, memory locality and compilation can matter. These timings establish neither the resolution needed for convergence nor a CPU versus GPU crossover.

## Where additional CPU time goes

For the 65,536-cell launch window the process consumed 72, 162 and 198 CPU milliseconds per accepted step with 1, 8 and 16 cores. The corresponding advance times were 71.61, 61.85 and 61.75 milliseconds. Process CPU time includes host work between output callbacks. Extra CPU work and limited occupancy both constrain speedup. The measurements do not attribute time to specific functions.

For the 32,788-cell fine step, lowering `split_step` to CPU StableHLO in the pilot environment shows four calls to `lapack_dgtsv_ffi`. The two conduction stages on each side of hydrodynamics depend on each other. Each stage has one tridiagonal system with one right-hand side. [LAPACK DGTSV](https://netlib.org/lapack/double/dgtsv.f) uses forward elimination and back substitution. The per-cell hydrodynamics offers more parallel work, but reconstruction, interface fluxes, RK stages, and reductions to select or reject a timestep impose ordering. The patch test leaves out the moving mesh controller and parcel tracker and still reaches a plateau by eight cores. A time profile could separate solve cost, memory traffic, thread scheduling and synchronization.

## Independent winds on 16 cores

These are measured throughput ratios relative to one worker on one core. Each column uses the same total CPU allocation. All 23 layouts completed. All 75 workers matched the corresponding single-core step counts and scalar checks.

| Cells | Workload | 16 × 1 core | 8 × 2 cores | 4 × 4 cores | 2 × 8 cores | 1 × 16 cores |
|---:|---|---:|---:|---:|---:|---:|
| 4,096 | Launch | 12.08× | 5.58× | 3.24× | 1.56× | 0.84× |
| 4,096 | Patch | 14.10× | 5.58× | 3.20× | 1.48× | 0.98× |
| 16,384 | Launch | 8.24× | 5.41× | 4.10× | 2.11× | 1.22× |
| 16,384 | Patch | 11.21× | 5.27× | 3.76× | 1.84× | 1.00× |

Start the survey with **one pinned core per wind**. A 16,384-cell launch step took a median of 18.9, 21.7 and 31.2 ms on cores sharing a 16 MiB L3 cache with zero, one and three other benchmark workers. The shared node makes this an association. A controlled placement test on an exclusive node would be needed to isolate cache effects. Throughput here waits for the slowest participant, and the 65,536-cell case was tested only with a single worker.

## A100 at 65,536 cells

Rusty job `7758507` completed on `workergpu044` with one A100 SXM4 80 GB on 21 December 2026. The solver, CPU timing functions and patch input matched the CPU job's recorded hashes. GPU times are medians of three trials in FP64 after warm-up. The CPU comparison uses the fastest measured core count for each workload.

| Workload | A100 ms/step | Range across GPU trials | 1 CPU core ms/step | Fastest CPU ms/step | A100 speedup over fastest CPU |
|---|---:|---:|---:|---:|---:|
| 65,536-cell launch | 3.376 | 3.303–3.506 | 71.614 | 61.746 (16 cores) | 18.29× |
| 32,788-cell synthetic fine step | 1.519 | 1.512–1.656 | 17.070 | 13.588 (8 cores) | 8.95× |

The launch window contains 33 synchronized steps per trial with zero retries or fine steps. Each patch trial reports the median of three 32-step repeats. The counts matched and the largest relative differences among the checked end-state scalars were below 1e-12 for launch and 8e-11 for the patch. The timings exclude compilation. They favor an A100 for a time-sensitive 65,536-cell wind. Actual shell evolution, full-run speedup and the crossover resolution remain unmeasured.
