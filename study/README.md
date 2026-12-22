# Running the Rincewind pilot

The [study design](../CONVERGENCE.md) specifies the tolerances and the physical comparisons. The two pilot jobs share the same solver, validation suite and smoke test. Each advances a series of wind/control pairs at 256, 512, 1024 and 2048 cells, subject to its wall clock limit. All pairs use $\mathcal E=30$ or zero, $\mathcal V=8$, $f_p=0$, $D=10^{-3}$, no Spitzer transport, CFL 0.35, 240 intervals through $t=3$, and $\Delta m=0.01M_0$. The $S=10$ pairs track the first $16M_0$ and the $S=1$ pairs the first $40M_0$. The launch smoke test uses the original README settings instead.

| Workload | Shared | Additional pairs |
|---|---|---|
| CPU | $S=10$, $\alpha=0$ | $S=1$ and $10$, $\alpha=-2/3$ |
| GPU | $S=10$, $\alpha=0$ | $S=10$, $\alpha=+1/2$ |

## Read results

Each allocation produces one directory on Ceph, named by backend and Slurm job ID. Each case writes a temporary file and verifies the ZIP checksums before renaming it to a completed archive. The solver keeps its state in memory until the run ends. An interrupted case must start again. The event log records setup through the first compiled output, synchronized advance time, archive costs, and the process memory high-water mark. Events for the smoke test are recorded without a science archive. The per-case wall time excludes Python startup and device discovery. Compare matched pairs at the same resolution and separate compilation from throughput. A single timing per device is preliminary.

From the repository root, use the CPU analysis environment. Replace the directory names as needed. These commands also work while a job is writing later runs.

```sh
base=/mnt/ceph/users/$USER/rincewind
output/cpu/bin/python -m study.analyze "$base/cpu-7757842" --json output/cpu-7757842.json
output/cpu/bin/python -m study.analyze "$base/gpu-7757839" --json output/gpu-7757839.json
output/cpu/bin/python -m study.benchmark "$base/cpu-7757842" "$base/gpu-7757839"
output/cpu/bin/python -m study.resolution "$base/cpu-7757842/s10-flat-n256-wind.npz"
```

The analyzer pairs identical ambient profiles, transport, clocks, output times and parcel edges at a common resolution. Differences use coarse minus fine. Radius errors are 95th percentiles on common detections. Read the counts of missing detections and gaps in parcel shock times alongside them. A global percentile can hide errors near shell formation or reversal. The warm-layer luminosity fraction below target uses the end-of-interval mesh, so rapid front motion introduces uncertainty. A missing shock or a zero denominator yields an unmeasured quantity. The analysis does not declare convergence automatically.

Use `study.benchmark` to compare matched device runs. A speedup above one favors the GPU. The first two arguments specify CPU and GPU directories in that order. Use `study.fronts` with Matplotlib to plot the recorded shock against the compression proxy, and the mass of ambient parcels in the cold shell with and without a recorded passage.

```sh
module load python/3.12.9
MPLBACKEND=Agg python -m study.fronts "$base/cpu-7757842"/s10-flat-n*-wind.npz --out output/flat-front.png
```

## Reproduce the environment

On Rusty with Python 3.12.9 and uv 0.7.13, the GPU environment is `.venv` and the CPU environment is `output/cpu`. To recreate them in a fresh checkout, use the same NumPy, SciPy, JAX and jaxlib pins in both. The CPU environment omits the CUDA plugins. Keep compiler and library modules consistent with the Python installation.

```sh
module load python/3.12.9 uv/0.7.13
mkdir -p output
uv venv --python "$(command -v python)" .venv
uv venv --python "$(command -v python)" output/cpu
grep -vE '^(nvidia-|jax-cuda)' study/requirements-cu12.txt > output/cpu.txt
uv pip install --python .venv/bin/python -r study/requirements-cu12.txt -e .
uv pip install --python output/cpu/bin/python -r output/cpu.txt -e .
output/cpu/bin/python -m unittest discover -s study -t .
```

The batch entry point is [pilot.sh](pilot.sh), with a single argument `gpu` or `cpu`. It requires a Slurm allocation and a separate approval for each submission. It expects 4 CPU cores, 32 GiB RAM and a two-hour limit. The GPU pilot also requires one full device. The original allocations use `gpu` with `a100-80gb&rocky9` and `genx` with `rocky9`. Slurm logs go to `output/` in the checkout. GPU telemetry is sampled every ten seconds.

## Extra solver measurements

The Python drivers accept `face_budgets=True`. All recorded fluxes are time integrals oriented toward increasing radius, ordered like the conserved variables. The inner flux is negative for accretion. The outer value is recovered from the net outward budget plus the inner flux. Powered winds have a fixed face at the source edge and record `launch_flux`, including gravitational potential and conducted heat. Before publishing each archive the pilot checks source mass, energy and wind mass at every output against injection, storage, boundary fluxes and radiation. Momentum has additional geometric and gravitational source terms.

To isolate temporal error, use `thermal_limit=.025` to halve both the rejection threshold and thermal target, or `subcycle_enabled=False` to force one global clock. Change one at a time at fixed output cadence and compare against a control with the same policy. The additional `advance_seconds` series gives cumulative synchronized advancement cost at each output. The optional `progress(t, steps, seconds)` callback runs on the host.

## CPU scaling

See [the Rusty results](CPU_SCALING.md) for the per-step timings, throughput ratios and recommendations.

[The CPU driver](cpu_scale.py) answers two questions. How quickly can one wind advance, and how many independent winds can the same 16 CPUs advance together? Use the 1, 2, 4, 8 and 16 core single-worker rows to answer the first. Compare the 16×1, 8×2, 4×4, 2×8 and 1×16 worker and core combinations for the second.

[The Slurm script](cpu_scale.sh) requests one shared Rocky 9 Rome node on Rusty's `genx` partition with one 16-core task, 64 GiB and a one-hour limit. It uses the pilot CPU environment. It stages the CPU pilot's `s10-flat-n1024-wind.npz` on local scratch for the optional shell test. The batch log records the node, CPU model, allowed CPU set and source hashes. Pass the path to the completed 1,024-cell archive as the first argument. For example, after approval, run `sbatch study/cpu_scale.sh "$base/cpu-7757842/s10-flat-n1024-wind.npz"` from the repository root, substituting the CPU pilot job ID. To run just the launch test in a suitable allocation, omit `--patch-archive` from the Python command.

Each layout gets fresh worker processes. Each worker sets a disjoint Linux CPU affinity mask before importing JAX and sets the OpenMP thread count to the size of its mask. XLA uses its default CPU threading policy. BLAS libraries are kept at one thread to avoid nested pools. The driver records actual process CPU seconds divided by elapsed seconds per worker. Allocated CPUs may be idle.

| Cells in wind | Launch end time | Cells in synthetic patch | Steps per patch repeat | Concurrent workers tested |
|---:|---:|---:|---:|---|
| 4,096 | 0.004 | 2,068 | 256 | 1, 2, 4, 8, 16 |
| 16,384 | 0.00025 | 8,212 | 128 | 1, 2, 4, 8, 16 |
| 65,536 | 0.000015625 | 32,788 | 32 | 1 |

- **Launch** runs the actual moving-mesh wind at the fiducial flat cooling settings of the pilot, including transport, feedback, face budgets and 1,600 parcel labels. The driver shortens the physical time interval at higher resolution to bound cost. The first of four intervals warms the executable. All workers then start together. The remaining three intervals form one timed window. Advance time excludes snapshot diagnostics. Elapsed throughput includes the work between the first and last measured callbacks. This measures early evolution only.
- **Patch** runs the FP64 split operator on a resampled portion of the 1,024-cell pilot shell at simulation time 0.5. It uses prescribed face motion and a small, fixed timestep. Three repeats start from the same state after compilation. The benchmark checks physical validity and mass and energy closure. It omits the adaptive timestep controller, full-domain mesh redistribution and parcel tracking. Never use the patch results for a physical convergence claim.
- The concurrent processes are independent copies with identical inputs to keep work comparable. Their synchronized throughput includes any waiting for the slowest worker. It excludes compilation and archive writes. The tests use a shared node so small timing differences merit a second measurement before choosing a production layout.

Read the completed rows at any time with the job ID in place of `JOBID`.

```sh
output/cpu/bin/python -m study.cpu_scale output/cpu-scale-JOBID.jsonl
output/cpu/bin/python -m unittest study.test_cpu_scale
```

`used` is average CPU cores consumed per worker. `speedup` divides the single-core advance time by the median worker advance time. Each patch worker uses the median of its three repeats. `windows/s` uses the total number of workers divided by the elapsed span from first start to last finish, taking the median span over patch repeats. `throughput_ratio` compares that rate to a lone one-core worker. `CHECK` suppresses both ratios when the baseline is unavailable, counts differ or end-state scalars differ beyond relative tolerance 1e-9 and absolute tolerance 1e-12. Comparisons apply only within the same workload and resolution. Raw records include interval timings, process CPU seconds, steps, peak resident memory, scalar checks and per-layout wall time including setup.

Plot the speedup and throughput ratios with the cluster's Matplotlib installation after collecting all layouts.

```sh
module load python/3.12.9
MPLBACKEND=Agg python -m study.plot_cpu_scale output/cpu-scale-JOBID.jsonl --out output/cpu-scale-JOBID.png
```

## A100 comparison at 65,536 cells

[The GPU benchmark](gpu_scale.py) calls the same `launch` and `patch` functions as the [CPU benchmark](cpu_scale.py) with a single worker. [The batch script](gpu_scale.sh) uses one A100 80 GB on Rusty's `gpu` partition, four host CPUs, 32 GiB host RAM and a 30-minute limit. Supply the CPU timing log followed by the same archive used for the CPU timing run. For example, after approval, run `sbatch study/gpu_scale.sh output/cpu-scale-7758312.jsonl "$base/cpu-7757842/s10-flat-n1024-wind.npz"` from the project root. Substitute the scaling and pilot job IDs for your runs.

The output file `output/gpu-scale-JOBID.jsonl` records each workload separately for each of three trials. Launch time per step divides the synchronized advance time by the accepted step count across the last three snapshot intervals. The shell test reports the median time per step over three reset windows of 32 dependent fine steps on 32,788 cells, including guards. Each trial warms both workloads before timing. Take the median of the three trial values for each workload. A speedup above one favors the GPU. Report a mismatch if the counts or checked scalars differ outside the tolerances used by the CPU benchmark. Neither measurement counts compilation or predicts the total number of steps through collapse.
