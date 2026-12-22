# Running the Rincewind pilot

The [study design](../CONVERGENCE.md) specifies the tolerances and the physical comparisons. The two pilot jobs share the same solver, validation suite and smoke test. Each advances a series of wind/control pairs at 256, 512, 1024 and 2048 cells, subject to its wall clock limit. All pairs use $\mathcal E=30$ or zero, $\mathcal V=8$, $f_p=0$, $D=10^{-3}$, no Spitzer transport, CFL 0.35, 240 intervals through $t=3$, and $\Delta m=0.01M_0$. The $S=10$ pairs track the first $16M_0$ and the $S=1$ pairs the first $40M_0$. The launch smoke test uses the original README settings instead.

| Workload | Shared | Additional pairs |
|---|---|---|
| CPU | $S=10$, $\alpha=0$ | $S=1$ and $10$, $\alpha=-2/3$ |
| GPU | $S=10$, $\alpha=0$ | $S=10$, $\alpha=+1/2$ |

## Read results

Each allocation produces one directory on Ceph, named by backend and Slurm job ID. Each case writes a temporary file and verifies the ZIP checksums before renaming it to a completed archive. Each case also keeps its [restart files](../README.md#continuing-a-stopped-run) in a folder of the same name, which you can delete once its archive exists. For a continued case, `advance_s` in the event log covers every job but `wall_s` only the last. The event log records setup through the first compiled output, synchronized advance time, archive costs, and the process memory high-water mark. Events for the smoke test are recorded without a science archive. The per-case wall time excludes Python startup and device discovery. Compare matched pairs at the same resolution and separate compilation from throughput. A single timing per device is preliminary.

From the repository root, use the CPU analysis environment. Replace the directory names as needed. These commands also work while a job is writing later runs.

```sh
base=/mnt/ceph/users/$USER/rincewind
output/cpu/bin/python -m study.analyze "$base/cpu-7757842" --json output/cpu-7757842.json
output/cpu/bin/python -m study.analyze "$base/gpu-7757839" --json output/gpu-7757839.json
output/cpu/bin/python -m study.benchmark "$base/cpu-7757842" "$base/gpu-7757839"
output/cpu/bin/python -m study.resolution "$base/cpu-7757842/s10-flat-n256-wind.npz"
output/cpu/bin/python -m study.parcel_peaks "$base/cpu-7757842"/s10-*-n256-*.npz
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
output/cpu/bin/python -m unittest discover tests
```

The batch entry point is [pilot.sh](pilot.sh), with the argument `gpu` or `cpu`. After a time limit, add the old job's directory as a second argument to continue there. It skips finished cases and stops if the code has changed. It requires a Slurm allocation and a separate approval for each submission. It expects 4 CPU cores, 32 GiB RAM and a two-hour limit. The GPU pilot also requires one full device. The original allocations use `gpu` with `a100-80gb&rocky9` and `genx` with `rocky9`. Slurm logs go to `output/` in the checkout. GPU telemetry is sampled every ten seconds.

## Extra solver measurements

The Python drivers accept `face_budgets=True`. All recorded fluxes are time integrals oriented toward increasing radius, ordered like the conserved variables. The inner flux is negative for accretion. Recover the outer value with `run["outward"] + run["inner_flux"]`. Powered winds have a fixed face at the source edge and record `launch_flux`, including gravitational potential and conducted heat. Before publishing each archive the pilot checks source mass, energy and wind mass at every output against injection, storage, boundary fluxes and radiation. Momentum has additional geometric and gravitational source terms.

To isolate temporal error, use `thermal_limit=.025` to halve both the rejection threshold and thermal target, or `subcycle_enabled=False` to force one global clock. Change one at a time at fixed output cadence and compare against a control with the same policy. The additional `advance_seconds` series gives cumulative synchronized advancement cost at each output. The optional `progress(t, steps, seconds)` callback runs on the host.
