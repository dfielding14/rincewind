# Studies with Rincewind

For fits to UV absorption and inferred hydrogen columns, use the [CLASSY guide](classy/README.md). For simulations of expanding bubbles, follow the pilot below.

## Run the numerical pilot

The [convergence study](convergence.md) reports the measurements from 21 December 2026 and the proposed tests for dynamics, radiative losses and parcel cooling. The [timing experiments](CPU_SCALING.md) compare CPU and GPU performance over short intervals. This guide covers the pilot archives and how to repeat the calculations on Rusty.

## Adaptive stopping for the survey

The [survey driver](adaptive.py) advances winds with the same inflow, power and
speed together. Include both diffusivities at each resolution, with one
control name per inflow, diffusivity and numerical setup. The driver creates
the wind-off controls and can reuse them across powers and speeds. A small
example for an allocated worker follows.

```python
import numpy as np
from study.adaptive import run_family

settings = dict(sonic=.1, energy=30., speed=8., alpha=-2/3, n=128,
                inflow_cells=1, field_cells=1, cooling_cells=4, precursor_cells=2,
                parcel_edges=np.linspace(0., 256., 513))
winds = {f"s01-e30-v8-{tag}": (f"s01-control-{tag}", dict(settings, diffusivity=d))
         for tag, d in (("dm4", 1.e-4), ("dm3", 1.e-3))}
decision = run_family("output/adaptive-example", winds)
print(decision["action"], decision["end"], decision["reason"])
```

This example checks execution at low resolution. Use the survey mesh and
mass labels for science. Repeating the call resumes interrupted cases.
Keep the same inputs, solver, JAX version and case names. Choose parcel
edges that can cover the longest run before starting. The driver sets
the end time, interval count, and checkpoint location. It enables flux
budgets and defaults to 15-minute backup checkpoints between outputs.

The [stopping policy](stopping.py) uses $t_w=r_{\rm out}/v_w$ and a nominal
age $\max(6.25,t_w/4)$ rounded up to the output grid. For $r_{\rm out}=100$
the review ages in units of $R_\star/v_{\rm circ}$ are

| Wind speed | Shared comparisons | Nominal end | Maximum end |
| ---: | ---: | ---: | ---: |
| 2 | 3, 6.25 | 12.5 | 25 |
| 4 | 3, 6.25 | 6.25 | 12.5 |
| 8 | 3, 6.25 | 6.25 | 12.5 |

* **Stop early** at 6.25 only if every wind is confined through that age.
  During the last time unit the exterior must be quiet relative to its
  control, with no exterior contact, active shock or new shock passages.
  Source fluxes and contact position must settle, the escaping flux
  fractions must stay below 1%, and wind accumulation inside the source
  must stay within 5% of the injection rate.
* **Extend once** at the nominal age if any wind has a recent front
  appearance, disappearance, reversal, sonic passage, shell transition,
  compression without a detected shock, unsettled source without a front,
  or a young postshock cohort needing follow-up. During steady expansion
  the [cooling fraction](../docs/outputs.md#which-hot-parcels-cooled) uses
  only parcels observed to shock age 0.75. The review reports younger
  candidates separately. Check `unresolved_at_cap` before interpreting a stop.
  A jump to the next mesh face can mimic a slowing shock. The policy
  checks a drop in fitted radial speed against median shock speeds from
  the jump conditions. With missing speed data it requires a near stall
  or reversal.
* **Hold for review** takes priority. A disturbance reaching 80% of the
  outer radius, a parcel exiting, an outer flux discrepancy above 1%, or
  use of at least 95% of the mass label range stops the whole family
  from advancing. These checks cover the saved history at each review.
  They cannot interrupt an integration between reviews.

**Outer reservoir check.** The driver compares each wind profile with its
control at the same age and radii. A 1% change in density, pressure,
velocity (scaled by at least the circular speed) or wind fraction normally
counts as a disturbance. The final wind cell can be much wider than the
control cell. Its one-sided reconstruction can produce a small density
deficit even in undisturbed inflow.

The driver records that deficit separately only in a wider last cell
entirely beyond the 80% radius, with subsonic inflow, no wind tracer,
and a quiet neighbor, pressure and velocity. The control must also be
accreting. The deficit must be at most 2% at the wind centroid and at most
1% relative to the outermost control sample. These are survey tolerances.
The fields `edge_density_advisory_frames` and `edge_density_advisory_peak`
give the count and largest fractional deficit treated this way. Shock
positions, contact positions, parcel exits and boundary fluxes still
trigger holds independently.

Each review directory (`t3/`, `t6.25/`, etc.) contains full archives at
interval 0.0125 and a `*.decision.json` file per family. Each entry in
`reviews` corresponds to the same position in `cases`. Use the directory
for the comparison age with `study.analyze`. Slicing a longer archive's
profiles would leave future parcel events in the analysis. The thresholds
are survey heuristics. A stop alone establishes neither convergence nor
permanent confinement.

## Read the pilot archives

Run the commands from the repository root with the CPU environment described below. The paths refer to the original CPU and GPU jobs. Substitute the corresponding directories for a new run. Each job stores completed cases as `.npz` files on Ceph. You can analyze these while the job advances the remaining cases.

```sh
base=/mnt/ceph/users/$USER/rincewind
output/cpu/bin/python -m study.analyze "$base/cpu-7757842" --json output/cpu-7757842.json
output/cpu/bin/python -m study.analyze "$base/gpu-7757839" --json output/gpu-7757839.json
output/cpu/bin/python -m study.benchmark "$base/cpu-7757842" "$base/gpu-7757839"
output/cpu/bin/python -m study.resolution "$base/cpu-7757842/s10-flat-n256-wind.npz"
output/cpu/bin/python -m study.parcel_peaks "$base/cpu-7757842"/s10-*-n256-*.npz
```

* [`study.analyze`](analyze.py) pairs winds and controls at the same resolution with matching inflow, transport, timestep policy, outputs and parcel edges. Signed differences use coarse minus fine. Radius errors are the 95th percentiles of absolute fractional differences where both grids detect the front. Check the unmatched outputs, gaps in shock passage times and flags alongside these percentiles. A small difference over a whole run can hide an error near collapse or reversal.
* [`study.benchmark`](benchmark.py) takes CPU then GPU directories. It checks source manifests and compares matched runs at the same resolution. Speedups above one favor the GPU.
* [`study.resolution`](resolution.py) measures the local spacing in a single archive. The fraction of warm gas radiation emitted below the resolution target uses the mesh at the end of each interval. Motion of the front makes this estimate uncertain. Missing shocks and zero denominators can leave quantities unmeasured.
* [`study.parcel_peaks`](parcel_peaks.py) selects initially cold ambient gas that crossed a detected shock and never entered the source. It measures the peak temperature and maximum displacement of those parcels. The two maxima can occur at different times.

**Shell resolution.** The summary flags a cold shell if its median width or its 10th percentile falls below four cells across outputs where it is present. The median can hide a thin shell during formation. Check the shell mass and contact radius on a finer grid even if the finder records every shock.

A wide shell can still have an unresolved inner temperature drop. When at least one cell per Field length is requested, the summary warns if the measured 10th percentile falls below one cell. Check `field_cells_p10` and `field_cells_p50` against the requested spacing even when the warning is absent. Both include inner crossings with cold gas outside the shell.

**Upstream sampling.** For $S=10$ winds, the JSON summary records outward shocks whose reported $T_{\rm pre}$ exceeds $1.5T_{\rm cut}$ while the initial temperature at the shock radius is at or below that threshold. The field `upstream` gives the number of checked outputs and lists `mismatches` with time, radius and two Mach numbers. `mach_from_initial` uses the measured shock speed and interpolates the initial gas velocity and temperature between cell centers. Compare with the matched control if the inflow has moved.

The same check at each parcel's first passage can catch crossings between outputs. The fields `checked_mass`, `mismatch_mass` and `eligible_mismatch_mass` give the total checked mass, the part with a discrepancy and the discrepant mass in the [cooling fraction](../docs/outputs.md#which-hot-parcels-cooled), all in $M_0$. Nearly every shock crosses the cooling layer, so the summary warns only if `eligible_mismatch_mass` exceeds 2% of the gas used for that fraction. This comparison leaves shock measurements and parcel selections unchanged.

**The original shock finder missed gas that cooled immediately.** A new analysis of the same archives cannot recover these passages. Use [`study.fronts`](fronts.py) to compare the recorded shock with the compression proxy and to see how much ambient mass in the cold shell lacks a recorded passage. This optional plot requires Matplotlib in the analysis environment.

```sh
uv pip install --python output/cpu/bin/python -c output/cpu.txt matplotlib
MPLBACKEND=Agg output/cpu/bin/python -m study.fronts "$base/cpu-7757842"/s10-flat-n*-wind.npz --out output/flat-front.png
```

## Reproduce the pilot

### Environment

In a fresh checkout on Rusty, create the GPU environment in `.venv` and the CPU environment in `output/cpu`. Both use the same [pinned versions](requirements-cu12.txt) of NumPy, SciPy, JAX and jaxlib. The CPU environment omits the CUDA packages. Keep the compiler and library modules consistent with Python.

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

### Cases and checks

The [pilot driver](pilot.py) checks for one JAX device on the requested backend with double precision enabled. It runs a 2,048-cell launch with $S=10$, $\mathcal E=30$, $\mathcal V=8$, $\alpha=0$ and $D=5\times10^{-5}$ for four output intervals through $t=0.01$. This check uses $(N_{\mathrm{in}},N_F,N_c)=(8,8,64)$ and 1,200 equal mass labels to $12M_0$. The event log records the check without a science archive. Both backends then run the [validation checks](../docs/validation.md) for heat transport, a Mach 3 shock, a radiative shell and fallback.

Both jobs start each resolution with the same flat cooling law.

| Workload | Shared | Additional pairs |
|---|---|---|
| CPU | $S=10$, $\alpha=0$ | $S=1$ and $10$, $\alpha=-2/3$ |
| GPU | $S=10$, $\alpha=0$ | $S=10$, $\alpha=+1/2$ |

For $N=256,512,1024,2048$, the driver pairs a wind with $\mathcal E=30$ and a control with $\mathcal E=0$. Both use $\mathcal V=8$, $f_p=0$, $D=10^{-3}$, zero constant and Spitzer conductivities, CFL 0.35 and 240 intervals through $t=3$. The wind requests $(N_{\mathrm{in}},N_F,N_c)=(N/256,N/256,N/32)$. The control sets $N_F=0$. The mass spacing is $0.01M_0$ with $M_0=\dot M_{\mathrm{cf}}R_\star/v_{\mathrm{circ}}$. We follow the first $16M_0$ at $S=10$ and $40M_0$ at $S=1$.

### Slurm and restarts

Submit [`pilot.sh`](pilot.sh) from the repository root with `gpu` or `cpu` as its first argument. Each submission requires separate approval. Both original jobs requested four CPU cores, 32 GiB of host memory and two hours. Job `7757839` used one full A100 on `gpu` with constraint `a100-80gb&rocky9`. Job `7757842` used `genx` with `rocky9`. Slurm logs and GPU telemetry sampled every ten seconds go to `output/`.

The default Ceph directory is `/mnt/ceph/users/$USER/rincewind/<backend>-<job ID>`. The current driver keeps [checkpoints](../docs/running.md) in a subdirectory named after each case. It verifies the ZIP checksums of a temporary archive before renaming it to `.npz`. Once the archive exists you can remove that case's checkpoint directory.

After a time limit, pass the previous job's directory as the second argument to `pilot.sh`. The script checks the saved source hashes, skips completed cases and resumes from available checkpoints. The original pilot predates checkpointing and the change to the shock finder. Use a fresh directory for comparisons with the current code.

## Timing and fluxes

Each job's `events.jsonl` records the environment, setup through the first compiled output, synchronized advance time, archive costs and peak memory. Per-case `wall_s` excludes Python startup and device discovery. After a restart, `advance_s` includes the advance time saved by previous jobs and `wall_s` covers only the last job. The `advance_seconds` array gives cumulative advance time at each output. The optional `progress(t, steps, seconds)` callback runs on the host.

For a cost estimate, repeat matched cases and report the median and spread. Separate setup and compilation, advance, host transfers and compression. Record `seconds`, end-to-end time, physical time advanced per wall second, runs per device-hour, steps, substeps, retries, peak host and device memory, GPU utilization and bytes written. Bundle independent runs within an allocation. Stage histories on local scratch and retain verified archives on Ceph with the revision, settings, environment and device for each run.

The pilot sets `face_budgets=True`. [Flux integrals](../docs/outputs.md) point toward increasing radius in the order of the conserved variables. Accretion gives a negative inner mass flux. Recover the outer integral with `run["outward"] + run["inner_flux"]`. Powered winds also record `launch_flux` at the fixed face $R_\star$. The energy flux includes kinetic energy, enthalpy, gravitational potential energy and conducted heat.

Before writing a wind archive the pilot [checks](../rincewind/diagnostics.py) mass, total energy and wind mass inside the source at every output against injection, storage, boundary fluxes and radiation. It scales errors by the mass or mechanical energy injected over the full run. Radial momentum has additional geometric and gravitational sources.
