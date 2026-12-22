# Rincewind convergence study on Rusty

**Decision to make.** For each physical regime, find the cheapest grid and timestep settings that reproduce the dynamics, the radiated energy and the fate of swept gas. Report a separate minimum for each of those three measurements. Use the most demanding one for runs that support all three claims.

The study started from revision `42c7e13`. The tolerances below are proposed science targets. See the [pilot instructions](study/README.md) for the runs, environment and analysis commands.

## Pilot results on 21 December 2026

The two-hour pilots completed 11 distinct wind and control pairs through $t=3$ out of 16 planned. Both reached their wall-time limit. The unfinished CPU wind at 2,048 cells and GPU wind at 1,024 cells have no restart files. The CPU completed the latter case. All four regimes have results at 256 and 512 cells.

For the three regimes also completed at 1,024 cells, the table compares 512 and 1,024 cells on CPU. Radius errors are the 95th percentile of absolute fractional differences at common detections across the whole run. The energy column compares cumulative wind radiation relative to the finer run.

| $S$ | $\alpha$ | Contact | Forward shock | Radiated energy |
|---:|---:|---:|---:|---:|
| 1 | $-2/3$ | 0.11% | 0.43% | 4.48% |
| 10 | 0 | 0.79% | 1.24% | 0.05% |
| 10 | $-2/3$ | 5.40% | 9.48% | 11.60% |

The negative-slope case at $S=10$ needs further refinement. In the flat case 18 outputs have a shock detection on only one grid, and both grids miss the late shock. The common-detection errors alone cannot establish convergence of parcel fates. The [65,536-cell benchmarks](study/CPU_SCALING.md) cover short timing windows only.

## What the initial mesh already tells us

The [mesh](rincewind/mesh.py) spends a finite number of faces on the initial cooling front. If that front lies inside the source, the powered grid can borrow only $N/8$ cells from the free wind. The wind-off control redistributes a different, stationary grid. This makes the initial resolution of the two runs unequal even at identical $N$ and `inflow_cells`.

I measured $\ell_{\rm in}/\Delta r$ in the cell containing the initial $T_{\rm cut}$ crossing, with $\ell_{\rm in}=|v|T_{\rm cut}/[(\gamma-1)\rho\Lambda(T_{\rm cut}^+)]$. These are initial samples of the nonconducting inflow, before the wind and heat transport turn on.

| $N$ | Requested $N_{\rm in}$ | $S=1$ wind | $S=1$ control | $S=10$ wind | $S=10$ control |
|---:|---:|---:|---:|---:|---:|
| 256 | 1 | 0.31 | 0.99 | 0.63 | 0.99 |
| 512 | 2 | 0.69 | 1.99 | 1.44 | 2.00 |
| 1024 | 4 | 1.50 | 3.99 | 3.21 | 4.02 |
| 2048 | 8 | 3.17 | 8.00 | 6.88 | 8.06 |
| 4096 | 16 | 6.58 | 16.03 | 14.38 | 16.14 |

Both columns of pairs use $\alpha=-2/3$. At $S=1$ the front sits at $0.414R_\star$. At fixed $N=2048$, requesting 8, 16 and 32 cells gives 3.17, 3.29 and 3.36 in the powered case. At $S=10$ the front is at $3.747R_\star$ and the same requests give 6.88, 7.19 and 7.38. With the eight-cell request, the $S=1$ wind instead gets 12.51 for $\alpha=0$ and 28.53 for $+1/2$. None of the $S=0.1$ profiles reaches the cutoff on the grid.

**Consequence.** Prioritize $S=1,\ \alpha=-2/3$ alongside the $S=10$ examples. If the answer is sensitive to the source front, compare a more concentrated source grid against a globally finer one. A higher requested target alone buys little here. Whether three, six or more cells suffice is a question for the evolutions.

## Which winds to run

Use the [draft](paper/wind.tex) and its [regime diagrams](paper/README.md) as hypotheses. Set $R_\star=v_{\rm circ}=\Lambda(T_{\rm vir})=1$, $r_{\rm in}=0.05$, $r_t=100$. Times are in $R_\star/v_{\rm circ}$ and masses in $M_0=\dot M_{\rm cf}R_\star/v_{\rm circ}$. The [driver](rincewind/bubble.py) recalculates $\dot M_{\rm cf}$ for every $(S,\alpha)$. Set **$f_p=0$, $D=10^{-3}$, constant and Spitzer conductivities zero** for the reference series. The README examples below use different transport.

| Order | $S$ | $\mathcal E$ | $\mathcal V$ | $\alpha$ | Test |
|---|---|---|---|---|---|
| A | 10 | 30 | 8 | $-2/3,0,+1/2$ | Drive through previously cold gas into a hot halo. Compare recooling with first cooling. |
| A | 1 | 30 | 8 | $-2/3$ | Test the poorly sampled inflow front inside the injection region. |
| B | 10 | 30 | 4 | all three | Compare to A at fixed power. Is the wind already losing its power at launch? |
| B | 0.1, 1 | 30 | 8 | 0 | Complete the three sonic radii for a flat cooling law. Include a hot subsonic exterior. |
| C | 1 | 0.3, 1, 3, 10 | 8 | 0 | Probe weak disturbances, confinement and sustained expansion. |
| C | 1 | 10 | 2 | 0 | Test a slow wind with five times the accretion rate in injected mass. |

**First runs.** Start A at 256 and 512 cells, four winds and four controls per level, 16 evolutions total. Check the diagnostics before adding 1024 and 2048, for 32 evolutions through A. Use $t_{\rm end}=3$ and 240 output intervals for A and B. For C start with $t_{\rm end}=10$ and 400 intervals.

Extend ambiguous cases with matched controls and the same output spacing. Reaching the time limit with the contact still expanding establishes only expansion over that interval. If the shock approaches the outer boundary, restrict the comparison to unaffected times. Changing $r_t$ also changes the inflow solution.

Scout B and C at two adjacent levels selected from A. Complete at least one three-level comparison per new regime and for every change in classification. Reuse a wind-off calculation across powers and speeds only with the same initial flow, physical transport, resolution, inflow focus, timestep policy, parcel edges and output times. Keep the changes from wind and control separately.

After establishing the resolution rules, the full survey crosses three sonic radii and three slopes with $\mathcal E\in\{0.1,0.3,1,3,10,30\}$ and $\mathcal V\in\{2,4,8\}$. That gives 162 thermal winds plus nine controls per common setup. Recheck a sample of the interior of each regime and every apparent transition one level finer.

### How to identify a regime

* **Launch.** For $S=10,\mathcal E=30$, the adiabatic source estimate gives $\chi_\star=(1.52,0.52,0.23)$ at $\mathcal V=4$ and $(245,33,7.5)$ at 8, in order of increasing slope. Check the signed mass, ejecta and energy actually crossing $R_\star$, source radiation and wind lost to the sink.
* **Forward shock.** On hot upstream gas, $J$ asks whether a jump shortens cooling. For an outward shock $\chi_{\rm fs}$ compares the predicted postshock cooling time to the expansion time. At the imposed $R_{\rm fs}=5,\ V_{\rm fs}=1,\ S=10,\ \alpha=0$ the draft gives $J=1.19$ and $\chi_{\rm fs}=0.53$. Measure both along the actual trajectory. For cold upstream gas, weak or absent jumps and stall, retain separate flags and use parcel histories. Add neighboring powers where the actual trajectories cross unity or where the fate changes.
* **Confinement.** The pressure-growth estimates at $\mathcal E=0.5$ and 5 assume retained fractions of 1 and 0.1 and shell growth at $\dot M_{\rm cf}$. Measure the first exterior contact maximum, return through $R_\star$, possible relaunch, shell centroid and net force. The shock can keep moving outward. Distinguish a wind that never emerges from one that falls back.

### Independent anchors and transport variations

1. Run [validate.py](examples/validate.py) on CPU and GPU. It tests transport, a Mach-3 shock, a radiative shell and fallback. For the uniform problem keep $\kappa=10^{-5}$, CFL 0.175, $t_{\rm end}=0.7$ and 700 intervals. Start at $N=128$, $(N_F,N_c)=(1,4)$ and double all three through 512 or 1024. Reproduce the 128-cell mean contact and shock powers 0.14261 and 0.30787 over $0.5<t\le0.7$ to 2% before measuring their drift with refinement.
2. Use [steady.py](examples/steady.py) for a steady hold and a 1% pulse, starting with short checks and reserving two advection times for selected cases. Include $S=0.1,1,10$ without conduction. For the paper's conducting controls, allow physical readjustment. At $S=1,\alpha=-2/3$ and $S=10,\alpha=0$, decrease $\mathcal E$ through $10^{-2},10^{-3},10^{-4}$ at $\mathcal V=8$. Compare absolute changes to the balanced zero-wind result at two resolutions. This measures the numerical offset introduced by the distinct control algorithm.
3. Reproduce the [parcel pilots](examples/parcel_plots.py) at $S=10,\mathcal E=30,\mathcal V=8$, all slopes, $D=5\times10^{-5}$, no Spitzer flux. Separately reproduce the [combined-transport example](README.md#dimensionless-winds) at $-2/3$ with the same $D$, Spitzer coefficient $2\times10^{-4}$ and $\phi=0.3$ at $t=2.1$, 80 intervals, $N_F=2$ at 256. To isolate Spitzer transport, repeat with that coefficient zero at identical numerical settings. Test the thinner interfaces on their own resolution ladders.
4. Revisit the [two fallback cases](README.md#does-the-grid-follow-a-stalled-wind) without transport, $\alpha=0,\mathcal V=2$. Use $(S,\mathcal E,f_p,t_{\rm end})=(0.1,4,0,10)$ and $(4,10,1,6)$. Start from 192 moving and 384 fixed cells, then double each. Compare local widths as well as return times. Without a physical diffusion scale, restrict claims to converged integral and dynamical quantities.

## Refinement and decision rules

Use CFL 0.35 for the cooling-flow ladder. Start with the following requests for moving, conducting winds. Hold the physical coefficients, domain, initial solution, parcel labels and snapshot times fixed down each column of comparisons.

| $N$ | `inflow_cells` | `field_cells` | `cooling_cells` | Nominal postshock cell budget |
|---:|---:|---:|---:|---:|
| 256 | 1 | 1 | 8 | 31 |
| 512 | 2 | 2 | 16 | 61 |
| 1024 | 4 | 4 | 32 | 122 |
| 2048 | 8 | 8 | 64 | 244 |
| 4096, selectively | 16 | 16 | 128 | 487 |

Use the same $N$ and inflow target for the paired control, with `energy=0` and `field_cells=0`. Fixed grids and nonconducting winds also require `field_cells=0`. This disables the two thermal trackers, so `cooling_cells` alone has no effect.

**Measure the spacing.** From `edges` and `q` evaluate cells per inflow length at the displaced front, per cold-edge Field length using the local pressure and effective conductivity, and per local shock-frame cooling length throughout the warm layer. Count cells between the two thermal edges and from the outer edge to the jump. Record the median, lower decile and fraction of radiation emitted in poorly sampled zones by phase. Save the distribution versus error so the study can infer a required number of cells per length. The mesh uses a Field-based spacing floor and rescales the entire postshock layer if it exceeds its budget. Record when either binds. Also check the source pressure scale height, gravity limiter and the 1,025-point reference density lookup against a denser profile near steep fronts.

**Separate the errors.** On the difficult source case and the $S=10$ shell case with the largest drift, repeat these comparisons near the candidate resolution.

1. At fixed $N$, halve and double each of $N_{\rm in},N_F,N_c$ independently. Match changes in $N_{\rm in}$ in the control. Check that achieved widths actually changed. If capped, compare 4096 cells with a narrower focus band or a larger source budget at fixed $N$, monitoring sink and free-wind resolution. The latter tests require a mesh option. A change in focus that leaves the spacing unchanged provides no convergence evidence.
2. Halve CFL to 0.175. Separately halve the thermal target and rejection limit from 0.045/0.05 to 0.0225/0.025. Compare subcycling with a forced common timestep through collapse. Use the Python options `thermal_limit=.025` and `subcycle_enabled=False` separately. Check the resulting step sizes and retry counts. Repeat with twice the output cadence since requested stops shorten steps. Keep each wind and control on identical output times within the test.
3. Double parcel sampling over the same mass range independently of $N$. The README pilot uses 1,200 labels to $12M_0$. At $\alpha=0$, the initial mass inside $5R_\star$ is **25.45, 8.12 and 2.88** $M_0$ at $S=0.1,1,10$ respectively, from $\int_{0.05}^{5}dr/|v|$. Size other runs to cover the estimated maximum swept radius, plus inflow over the run and a margin. Start with $\Delta m=0.01M_0$. Verify that the outermost labels remain unswept, then freeze that range for all resolutions. Match new arrivals by entry time. Cross-check mass labels with a few independently advected tracers in a mixing-sensitive case, which requires adding those tracers.

### What must agree

Compare common times and first outward passages at $2$ and $5R_\star$ where reached. Check the phase before collapse, onset, late evolution and any reversal separately. Plot profiles against distance from the contact and shock, conservatively rebinned onto common radial or mass bins. Use volume-integrated conserved quantities, time-integrated losses and event times to avoid mistaking a shifted narrow peak for a different shell.

Define shell onset as the first compressed cold band outside the source identified by `shell_bounds` that persists to the next output. Separately time the first cooling of initially hot swept gas. Recheck the onset at double cadence. Require a measured event or explicit absence in both runs and tabulate all intervals where only one run detects a shock or contact.

| Measurement | Proposed pass criterion between adjacent levels |
|---|---|
| Dynamics | Same emergence, shock, shell and fallback classifications. Within 2% for the 95th percentile of fractional radius differences in each phase and for maximum exterior contact radius. Within 5% for shell onset, turnaround and return times. Refine event sampling if its uncertainty approaches the tolerance. |
| Energy and momentum | Within 5% for cumulative radiative losses. For signed launch integrals and excess radiation, bound the change by 5% of the injected mass or mechanical energy in that window, as appropriate. Bound the ambient momentum error by 5% of swept mass times $v_{\rm circ}$. Use absolute errors against the inflow scale for vanishing wind or swept mass. |
| Composition and parcel fates | Within 5% for total shell mass. Compare component masses to within the larger of 5% of that component or 2% of swept mass. Within 0.05 absolute for first-cooling fractions. Begin with 0.1 dex bins in $\chi_{\rm fs}$, merge to at least 100 eligible equal-mass labels at both levels or flag insufficient coverage. Report eligible mass and also compare the same parcels across levels. |
| Integrity | Positive density, pressure and cell widths, bounded wind tracer, accepted thermal changes within the configured limit. Aim for each budget residual below $10^{-8}$ of the sum of absolute inventory and budget terms. Check energy errors against injected energy as well, especially for weak winds. |

**Adopt the middle level** of the cheapest triple $(N/2,N,2N)$ where both comparisons pass and differences decrease or are already below half tolerance. Require timestep, focus and parcel variations to change the relevant measurements by less than half their tolerances. If the classification changes or local scales stop improving, investigate that transition and refine again. Report unresolved intervals and upper limits for rare outcomes. Do not extrapolate a smooth second-order law across shocks.

### Diagnostics that protect the interpretation

* Use [parcel tracking](rincewind/parcels.py) to save the persistent [shock jump](rincewind/shock.py) as `shock_radius`. Compare jump speed with a local fit to its motion, flag missing passages between neighboring labels and compare swept mass with integrated `shock_mdot` during a single outward sweep. Check the contact only where it exists outside the source. The history `R_fs` is a compression proxy.
* Use $1.5T_{\rm cut}$ for parcel crossings. Separate gas cold before the shock, first cooling, reheating and recooling, gas exposed to the source, cold ejecta, delayed accretion, and wind-only versus control-only cooling. For the [efficiency plot](examples/parcel_plots.py), require hot upstream gas, finite $\chi_{\rm fs}$, no earlier cooling and a full 0.75 time units outside the source on the grid after passage. Flag same-step shock and cooling events. Compare radiation and entropy changes because expansion can cool gas too. The compressed `M_cold` history uses $1.2T_{\rm cut}$.
* Use [compare](rincewind/bubble.py) for excess radiation and ambient momentum on the grid. Use only level 0 of [history](rincewind/history.py) for whole-domain sums. Cross-check `dE_rad` against `radiated`. Report combined emission where contact and shock overlap, retaining missing partitions as unknown. Track `shell_radiated` increments with the moving edges.
* For launch efficiency, the pilot enables `face_budgets=True` to record both boundaries and the source face, including kinetic energy, enthalpy, potential and conductive heat. The saved `outward` combines both boundaries. For confinement, integrate the shell momentum balance and measure ram, thermal and gravitational terms through reversal. Inferring retained bubble power also needs energy and mass exchange across the moving shocked-wind boundaries, including pressure work. Whole-domain excess radiation cannot give that fraction.

## Rusty and the performance experiment

The current host `rustyamd2` is a Rocky 9 login node with two 16-core AMD EPYC 7302 CPUs, 503 GiB RAM and no accessible NVIDIA GPU. The default Python is 3.9.25. The `python/3.12.9` module has JAX 0.4.28, below the [package minimum](pyproject.toml) of 0.4.30. For production, use an isolated environment with pinned GPU-compatible JAX, jaxlib and CUDA dependencies. Verify the backend, driver, device model and actual FP64 arrays on the allocated host. The package enables x64 at import.

The inventory below comes from `sinfo`, `scontrol show partition` and `fi-slurm-limits`. Partitions overlap. The listed nodes include busy and unavailable machines. These counts describe installed configurations, with no forecast of wait times.

| Partition | Configuration at inspection | Use |
|---|---|---|
| `gpu` | 103 nodes. 34 with 4× A100 SXM4 80 GB, 2 A100 MIG nodes, 18 with 8× H100 PCIe, 24 with 4× H100 SXM5, 2 with 4× H200, 23 with 8× RTX PRO 6000 Blackwell. User limit 16 GPUs and 16 jobs. | First choice for independent full-GPU runs. Separate model and form factor in timings. |
| `gpuxl` | 51 nodes. 17 with 4× H100 SXM5, 2 with 4× H200 and 32 with 8× H200. User limit 32 GPUs and 12 jobs. | Reserve for a justified multi-GPU throughput test. The current solver advances one radial problem per call. |
| `gpupreempt` | Overlaps the two GPU pools. Slurm can requeue jobs. | Only for safely repeatable work. The solver saves the archive at the end and has no full restart. |
| `genx`, `gen`, `cca` | AMD Rome, AMD Genoa and Intel Ice Lake. Shared nodes on `genx`, exclusive on `gen` and `cca`. | Use `genx` for CPU benchmarks, controls and analysis. |
| `eval` | Two 8× AMD MI300 nodes and one 8× NVIDIA L40S node. | Optional portability tests with separate environments. |

These partitions report a seven-day maximum. The approved pilot requests **one full A100 on `gpu`, constraint `a100-80gb&rocky9`, four CPU cores, 32 GiB host RAM and two hours** (job 7757839). A matching CPU benchmark uses four `genx` cores, 32 GiB and two hours (job 7757842). A later comparison on one `h100-sxm5&rocky9` GPU may be worthwhile. Each submission requires separate approval.

1. Run the [2048-cell GPU launch check](README.md#before-a-long-gpu-run) with parcels and conduction, then the validation suite. Verify that CPU and GPU differences are small compared with the physics tolerances. Keep precision, stop times, code and diagnostics identical.
2. Time the full uniform collapse and a representative $S=10,\alpha=0$ pair through shell formation and the late phase. Begin at 256 and 1024, then 2048 as time permits. Include a stiff negative-slope case and a Spitzer case before budgeting the survey. Gather matched repeats and report median and spread. Separate setup and compilation, synchronized advance, host transfers, and archive compression. Record `seconds` and end-to-end time, physical time advanced per wall second, runs per device-hour, steps, substeps, retries, peak host and device memory, GPU utilization and bytes written.
3. The source alone imposes $\Delta t\le {\rm CFL}\,\Delta r_0/\mathcal V$ in [advance.py](rincewind/advance.py). For the $S=10$ log source, $\Delta r_0=0.05(20^{4/N}-1)$. At $N=2048,\mathcal V=8$, CFL 0.35 and $t_{\rm end}=3$, this requires **at least 233,706 synchronizations**. Cooling, motion and retries can add considerable cost. Estimate GPU-hours from full phase timings per case type and resolution, including unique controls and compile costs.
4. Profile [the compiled loop](rincewind/wind.py), mesh sorting and interpolation, and [implicit conduction](rincewind/physics.py). Each split step calls four tridiagonal solves with constant $D$ and six with Spitzer transport. Compare diagnostics off, parcels only, and parcels plus history at fixed output times. Crossings interrupt device batches and a new JIT closure is created per simulation. If these dominate, test buffered events and reuse of compiled functions with dynamic parameters. If devices are underused, benchmark small groups of similar cases per GPU against single-case execution, checking for divergent step counts, memory pressure and unchanged results.
5. Prioritize the [CPU scaling experiment](study/README.md#cpu-scaling) for the single survey. The 2,048-cell pilot used an average of 1.02 CPUs during a ten-second launch sample with four CPUs allocated. Test 1, 2, 4, 8 and 16 cores per wind through 65,536 cells. Use the shortest matched time per wind for individual expensive runs, and the highest aggregate throughput on a fixed CPU budget for the survey. Verify the selected settings through actual shell evolution before extrapolating from launch and synthetic patch timings. Defer a batched GPU implementation unless the economics of the survey change.
6. Bundle independent cases within allocations. Stage histories in local scratch and save verified archives and a manifest on Ceph. Record revision, numerical settings, environment and architecture per run. Deliver convergence curves, a regime-by-regime resolution table and a cost estimate for the full grid, with uncertain transition regions flagged for further refinement.

<details>
<summary>Reproduce the initial grid and parcel coverage checks on CPU</summary>

From the project root, run this snippet in the project environment with `JAX_PLATFORMS=cpu`. It constructs the initial profiles and meshes without evolving them. The table uses the cell containing the cutoff, with the inner cell chosen on an exact face.

```python
import numpy as np
from scipy.integrate import trapezoid
from rincewind.inflow import sonic_flow
from rincewind.mesh import grid
from rincewind.physics import Cooling, GAMMA

for S in (0.1, 1., 10.):
    for alpha in (-2/3, 0., 0.5):
        curve = Cooling.power_law(.5**(-alpha), alpha, .5*10**-1.5)
        profile, _, _ = sonic_flow(.05, 100., 1., S, curve)
        r = np.geomspace(.05, 5., 2001)
        print("S, alpha, M5/M0", S, alpha, trapezoid(-1/profile(r)[:, 1], r))
        tests = [(2048, 8)]
        if alpha < 0:
            tests = [(n, n//256) for n in (256, 512, 1024, 2048, 4096)]
            tests += [(2048, 16), (2048, 32)]
        for n, target in tests:
            counts = []
            for off in (False, True):
                x, rc, _ = grid(n, .05, 1., 100., profile, curve, target, False, off)
                if rc is None:
                    break
                rho, v, _ = profile(rc)
                length = abs(v)*curve.t[0]/((GAMMA-1)*rho*curve.rate[0])
                x = np.asarray(x)
                assert x.dtype == np.float64 and np.all(np.diff(x) > 0)
                counts.append(length/np.diff(x)[np.searchsorted(x, rc)-1])
            if not counts:
                print("No cutoff on grid")
                break
            print(n, target, "wind, control", *[f"{x:.2f}" for x in counts])
```

</details>
