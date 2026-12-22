# How much resolution does a wind need?

At $S=10$ with a flat cooling law, doubling the grid from 512 to 1,024 cells changed the wind's total radiated energy by only 0.05%. The shock finder missed the late shock on both grids. We therefore ask separately how many cells we need to follow the motion of the bubble, measure its radiative losses and determine which parcels cool.

## Pilot results

The study started from revision `42c7e13`. On 21 December 2026 the Rusty [pilot](README.md) completed 11 of 16 distinct wind and control pairs through $t=3$. All four cases reached 256 and 512 cells. Three reached 1,024 on CPU. Both two-hour jobs ran out of time. The interrupted winds at 2,048 cells on CPU (job `7757842`) and 1,024 cells on GPU (job `7757839`) have no restart files. The CPU job completed the same 1,024-cell wind.

We used $\mathcal E=30$, $\mathcal V=8$, $f_p=0$ and $D=10^{-3}$, with zero constant and Spitzer conductivities. Here $S$ is the sonic radius in units of $R_\star$ and $\Lambda\propto T^\alpha$ above the cooling cutoff. See the [physical model](../docs/physics.md) and [wind parameters](../docs/running.md) for the definitions.

The table compares the 512- and 1,024-cell CPU winds. Each radius column gives the 95th percentile of $|R_{512}/R_{1024}-1|$ over all outputs with a detection on both grids. We count the contact only outside the source. The last column gives the magnitude of the difference in cumulative radiation at $t=3$ relative to the finer wind.

| $S$ | $\alpha$ | Contact | Forward shock | Radiated energy |
|---:|---:|---:|---:|---:|
| 1 | $-2/3$ | 0.11% | 0.43% | 4.48% |
| 10 | 0 | 0.79% | 1.24% | 0.05% |
| 10 | $-2/3$ | 5.40% | 9.48% | 11.60% |

The $S=10$, $\alpha=-2/3$ wind needs further refinement. For $\alpha=0$, shock detections disagree at 18 outputs. The original finder rejected shocks when the downstream gas cooled immediately. It therefore missed some shocked parcels. The [current finder](../rincewind/shock.py) allows the downstream gas to be colder than the inflow. Measuring parcel fates with this criterion requires new runs.

The [Rusty timings](CPU_SCALING.md) on 21 December 2026 cover launch and a resampled patch of a shell. One pinned core per independent wind gave the highest throughput at 4,096 and 16,384 cells (job `7758312`). At 65,536 cells the A100 launch (job `7758507`) took 3.38 ms per step compared with 61.75 ms for the fastest CPU layout, an 18.29-fold speedup. That sample spanned just 33 steps without subcycling. The speedup through shell formation remains unknown.

### Shell formation in the cold inflow

At $S=10$, $\alpha=-2/3$ the time of shell formation depended on the grid with no clear trend. These winds stopped extrapolating the inflow [hydrostatically](../docs/numerics.md#how-gravity-and-the-boundaries-enter) only where a cell exceeded one scale height. The resulting errors in mass flux built up density errors of up to 30% ahead of the shock. They were largest at 2,048 cells, where the cells lie just under that limit. The solver now drops the extrapolation in all supersonic gas.

| Cells | Before | After |
|---:|---:|---:|
| 1,024 | 0.7750 | 1.0125 |
| 2,048 | 0.6625 | 0.9500 |
| 4,096 | 0.8000 | 0.9250 |
| 8,192 | 0.8875 | |

Each entry is the first of two consecutive outputs, 0.0125 apart, with a cold shell. At $\alpha=0$ and 1,024 cells the correction moves the contact at $t=1$ from 2.055 to $2.129R_\star$ and shell formation from $t=0.2875$ to $0.325$.

**Rerun every $S=10$ wind**, including the pilot's. The wind-off controls follow the steady profile and do not change. At 256 cells the $S=1$ wind changed by less than 0.1% in radius.

## Initial mesh resolution

At $S=1$ and $\alpha=-2/3$ the inflow cools at $0.414R_\star$, inside the source. The [mesh](../rincewind/mesh.py) can move only $N/8$ cells from the free wind into the source. The stationary control can redistribute cells across the whole domain. At $N=2048$ a request for eight cells per inflow cooling length gives the wind 3.17 and its control 8.00.

We evaluated $\ell_{\mathrm{in}}/\Delta r$ in the cell containing the initial $T_{\mathrm{cut}}$ crossing, before injection or heat transport. Just above the cutoff,

$$
\ell_{\mathrm{in}}=|v|t_{\mathrm{cool}}=
\frac{|v|T_{\mathrm{cut}}}{(\gamma-1)\rho\Lambda(T_{\mathrm{cut}}^+)}.
$$

Both pairs below have $\alpha=-2/3$. The $S=10$ front lies at $3.747R_\star$.

| $N$ | Requested $N_{\mathrm{in}}$ | $S=1$ wind | $S=1$ control | $S=10$ wind | $S=10$ control |
|---:|---:|---:|---:|---:|---:|
| 256 | 1 | 0.31 | 0.99 | 0.63 | 0.99 |
| 512 | 2 | 0.69 | 1.99 | 1.44 | 2.00 |
| 1024 | 4 | 1.50 | 3.99 | 3.21 | 4.02 |
| 2048 | 8 | 3.17 | 8.00 | 6.88 | 8.06 |
| 4096 | 16 | 6.58 | 16.03 | 14.38 | 16.14 |

At fixed $N=2048$, increasing the request from 8 to 16 and 32 raised the wind's sampling from 3.17 to 3.29 and 3.36 at $S=1$, and from 6.88 to 7.19 and 7.38 at $S=10$. The slope matters too. At $S=1$ the eight-cell request gave 12.51 for $\alpha=0$ and 28.53 for $\alpha=+1/2$. None of the three $S=0.1$ profiles reached the cutoff on the grid.

<details>
<summary>Reproduce the initial grid and parcel coverage checks on CPU</summary>

From the project root, run this snippet in the project environment with `JAX_PLATFORMS=cpu`. It constructs the initial profiles and meshes without evolving them. The table uses the cell containing the cutoff, with the inner cell chosen on an exact face.

```python
import numpy as np
from scipy.integrate import trapezoid
from rincewind.bubble import R_in, R_star, R_t, halo_cooling, v_circ
from rincewind.inflow import sonic_flow
from rincewind.mesh import grid
from rincewind.physics import GAMMA

for S in (0.1, 1., 10.):
    for alpha in (-2/3, 0., 0.5):
        curve = halo_cooling(alpha)
        profile, _ = sonic_flow(R_in, R_t, v_circ, S*R_star, curve)
        r = np.geomspace(R_in, 5*R_star, 2001)
        print("S, alpha, M5/M0", S, alpha, trapezoid(-1/profile(r)[:, 1], r))
        tests = [(2048, 8)]
        if alpha < 0:
            tests = [(n, n//256) for n in (256, 512, 1024, 2048, 4096)]
            tests += [(2048, 16), (2048, 32)]
        for n, target in tests:
            counts = []
            for off in (False, True):
                x, rc, _ = grid(n, R_in, R_star, R_t, profile, curve, target, False, off)
                if rc is None:
                    break
                rho, v, _ = profile(rc)
                length = abs(v)*curve.cutoff/((GAMMA-1)*rho*curve.rate[0])
                x = np.asarray(x)
                assert x.dtype == np.float64 and np.all(np.diff(x) > 0)
                counts.append(length/np.diff(x)[np.searchsorted(x, rc)-1])
            if not counts:
                print("No cutoff on grid")
                break
            print(n, target, "wind, control", *[f"{x:.2f}" for x in counts])
```

</details>

## How we test convergence

We seek the least expensive grid and timestep settings that meet each science target in each regime. **The tolerances below are proposed.** Apply them separately during shell formation and reversal, which a percentile over the whole run can obscure.

### Compare the same flow

We use $R_\star=v_{\mathrm{circ}}=\Lambda(T_{\mathrm{vir}})=1$, $r_{\mathrm{in}}=0.05$ and $r_t=100$. Time is in $R_\star/v_{\mathrm{circ}}$ and mass in $M_0=\dot M_{\mathrm{cf}}R_\star/v_{\mathrm{circ}}$. The [driver](../rincewind/bubble.py) solves for $\dot M_{\mathrm{cf}}$ for each $(S,\alpha)$. Changing $r_t$ changes this solution.

Fix the domain, initial profile, transport, parcel mass edges and output times as the mesh is refined. Use CFL 0.35 and the following requests for moving winds with heat transport. The [numerical method](../docs/numerics.md) explains how the mesh distributes its cells.

| $N$ | `inflow_cells` | `field_cells` | `cooling_cells` | Nominal postshock cell budget |
|---:|---:|---:|---:|---:|
| 256 | 1 | 1 | 8 | 31 |
| 512 | 2 | 2 | 16 | 61 |
| 1024 | 4 | 4 | 32 | 122 |
| 2048 | 8 | 8 | 64 | 244 |
| 4096, selectively | 16 | 16 | 128 | 487 |

Pair each wind with a stationary control at the same $N$ and `inflow_cells`, with `energy=0` and `field_cells=0`. Set `field_cells=0` for fixed grids and nonconducting winds too. This disables both thermal trackers, so `cooling_cells` alone has no effect. Winds with different powers or speeds can share a control when the initial flow, transport, resolution, inflow focus, timestep policy, parcel edges and output times agree. Report how each member of the pair changes with resolution.

### Measure what the mesh resolves

Use [`study.resolution`](resolution.py) to measure local lengths in units of the cell width from `edges` and `q`. Once the inflow front moves, locate the unique rising $1.5T_{\mathrm{cut}}$ crossing in unshocked accreting gas. Measure $|v|t_{\mathrm{cool}}$ there and the Field length at the inner cold edge with the local pressure and effective conductivity. Use the wider adjacent cell at each crossing. Count cells across the cold band and between its outer edge and the measured shock. In this warm layer, measure the local cooling length in the shock frame.

Compare the median and lower decile of these samples with the errors in each phase. Estimate how much radiation comes from cells below the requested resolution. Record when the Field length sets a lower bound on spacing or the postshock layer needs more cells than the mesh can supply. A larger request tests resolution only if the cells actually shrink.

Keep $D=10^{-3}$ for the reference winds. Check the shell mass in the slower $\mathcal V=4$ winds at 256, 512 and 1,024 cells, especially for $\alpha=-2/3$. A shell spanning only one or two cells can bias the mass or contact radius even when all passages are recorded. The [summary](README.md) warns if the median or 10th percentile of shell width falls below four cells. Inspect individual outputs around formation and refine there.

Test stronger diffusion separately through $t=3$ at $S=10$, $\mathcal E=30$, $\mathcal V=8$ and $\alpha=+1/2$. Compare 512 and 1,024 cells with matched controls at each diffusivity. For both $D=0.002$ and $D=0.003$, request $N_F=2$ at 512 cells and $N_F=4$ at 1,024 cells. At $D=0.003$ also try $N_F=4$ at 512 cells to isolate the effect of spacing. At $D=0.010$ use $N_F=8$ and 16. These pairs test whether increased refinement restores shock coverage and stabilizes the shell mass and contact. A third level is still needed to establish convergence.

### Compare the same events and parcels

Compare common times and first outward passages at $2R_\star$ and $5R_\star$ where reached. Separate the phases before, during and after shell formation and any reversal. Align profiles with the contact or shock and conservatively rebin onto common radial or mass intervals. A shifted narrow peak can leave the integrated mass or energy nearly unchanged.

* **Shell and contact.** Define onset as the first compressed cold band outside the source found by `shell_bounds` at two consecutive outputs. Time the first cooling of initially hot swept gas separately. Measure the first maximum of the exterior contact, return through $R_\star$, any relaunch and the shell centroid. A wind that never emerges has no exterior turnaround. The forward shock can continue outward during fallback.
* **Shock.** Use the persistent jump `shock_radius` from [parcel tracking](../rincewind/parcels.py). The [history](../rincewind/history.py) field `R_fs` traces compression. Compare the jump speed with a local fit to its motion and flag gaps in the passage times of neighboring labels. During a single outward sweep, compare the swept mass with the integral of `shock_mdot`. Record each interval in which only one grid detects a shock or contact. Distinguish physical absence from a missed detection.
* **Cooling.** Separate gas already cold before the shock, first cooling, reheating and recooling, source exposure, cold ejecta, delayed accretion and cooling in only one member of the pair. Parcel crossings use $1.5T_{\mathrm{cut}}$, while `M_cold` in the history counts compressed ambient gas below $1.2T_{\mathrm{cut}}$. Expansion can lower the temperature too. Check radiation and entropy changes against the control.
* **Cooling fraction.** The [parcel cuts](../rincewind/diagnostics.py) used for the [efficiency plot](../examples/parcel_plots.py) require a recorded shock passage and exclude first cooling more than 0.003 before passage. This allows gas to cool in the step of its shock. Require finite $\chi_{\mathrm{fs}}$ and follow the gas on the grid outside the source through age 0.75 after passage. Divide the eligible mass that first cooled by that age by the total eligible mass. For expanding $S=10$ winds, inspect [upstream temperature discrepancies](README.md) and their eligible mass before interpreting bins in $\chi_{\mathrm{fs}}$.

### Check the budgets

The [output guide](../docs/outputs.md) defines the saved quantities. Use `compare` for excess radiation and the change in ambient momentum remaining on the grid. For whole-domain sums use only level 0 in a step history. Compare summed `dE_rad` with `radiated` and follow increments in `shell_radiated` with the moving edges. When contact and shock emission overlap, report the combined loss and leave the split unknown.

Measure signed mass, wind mass and energy crossing $R_\star$, radiation inside the source and wind lost to the sink using the [pilot fluxes](README.md). To infer how much power the bubble retains, also account for mass and energy crossing the moving boundaries of the shocked wind and for pressure work. Whole-domain excess radiation includes changes in the cooling of the inflow. Through reversal, integrate the shell momentum equation in the [draft](../paper/wind.tex) over fixed radii to separate momentum flux, pressure and gravity.

### Isolate the numerical errors

Use the $S=1,\alpha=-2/3$ source case and the $S=10$ shell with the largest changes near the candidate resolution. Vary one setting at a time.

1. **Spacing.** At fixed $N$, halve and double $N_{\mathrm{in}}$, $N_F$ and $N_c$ separately. Match changes in $N_{\mathrm{in}}$ in the control. Where the cell budget binds, compare global refinement to 4,096 cells with a narrower focus band or more source cells at fixed $N$. The latter changes require a mesh option. Check the sink, free wind, source pressure scale height and gravity limiter. Compare the 1,025-point reference density lookup with a denser profile at steep fronts.
2. **Time.** Halve CFL to 0.175. Separately set `thermal_limit=.025` to halve the thermal target and rejection limit from 0.045 and 0.05 to 0.0225 and 0.025. Test `subcycle_enabled=False` through collapse. Check step sizes and retries. Double output cadence separately to check the onset time and the effect of shorter steps at requested stops. Match each control's policy and output times to its wind.
3. **Parcel mass.** Start with $\Delta m=0.01M_0$. For $\alpha=0$ the initial mass inside $5R_\star$ follows from $M_5/M_0=\int_{0.05}^{5} dr/|v|$. This gives 25.45, 8.12 and 2.88 at $S=0.1,1,10$ respectively. Cover the estimated maximum swept radius plus inflow during the run and a margin. Verify that the outermost labels stay unswept, freeze this range and double the sampling independently of $N$. Match new arrivals by entry time. Testing mass labels in a case sensitive to mixing would require adding a few independently advected tracers.

### Proposed criteria for adjacent grids

| Measurement | Required agreement |
|---|---|
| Dynamics | Same emergence, shock, shell and fallback classifications. Within 2% for the 95th percentile of fractional radius differences in each phase and for maximum exterior contact radius. Within 5% for shell onset, turnaround and return times. Refine event sampling if its uncertainty approaches the tolerance. |
| Energy and momentum | Within 5% for cumulative radiative losses. Bound changes in signed launch integrals and excess radiation by 5% of the injected mass or mechanical energy over the interval, as appropriate. Bound ambient momentum differences by 5% of swept mass times $v_{\mathrm{circ}}$. For vanishing wind or swept mass, use absolute errors relative to the inflow scale. |
| Shell and parcels | Within 5% for total shell mass. For each component use the larger of 5% of its mass or 2% of swept mass. First-cooling fractions must agree within 0.05 in absolute terms. Start with 0.1 dex bins in $\chi_{\mathrm{fs}}$. Merge to at least 100 eligible equal-mass labels on both grids or flag insufficient coverage. Report eligible mass and compare the same parcels across grids too. |
| Integrity | Positive density, pressure and cell widths, bounded wind fraction and accepted thermal changes within the configured limit. Aim for budget residuals below $10^{-8}$ of the sum of absolute stored quantities and budget terms. Compare energy errors with injected energy too, especially for weak winds. |

For each measurement, choose the middle level of the cheapest triple $(N/2,N,2N)$ where both comparisons pass and differences decrease or already lie below half tolerance. Changes under the timestep, focus and parcel tests must stay below half tolerance. Refine again where the classification changes or local resolution stops improving. Report unresolved intervals and upper limits on rare outcomes. Shocks preclude assuming smooth second-order convergence.

## Open questions

The [regime diagrams](../paper/README.md) motivate the proposed tests below. The pilot covers only the four reference cases.

### What sets the transition between expansion and fallback?

* **Power at launch.** At $S=10,\mathcal E=30$, the adiabatic source estimate gives $\chi_\star=(1.52,0.52,0.23)$ at $\mathcal V=4$ and $(245,33,7.5)$ at 8 for $\alpha=(-2/3,0,+1/2)$. How much of the injected power reaches the halo as the source becomes radiative?
* **Cooling of swept gas.** For hot inflow, $J=t_{\mathrm{cool,post}}/t_{\mathrm{cool,pre}}$ measures how the adiabatic jump changes the cooling time. For an outward shock, $\chi_{\mathrm{fs}}=t_{\mathrm{cool,post}}V_{\mathrm{fs}}/R_{\mathrm{fs}}$. At the imposed $R_{\mathrm{fs}}=5$, $V_{\mathrm{fs}}=1$, $S=10$ and $\alpha=0$, the estimates are $J=1.19$ and $\chi_{\mathrm{fs}}=0.53$. Measure both along the actual shock trajectory. Flag cold upstream gas, weak or absent jumps and stall separately. Which parcels cool for the first time and which cool again?
* **Confinement.** For a pressure-supported bubble at fixed radius with $\dot M_{\mathrm{sh}}=\dot M_{\mathrm{cf}}$, the outward pressure force and shell weight grow at equal rates for $\mathcal E=0.5$ or 5 if the bubble retains all the power or 10%, respectively. Does the measured force reverse the shell as the swept mass grows?

Use $f_p=0$ and the pilot transport for this series. The reference and launch comparisons run to $t=3$ with 240 output intervals. Follow the confinement cases through $t=10$ with 400 intervals. Here “all” means $-2/3,0,+1/2$.

| Comparison | $S$ | $\mathcal E$ | $\mathcal V$ | $\alpha$ | Purpose |
|---|---|---|---|---|---|
| Reference | 10 | 30 | 8 | all | Follow the shock from previously cold gas into the hot halo. |
| Reference | 1 | 30 | 8 | $-2/3$ | Resolve the inflow front inside the source. |
| Launch | 10 | 30 | 4 | all | Vary launch cooling at fixed power. |
| Launch | 0.1, 1 | 30 | 8 | 0 | Complete the three sonic radii and include a hot subsonic exterior. |
| Confinement | 1 | 0.3, 1, 3, 10 | 8 | 0 | Distinguish a weak disturbance, confinement and sustained expansion. |
| Confinement | 1 | 10 | 2 | 0 | Inject five times the accretion rate in mass. |

For each new regime, start at two adjacent levels chosen from the reference runs. Require a three-level test in each regime and at every change of classification. Add neighboring powers where $J$ or $\chi_{\mathrm{fs}}$ crosses unity or the fate changes. Extend ambiguous cases with matched controls at the same output spacing. Continued expansion at the last output leaves eventual escape uncertain. Stop comparisons before the outer boundary affects the solution.

A subsequent survey would cross the three sonic radii and slopes with $\mathcal E\in\{0.1,0.3,1,3,10,30\}$ and $\mathcal V\in\{2,4,8\}$. This gives 162 thermal winds plus nine controls per common setup. Recheck a sample inside each regime and every apparent transition one level finer.

### How sensitive are the results to the control and heat transport?

Use the [validation checks](../docs/validation.md) and [rerunnable examples](../docs/examples.md) as independent comparisons.

* [Uniform medium](../examples/validate.py). Reproduce the 128-cell mean contact and shock powers 0.14261 and 0.30787 over $0.5<t\le0.7$ to 2%. With $\kappa=10^{-5}$, CFL 0.175 and 700 intervals through $t=0.7$, double $(N,N_F,N_c)=(128,1,4)$ together through 512 or 1,024 cells to measure the drift.
* [Steady inflow](../examples/steady.py). Check the unperturbed profile and a 1% pulse at $S=0.1,1,10$ without conduction, extending selected cases to two advection times. Conducting controls can readjust physically. At $(S,\alpha)=(1,-2/3)$ and $(10,0)$, lower $\mathcal E$ through $10^{-2},10^{-3},10^{-4}$ at $\mathcal V=8$. Compare absolute changes from the balanced zero-wind solution at two resolutions to isolate the effect of using different algorithms.
* [Parcel examples](../examples/parcel_plots.py). At $S=10,\mathcal E=30,\mathcal V=8$ use all three slopes, $D=5\times10^{-5}$, zero Spitzer flux and 1,200 labels to $12M_0$. In the [combined transport example](../examples/profiles.py) use $\alpha=-2/3$, the same $D$, Spitzer coefficient $2\times10^{-4}$ and $\phi=0.3$ through $t=2.1$ with 80 intervals and $(N,N_{\mathrm{in}},N_F,N_c)=(256,1,2,8)$. Repeat with only the Spitzer coefficient set to zero. Refine each thinner interface separately.
* [Fallback examples](../docs/examples.md). Without transport, use $\alpha=0$, $\mathcal V=2$ and $(S,\mathcal E,f_p,t_{\mathrm{end}})=(0.1,4,0,10)$ and $(4,10,1,6)$. Double the 192-cell moving and 384-cell fixed grids. Compare local widths and return times. Without physical diffusion restrict claims to integral quantities and dynamics that pass the refinement tests.

### What does a resolved survey cost?

The [source timestep](../rincewind/advance.py) obeys $\Delta t\le {\mathrm{CFL}}\,\Delta r_0/\mathcal V$. For the $S=10$ logarithmic source, $\Delta r_0=0.05(20^{4/N}-1)$. At $N=2048$, $\mathcal V=8$ and CFL 0.35, reaching $t=3$ requires at least 233,706 synchronizations. Cooling, mesh motion and retries can add to the cost.

Measure the full uniform collapse and the $S=10,\alpha=0$ pair through shell formation and late evolution at 256, 1,024 and 2,048 cells. Include a stiff negative slope and Spitzer transport. Use [matched timings](README.md) and check that CPU and GPU differences stay small compared with the science tolerances. Profile the [compiled loop](../rincewind/wind.py), mesh sorting and interpolation, and [implicit conduction](../rincewind/physics.py). Each split step calls four tridiagonal solves for constant $D$ and six with Spitzer transport. Compare diagnostics off, parcels alone and parcels plus history at fixed output times.

If crossing events or compilation dominate, test buffering events and reusing compiled functions across cases. Revisit batching similar winds on a GPU only if device utilization and survey cost warrant it. Check step counts, memory and agreement with independent runs. Estimate the cost by phase and resolution, including compilation and unique controls. Report convergence curves, the minimum grid for each measurement and regime, and transitions that still need refinement.

> **Check the radius, radiative losses and parcel fates separately. A run that supports all three claims needs the finest of the three verified grids.**
