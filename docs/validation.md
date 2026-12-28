[Rincewind](../README.md) · [Manual](README.md)

# Which measurements can we trust?

A wind can conserve energy accurately and still radiate the wrong amount. Suppose a cell averages hot, rarefied gas with cold, dense gas. The loss calculated from its mean state, $\bar\rho^2\Lambda(\bar T)$, can differ substantially from the mean of $\rho^2\Lambda(T)$. The code can subtract that loss from the energy budget exactly. To test the physics we also have to resolve the gas doing the radiating.

For the moving-mesh bubble, start with the grid comparisons below.
If you use `radhydro.Wind`, see [how to test a radiating wind](#test-a-radiating-wind).

## Check the installation

After [installation](getting-started.md), check a few small winds first.

```sh
.venv/bin/python -m unittest discover -s tests -p test_wind.py
```

For the full regression suite and the physical benchmarks, run

```sh
.venv/bin/python -m unittest discover -s tests
.venv/bin/python examples/validate.py
```

The [tests](../tests) include a [restart check](../tests/test_checkpoint.py) that kills a calculation and resumes it in another process. They also pass the exact cold inflow through cells of different sizes, which must all carry the same [mass flux](numerics.md#how-gravity-and-the-boundaries-enter). The CPU restart test checks that every array except the timings matches the uninterrupted calculation. GPU restarts still need verification on the [target machine and filesystem](running.md#before-a-long-gpu-run).

[The second command](../examples/validate.py) checks four aspects of the solution.

| Check | What to look for |
| --- | --- |
| Heat exchange between unequal masses | The electron heat flux saturates. The mixing flux can raise the total above the electron limit. Heat gained by one cell balances heat lost by its neighbor. |
| A Mach 3 shock in an inflow | With $v_{\mathrm{pre}}=-0.5$ and sound speed 1, the shock travels outward at $2.5$. Replacing the jump with a pressure-balanced contact removes the detection. |
| The [128-cell radiative shell](getting-started.md) | Over $0.5<t\leq 0.7$ the mean powers near the contact and forward shock are about 0.143 and 0.309 in units of the wind power. |
| A confined wind | The exterior face tracking the contact stays within one local cell width. The maximum offset here was 0.102 cell widths. |

The 2% tolerance on the two powers checks repeatability at 128 cells. The [history file](outputs.md#read-the-timestep-history) divides the losses in space, so movement of the dividing surface affects the answer. Check the total radiation independently. For an analytic test of the dynamics, compare the [adiabatic expansion exponent](examples.md#two-controlled-experiments) with $3/5$.

For a cooling wind with thermal transport and cloud exchange switched off, the [material entropy bound](entropy.md) tests whether the initial gas could have cooled enough to explain the final state. A closed energy budget alone cannot rule out numerical mixing at a thin interface.

## Can the contact turn around?

A continuously powered wind can stall in a cooling flow. Hot gas loses pressure as it radiates, and the expanding shell must lift the swept mass in the halo potential. A mesh tied to $t^{3/5}$ would keep expanding after the contact began to recede.

First check the undisturbed inflow. Then compare a confined wind on a moving mesh and a fixed grid.

```sh
.venv/bin/python examples/steady.py --sonic 1 --n 64
.venv/bin/python examples/inflow_checks.py
```

[The first command](../examples/steady.py) writes or replaces the `hold-s1-n64.npz` and `pulse-s1-n64.npz` files in `output/steady/`. [The second](../examples/inflow_checks.py) reads them, runs both confined winds and writes `output/inflow-checks.png`. Both panels use $\alpha=0$ and no conduction. The timescales differ substantially.

![Left, the maximum fractional departure of the inflow rate over radius stays near zero in the steady solution and decays after an initial perturbation. Right, both estimates of the wind contact reach a maximum and return to the shaded source region.](figures/inflow-checks.png)

**Left.** Set the wind power to zero. For a steady solution every radius should carry the same inward mass flux $\dot M_{\mathrm{cf}}=-4\pi r^2\rho v$. The vertical axis gives the largest absolute fractional departure from this rate at any grid point, in percent. Follow the solution for twice the time a parcel needs to cross the halo,

$$
t_{\mathrm{adv}}=\int_{r_{\mathrm{in}}}^{R_{\mathrm{t}}}\frac{dr}{|v(r)|}.
$$

The [balanced update](numerics.md#why-a-steady-inflow-needs-special-treatment) holds the unperturbed profile to roundoff. Add a 1% overdensity at $20R_\star$ at fixed pressure. The departure in mass flux first grows to 4.49% and then falls to 0.054% by $2t_{\mathrm{adv}}$. The perturbation probes the evolution away from the exact solution. Its decay here is specific to this inflow and cooling law.

**Right.** The contact is the outermost downward crossing of wind fraction $1/2$. Once it enters the source, injection changes that fraction locally. We therefore compare the maximum radius and the first return to $R_\star$. The wind stays on throughout.

Both wind pairs below use $\mathcal V=2$, a moving grid with 192 cells and a fixed grid with 384 cells. The figure shows the second pair. The return time is the first saved time at or below $R_\star$ after the peak. Outputs are separated by $0.05R_\star/v_{\mathrm{circ}}$.

| $S$ | $\mathcal E$ | $f_p$ | End time | Peak $R_{\mathrm{cd}}/R_\star$ (moving, fixed) | Return time (moving, fixed) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.1 | 4 | 0 | 10 | 1.164, 1.152 | 4.05, 4.05 |
| 4 | 10 | 1 | 6 | 1.719, 1.655 | 5.65, 5.40 |

Both grids capture the reversal in the second pair. The moving grid gives a 3.9% larger peak radius and returns five output intervals later. Grid motion and cell count both change in this comparison. A resolution sequence on each grid would help separate their effects.

## Where does the gas radiate?

Use the [256-cell cooling-flow wind](examples.md#a-wind-in-a-cooling-flow) with parcel tracking. The [resolution report](../study/resolution.py) can then locate the layer between the cold shell and the measured shock.

```sh
.venv/bin/python -m study.resolution output/inflow.npz
```

The run asks for two cells per Field length at the inner edge of the shell and eight cells per cooling length outside it. The mesh has a fixed total of 256 cells. Start with the measured spacings.

| Output key | Example | Interpretation |
| --- | ---: | --- |
| `initial_inflow_cells` | 0.63 | Cells per inflow cooling length at the initial cutoff, for a request of one |
| `field_cells_p50` | 2.00 | Median number of cells per Field length at the inner cold edge |
| `shell_cells_p50` | 25 | Median number of cells across the cold band |
| `layer_budget_exceeded_frames` | 29 | Times the desired warm layer required more cells than available, out of 32 monitored outputs |
| `cooling_cells_p50` | 392 | Median $\ell_{\mathrm{cool}}/\Delta r$ over warm cells and outputs |
| `warm_loss_fraction_below_target` | 0.51 | Estimated fraction of warm layer radiation in cells with $\ell_{\mathrm{cool}}/\Delta r<8$ |

The Field length uses the wider cell next to the inner temperature crossing. Compare `field_cells_p10` with the requested number of cells and `field_samples` with `shell_samples`. A shell can have a well-defined inner crossing while the gas outside it is cold. Such a frame contributes to both `field_samples` and `shell_without_hot_edges_frames`. Only a continuous warm layer contributes to the cooling statistics.

If the outer temperature rise disappears, cold inflow near the compression threshold can temporarily join the measured band. Check the pressure and velocity profiles before interpreting a sudden change in shell width or mass as accretion. During shock retreat inspect both sides of the jump separately. Fine spacing upstream can coexist with a single wide cell immediately downstream.

How can the median exceed the target by so much while half the radiation comes from cells below target? The median counts each cell once per output. The last row instead weights each cell by the energy it radiates. A few rapidly cooling cells can dominate that sum.

For each output interval the report assigns the energy lost by a moving cell to its **final** location. A cell can have crossed the cooling layer in the meantime. Repeat with more frequent outputs to check the sensitivity of the estimate. Check `missing_warm_layer_frames` and `shock_proxy_mismatch_frames` too. A gap in shock detections can remove precisely the intervals of interest.

For pure thermal diffusivity the report also estimates the [precursor length](numerics.md#resolve-the-conductive-precursor) from `shock_speed - shock_v_pre`. The keys `precursor_upstream_cells_p10` and `precursor_downstream_cells_p10` give the 10th percentile of that length divided by the widest cell it intersects on each side of the measured shock. Check the sample counts. A separate front can still have measurable widths when the gas next to the shell is cold. The downstream sample requires warm gas over the entire length immediately behind the shock. If the shock speed or upstream state looks unreliable, repeat the estimate with the slope of the shock trajectory and a matched wind-off profile.

For runs with `--precursor-cells`, the report also replays the current mesh rule on the saved states. The following counts partition `monitored_layer_frames`.

| Key | Meaning |
| --- | --- |
| `precursor_active_frames` | The mesh requests a separate fine band at the shock |
| `precursor_no_jump_frames` | No sharp, transonic compression passed the mesh tests |
| `precursor_no_room_frames` | The band would overlap the cold gas or tracking face, or extend beyond the grid |

Among active frames, `precursor_mismatch_frames` counts those where the target lies more than two faces from a measured shock. Check the actual widths even if this count is zero. A single coarse cell can span many precursor lengths, and mesh motion takes time. When analyzing older archives, these replay counts describe what the current solver would request.

## Design a resolution comparison

1. Hold the physical parameters, output times and parcel masses fixed. Double $N$ and each active resolution target (`--inflow-cells`, `--field-cells`, `--cooling-cells` and `--precursor-cells`) together. Run the wind and its control at each resolution. Omit shell and shock refinement in the stationary control. Check how many cells actually span each cooling layer in both calculations.
2. Compare contact and shock radii at common times. Report missed detections separately. Examine shell formation and turnaround directly, since a small timing shift can produce a large difference at fixed time.
3. Compare the total radiation and the [radiation in each layer](outputs.md#read-the-timestep-history). Check the source and boundary budgets. For initially hot gas, compare the mass that cools at a [common age after shock passage](outputs.md#which-hot-parcels-cooled).
4. At fixed spatial resolution tighten the thermal limit and reduce the CFL number. Compare with a shared timestep using `subcycle_enabled=False` in Python. This separates sensitivity to the timestep from sensitivity to grid spacing.

In the [earlier pilot](../study/convergence.md#pilot-results), doubling the grid from 512 to 1,024 cells at $S=10$, $\alpha=0$ changed total radiation by only 0.05%. Both calculations missed the late shock. The original finder rejected jumps when rapid cooling left the downstream gas colder than the inflow. The current finder allows those jumps. Both runs also shared an [error in the cold inflow](../study/convergence.md#shell-formation-in-the-cold-inflow). Correcting it moves the contact out by 3.6% at $t=1$, far more than the two grids differed. Those cases need rerunning.

> **Test the quantity you want to publish.** Agreement on the radius does not establish the cooling rate. Even agreement on total cooling can hide a change in which gas cooled. The [study notes](../study/convergence.md) give the resolution measurements and the remaining checks for the wind survey.

## Test a radiating wind

The [coupled solver](radhydro.md) uses cgs units. Specify a time, an
aperture, a velocity interval and the precision you need. Start with
two powers of the wind, zero and the value of interest. Keep the outer
halo, stars and geometry the same. For each simulation save
`wind.residuals(state)` and `wind.transfers(state)`. Compare the
residuals to the amount supplied or initially present. Inspect the
energy *added* at the temperature floor and the kinetic energy lost
when groups of clouds share a velocity.

Refine one part of the calculation at a time.

| Desired measurement | What to change and what to measure |
| --- | --- |
| Inward gas supply | Refine around the [sonic point and inner sink](halo-accretion.md). Compare the mass crossing the same surface and the speeds of the inflowing gas. |
| Cool mass behind the shock | Refine [from launch](first-shock.md) around the first swept gas. Follow its minimum entropy and column. Refine the layer where the [conductive flux](electron-conduction.md) changes. |
| Turbulent transport | In a steady adiabatic expansion check the [enthalpy flux](entropy-mixing.md). In a shock moving through unperturbed gas check how far the [heat current](flux-memory.md) extends upstream. Keep the driving length fixed when refining the grid. |
| Stellar and gas illumination | Refine the photon groups, ray directions and [cloud skins](cloud-skin.md) separately. Record absorption, escape through the ends and [loss through the sides](radhydro-tube.md). |
| Cloud acceleration and survival | Compare [finer velocity groups](velocity-bins.md) at the same supplied mass and momentum. When clouds split or merge, check the changes in their [area and mass distribution](kinetic-validation.md). |
| Dust survival and infrared light | Increase the number of [current sizes](dust-evolution.md). Compare solid mass, area and gas-phase elemental inventories separately in each phase. |
| Line flux or width | Sample more [birth compositions](mixture-spectra.md). Reduce the width of [birth intervals](cohort-mergers.md) while keeping the same span of ages separate. Check the profile after applying the same aperture and spectral response. |

For a quick test, branch from a common state just before the feature
of interest develops. If the answer depends on earlier cooling, grain
destruction or stripping, repeat from launch. A finer restart cannot
recover velocities or thermal histories that were already averaged.

Finally, keep the numerical settings fixed and **change a physical
assumption**. Examples include the time a compressed cloud takes to
expand, the fraction of the shear power going into random motions or
the distribution of cloud surfaces across a lobe. A prediction that
survives a grid test can still depend strongly on those assumptions.
