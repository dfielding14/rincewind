# Spherical wind bubbles

The `wind-1d` branch evolves a continuously driven wind in concentric spherical shells. The same adaptive two-level scheduler handles a static medium and a gravitational cooling flow. It uses double-precision JAX, PLM, moving-face HLLC fluxes with an HLLE fallback for nonphysical star states, RK2 hydro, exact piecewise cooling and SDIRK2 conduction. The full multidimensional code lives on `main`.

## Formation of a radiative shell

A steady wind expands into uniform gas. At $t=0.05$ the forward shock has compressed the gas to about $4.6$ times the ambient density. By $t=0.11$ the swept-up gas has cooled into a thin shell with a peak density of $266$ times ambient. The shocked wind inside stays hot and nearly uniform in pressure.

![Density, temperature, pressure and radial velocity at six times. A close-up at the final time shows the cold shell between the hot wind and the forward shock.](examples/profiles.png)

Each color on the left marks a time labeled above the corresponding density peak. The right column shows the shell at $t=0.70$ relative to the radius $R_{\rm cd}$ where half the mass comes from the wind. The shaded cold shell spans 51 of the 512 cells and just 0.30% of the forward shock radius. The temperature bump between the shell and the dashed line traces gas cooling behind the forward shock.

[Reproduce the figure](#resolving-a-cold-interface) with the fast-cooling run and [plotting script](examples/profiles.py). All quantities are in code units.

## A wind in a cooling flow

The same wind now expands into a steady, subsonic inflow in a truncated isothermal potential. The dashed curves on the left show the initial atmosphere. The lower left panel uses a linear velocity scale near zero and a logarithmic scale at larger speeds so both infall and outflow are visible.

![Density, temperature, pressure and radial velocity at six times in a cooling flow. The final close-up shows a thin cold shell followed by a broad layer of shocked halo gas.](examples/inflow_profiles.png)

As the shell sweeps into less dense gas, its peak density falls from 106 at $t=0.10$ to 21 at $t=0.30$. Even then, it is 178 times the initial density at the same radius. The cold shell moves outward at $v_r=1.24$ while gas at $r=0.46$, just ahead of the forward shock, still flows inward at $v_r=-0.017$.

To reproduce this example after [installation](#run-a-pair), use the [tabulated cooling curve](examples/inflow.dat) from the inflow benchmark. It has weak cooling near the initial halo temperature $T=0.06$ and strong cooling behind the shock. The conductivity is ten times that of the uniform example.

```sh
uv pip install matplotlib
.venv/bin/python -m movingmesh.wind --n 512 --inflow .005 --vc .3 \
    --table examples/inflow.dat --conductivity 1e-4 --cfl .175 \
    --field-cells 4 --cooling-cells 16 --end .3 --frames 150 --out output/inflow.npz
.venv/bin/python examples/profiles.py --inflow
```

The last command writes `output/inflow_profiles.png`.

## Run a pair

From this directory with Python 3.11 or newer, install in a separate environment. These two runs share the wind, cooling curve and conductivity.

```sh
uv venv --python 3.12
uv pip install -e .
.venv/bin/python -m movingmesh.wind --conductivity 1e-5 --out output/uniform.npz
.venv/bin/python -m movingmesh.wind --conductivity 1e-5 --inflow .003 --out output/flow.npz
```

All quantities use consistent code units with $T=P/\rho$ and $\gamma=5/3$. The defaults are 256 shells, $0.01\le r\le3$, $t_{\rm end}=1$ and 50 output intervals. Set `--rin`, `--rout`, `--n`, `--end` and `--frames` to change these. Use a domain large enough to contain the forward shock.

## Check the installation

Run `.venv/bin/python examples/validate.py` to reproduce two 128-cell calculations from launch. Both use the moving mesh with two tracked edges and write temporary histories. The uniform run uses the default cooling curve. The inflow run uses a tabulated curve with weak cooling near the starting halo temperature and strong cooling in shocked gas so a cold shell forms during the test.

| Ambient gas | Averaging interval | Contact power | Shock power |
| --- | --- | ---: | ---: |
| Uniform | $0.5<t\le0.7$ | 0.14261 | 0.30787 |
| Inflow | $0.2<t\le0.3$ | 0.18368 | 0.26665 |

The wind power is one. The example checks the measured powers against these numerical reference values to within 2% and verifies the thermal limit, conservation and integrated history. The tolerance allows for platform differences. It does not estimate the physical error.

## Wind source

The source cells are fixed between `rin` and `rsrc` (default 0.04). By default we use $\lfloor N/4\rfloor$ logarithmically spaced cells with `--sonic` and $\max(2,\lfloor N/32\rfloor)$ uniform cells otherwise. They receive mass, outward radial momentum and gas energy at constant rates per unit volume. The integrated rates are `--mdot .01 --pdot .14 --power 1`. The injected material has

$$
v_{\rm inj}=\dot p/\dot M,\qquad
L_{\rm th}=L-\dot p^2/(2\dot M)\ge0.
$$

Set `--pdot 0` for purely thermal driving. The original uniform and rate-selected wind examples use a reflecting inner edge. Sonic-radius models and wind-off inflows allow accretion through the inner edge. The flux crossing `rsrc` emerges from the solution and can differ from the source rates because of storage, pressure forces, gravity and cooling. A passive mass fraction marks injected gas. All gas in a shell shares one temperature and one cooling law.

## Ambient gas

* With neither inflow option the gas starts at rest with `--rho0 1 --p0 .0025`, gravity is off and the outer edge is transmissive. The default ambient temperature is at the cooling cutoff. Hotter initial gas can cool.
* With positive `--inflow`, its value is the inward mass rate $\dot M_{\rm in}$. The potential is a singular isothermal sphere with circular speed `--vc 1`, truncated at $r_t=$ `rout`. Inside, $\Phi=v_{\rm circ}^2[\ln(r/r_t)-1]$. Outside, $\Phi=-v_{\rm circ}^2 r_t/r$. The grid excludes $r=0$.

For the inflow, we solve the steady equations before switching on the wind and conduction,

$$
4\pi r^2\rho v=-\dot M_{\rm in},\qquad
v\frac{dv}{dr}=-\frac{1}{\rho}\frac{dP}{dr}-\frac{v_{\rm circ}^2}{r},\qquad
v\frac{d\ln(P/\rho^\gamma)}{dr}
=-(\gamma-1)\frac{\rho^2\Lambda(T)}{P}.
$$

For the rate-selected subsonic solution we impose $T(r_t)=2v_{\rm circ}^2/3$ and $d\ln T/d\ln r=0$ at `rin`. These are modeling choices. Initialization fails if the solver cannot find a hot, subsonic solution throughout the domain. During evolution the outer reservoir supplies the specified mass flux and the initial outer entropy. The interior supplies the pressure. Gas moving outward at the outer face can leave the grid.

### Sonic radius and wind-off controls

Use `--sonic` instead of `--inflow` to prescribe $R_{\rm sonic}$ in radius units. We integrate both ways from the regular accreting sonic point and shoot for $B(r_t)=0$, where $B=v_r^2/2+\gamma P/[(\gamma-1)\rho]+\Phi$. This finite-radius condition fixes the inflow rate, stored as `inflow`. The sonic point can lie below `rin` for a fully subsonic grid. When the supersonic gas reaches $T_{\rm cut}$, the continuation is isothermal, with compressional heating radiated at the cutoff. A regular solution need not exist for every cooling curve or sonic radius.

```sh
.venv/bin/python -m movingmesh.wind --no-wind --sonic 1 --rin .05 --rsrc 1 --rout 100 \
    --vc 1 --amplitude 1 --cutoff .0158113883008419 --n 128 --end 10 --out output/control.npz
.venv/bin/python examples/steady.py --sonic 1 --n 128
.venv/bin/python examples/steady.py --sonic 1 --n 128 --alpha=-0.6666666666666666
```

`--no-wind` sets all three injection rates to zero. The grid stays fixed while gas flows through it. Its default spacing is logarithmic. Supersonic gas exits freely at the inner face. For subsonic accretion a Riemann solve against the steady inner state supplies the incoming acoustic characteristic. The sink cannot inject gas.

For a stationary inflow we reconstruct perturbations about the steady profile and integrate its radial force from the momentum flux difference. For a single power law the steady shell luminosity is $L_i=\dot M_{\rm in}(B_{i+1/2}-B_{i-1/2})$. We transfer this part of the advected power from the hydro step to the cooling step. In hot cells $L_i$ sets the volume quadrature for $\rho^2\Lambda$, including the cell crossing the cutoff. For a nonzero slope we evaluate the net heating and cooling at the midpoint of each thermal half-step. In cold cells the available thermal energy limits the loss. The two steps conserve energy together. The reference profiles are never copied back over the evolving gas.

`examples/steady.py` checks both the unperturbed solution and a 1% isobaric density pulse centered at $20R_\star$. The example uses $\Lambda=(T/T_{\rm vir})^\alpha$ above $T_{\rm cut}=10^{-1.5}T_{\rm vir}$, with $T_{\rm vir}=v_{\rm circ}^2/2$ and $\alpha=0$ by default. The default duration is twice $t_{\rm adv}=\int_{r_{\rm in}}^{r_t}dr/|v_r|$. Use `--sonic` values 0.025, 0.1, 1, and 10 with $R_\star=v_{\rm circ}=1$. The first is subsonic throughout the grid. The second crosses inside the source region. The last two cool to the cutoff inside the grid. Long runs of the example save snapshots without a per-step history.

The roundoff balance applies to fixed-grid, nonconducting controls with a single power law. Preserving a steady profile does not guarantee that the grid resolves a displaced cooling layer. Powered winds and multisegment tables use the exact piecewise cooling update below.

## Mesh and contact

For a reference density $\rho=K r^{-\omega}$, the energy-driven thin-shell solution gives the mesh trajectory ([Geen & de Koter, Appendix A](https://doi.org/10.1093/mnras/stab3245)),

$$
R_a=Ct^\eta,\quad \eta=\frac{3}{5-\omega},\quad
C^{5-\omega}=\frac{(3-\omega)L}{2\pi K\eta[(4-\omega)\eta-1](1+2\eta)}.
$$

For a uniform medium, $\omega=0$, $K=\rho_0$ and $R_a^5=125 L t^3/(154\pi\rho_0)$. For the cooling flow we use the subsonic scaling of [Stern et al.](https://arxiv.org/abs/1906.07737), $\omega=3/2$ and $K=[\dot M_{\rm in}v_{\rm circ}^2/(4\pi\Lambda(2v_{\rm circ}^2/3))]^{1/2}$. This approximation guides the mesh. The initial gas profile comes from the steady equations above.

Face `n//2` waits at a finite starting radius (0.08 by default) until $R_a$ catches up, avoiding a singular initial speed. The other moving faces stretch between fixed boundaries and this face. Fluxes use the exact swept volumes of the shells. The trajectory neglects inflow, gravity, ambient pressure and energy losses from the hot interior. Gas crosses the face freely. Compare `analytic` with `contact`, the outermost downward crossing of 50% wind by mass, interpolated between shell centroids. It is NaN until such a crossing exists.

**Initial grading.** The number of cells is fixed within a run. On each side of the moving face let $s$ increase uniformly in shell index from 0 at the face to 1 at the fixed boundary. The fraction of that radial interval covered is

$$
g(s)=f s+(1-f)s^4,\qquad
f_{\rm inner}=0.10,\quad f_{\rm outer}=0.04.
$$

The inner interval runs to `rsrc` and the outer interval to `rout`. By default this grading stretches with the predicted radius. The optional redistribution below uses the same swept-face fluxes to concentrate cells at the measured cooling layer.

**Ambient inflow.** Set `--inflow-cells` ($N_{\rm in}$) to concentrate faces where the initial inflow reaches $T_{\rm cut}$. This works with either mesh trajectory and with stationary controls, even without conduction. Hot profiles that never reach the cutoff keep their usual mesh. At the cutoff radius $r_c$ we request

$$
\Delta r \simeq \frac{|v_r| T_{\rm cut}}{N_{\rm in}(\gamma-1)\rho\Lambda(T_{\rm cut}^+)}.
$$

We distribute extra faces across $0.94$–$1.22\,r_c$ with tapered edges to accommodate a displaced front. The band is anchored to the initial inflow. As the moving mesh overtakes it, the extra concentration fades. Once a cold shell forms, its two tracking faces and the postshock cooling region take priority. At most 60% of the available cells go to the band. If $r_c$ falls inside the fixed source, we instead borrow $\lfloor N/8\rfloor$ cells from the free wind to preserve the inner accretion resolution. The total cell count stays fixed, so check the achieved spacing in `edges`.

A cold radiative shock can have a velocity jump much larger than its sound speed. We bound the PLM velocity slope so each face satisfies $(v_f-v_i)^2/2\le P_i/[(\gamma-1)\rho_i]$. This changes the reconstruction without adding heat or clipping the conserved energy.

## Cooling and conduction

The radiative energy loss per volume is $\rho^2\Lambda(T)$. Use `--amplitude 3 --exponent 0 --cutoff .0025` for $\Lambda=A T^\alpha$ above the cutoff, or `--amplitude 0` to disable cooling in a uniform run. Alternatively, pass `--table file.dat` with two whitespace-separated columns of increasing positive temperatures and positive rates. Each interval is a power law. The final slope extends to higher temperatures. Cooling stops at the first temperature and never heats colder gas. Each isochoric cooling step integrates through all crossed intervals.

Three additive heat transport terms are available. Each defaults to zero. With $T=P/\rho$ and $c_p=\gamma/(\gamma-1)$, the flux is

$$
q=-(\kappa+\rho c_p D)\,\partial_r T+q_{\rm Sp},\qquad
q_{\rm cl}=-\kappa_0 T^{5/2}\partial_r T.
$$

* `--conductivity` supplies $\kappa$, either a constant or a function of $(T,v_r,r)$ in Python.
* `--diffusivity` supplies a constant enthalpy diffusivity $D$ in length squared per time. It transports heat only. At fixed uniform density the corresponding temperature diffusivity is $\gamma D$.
* `--spitzer` supplies $\kappa_0$ in code units, including any suppression factor. By default $q_{\rm Sp}=q_{\rm cl}$. The face flux uses the integral of $\kappa_0 T^{5/2}$ between the two cell temperatures.

Add `--saturation` for $\phi=0.3$, or `--saturation 0.1` to choose $\phi$. We use the [smooth saturated flux prescription](https://www.aanda.org/articles/aa/pdf/2007/05/aa5236-06.pdf#page=3) with the hotter cell supplying the isothermal sound speed $\sqrt T$ and density,

$$
q_{\rm Sp}=\frac{q_{\rm cl}}{1+|q_{\rm cl}|/q_{\rm sat}},\qquad
q_{\rm sat}=5\phi\rho T^{3/2}.
$$

Only the Spitzer term is limited. In Python use `diffusivity=2e-5, spitzer=2e-4, saturation=.3` for the combined model. Omitting either coefficient disables its channel. Set `saturation=0` for classical transport. The following example uses both channels and all three mesh targets.

```sh
.venv/bin/python -m movingmesh.wind --n 256 --rin .05 --rsrc 1 --rout 100 --sonic 10 \
    --amplitude .6299605249474366 --exponent=-.6666666666666666 --cutoff .0158113883008419 \
    --mdot 84.69138 --pdot 0 --power 2710.1242 --diffusivity 2e-5 --spitzer 2e-4 --saturation \
    --inflow-cells 1 --field-cells 2 --cooling-cells 8 --end 2.1 --frames 80 --out output/wind-transport/bubble.npz
```

A custom background conductivity can also be supplied directly.

```python
import jax.numpy as jnp
from movingmesh.physics import Cooling
from movingmesh.wind import simulate

curve = Cooling([.0025, .5, 1., 4.], [1., 3., 3., 1.])
run = simulate(mdot=.01, pdot=.14, power=1., inflow=.003, cooling=curve,
               conductivity=lambda T, v, r: 1.e-5 * jnp.sqrt(T))
print(run["contact"][-1], run["radiated"][-1])
```

### One hydro timestep

The solver uses operator splitting. With $h=\Delta t/2$, the application order is

$$
C(h)\ \to\ D(h)\ \to\ H(\Delta t)\ \to\ D(h)\ \to\ C(h),
$$

where $C$ radiates, $D$ conducts and $H$ advances hydro, mesh motion, gravity and injection. Each thermal operation changes internal energy at fixed shell mass, volume and velocity.

**Cooling.** Within an interval $\Lambda=A T^\alpha$, write $b=(\gamma-1)\rho A$. The exact solution of $dT/dt=-bT^\alpha$ satisfies

$$
T_1^{1-\alpha}=T_0^{1-\alpha}-(1-\alpha)b h
\quad(\alpha\ne1),\qquad
T_1=T_0 e^{-b h}\quad(\alpha=1).
$$

If a shell reaches a table break, the solver subtracts the time to the break and continues down the table. The energy removed is $m_i(T_0-T_1)/(\gamma-1)$. Time variation of density and heat exchange during cooling are sources of splitting error.

**Conduction.** For shell heat capacity $C_i=m_i/(\gamma-1)$, the heat equation is

$$
C_i \frac{dT_i}{dt}=\sum_{j=i\pm1}G_{ij}(T_j-T_i).
$$

For the background and mixing terms, the face conductance is the spherical area divided by the sum of the two half-shell resistances per unit area. A zero coefficient on either side insulates that channel. We add the Spitzer conductance at the face. Both ends of the domain are insulated. Each [SDIRK2](https://tmap8.inl.gov/docs/PRs/292/site/source/timeintegrators/LStableDirk2.html) stage solves a tridiagonal system for all shell temperatures, with diagonal weight $1-1/\sqrt{2}$. For callable or Spitzer conductivity, an implicit predictor supplies the midpoint temperature for both stages. The integrated Spitzer transfer is also capped conservatively if the stage-averaged gradient exceeds the predicted limit.

## Adaptive timesteps

The scheduler recomputes a limit for every moving shell at each synchronization. The wave limit is

$$
h_i=C_{\rm CFL}\frac{\Delta r_i}{c_i+\max(|v_i-w_{i-1/2}|,|v_i-w_{i+1/2}|)}.
$$

Each shell also retains a thermal limit from its last accepted step. If the largest fractional temperature change in any cooling or conduction half step was $f_i$, the next proposal is bounded by $0.045\,\Delta t_i/f_i$. We reject changes above 5%. The source speed $\sqrt{2L/\dot M}$ bounds the innermost step. Steps end at requested snapshot times.

The fine region follows cells whose combined limits are within a factor of two of the shortest. Once a compressed cold layer forms, it also covers the swept shell and wind contact. The compiled interior spans half the grid with redistribution and one third otherwise. Five overlap cells on each side separate the flux cuts from the collapsed predictor cell. The source and physical boundaries remain on the exterior grid.

* If the region fits and the exterior can advance at least three times longer, the exterior takes a step of at most 16 initial fine timesteps. The patch recomputes its own constraints during that interval.
* Otherwise the entire grid takes a single shared step. This includes small grids, widely separated short-step regions and retries after a failed synchronization.

The exterior predictor temporarily replaces the patch interior with one cell. It preserves the gas energy when evaluating the potential at the new centroid. Fine guard states interpolate between the old and predicted exterior states. Both levels follow the same face paths and use the physical truncation radius $r_t$. Only the physical outer face sees the inflow reservoir.

At synchronization, integrated fine fluxes replace the predictor fluxes at both cuts, including conductive heat, potential energy and wind mass. The fine solution replaces all overlapping cells. A failed synchronization discards the entire tentative update and its history rows.

## Output and conservation

The Python return value and the CLI's compressed NumPy archive have the same keys. Read a run with `a = numpy.load("output/flow.npz")`. The first axis of each history is time, including the initial state.

| Key | Meaning |
| --- | --- |
| `t`, `edges`, `analytic`, `contact` | Times, shell faces, reference radius and measured wind radius |
| `field_cells`, `cooling_cells` | Requested cells per cold-edge Field length and local cooling length through the postshock layer. Zero Field target disables the two shell trackers |
| `inflow_cells`, `inflow_cut` | Requested inflow resolution and initial cutoff radius (NaN if disabled or absent) |
| `diffusivity`, `spitzer`, `saturation` | Enthalpy diffusivity, Spitzer normalization and saturation parameter |
| `q` | Density, radial velocity, pressure and wind mass fraction |
| `U` | Shell mass, radial momentum, gas plus potential energy and wind mass |
| `injection`, `source` | Three wind rates and four integrated source rates including injected potential energy |
| `cooling`, `conductivity` | Cooling knots and rates (empty if off), and a constant or the label `callable` for a user function |
| `outward`, `force`, `radiated` | Cumulative net outward boundary fluxes, geometry plus gravity impulse, and total radiated energy |
| `shell_radiated` | Cumulative energy radiated by each moving shell, summed over both source half steps |
| `cfl`, `thermal_peak` | CFL number and the largest accepted fractional temperature changes from cooling and conduction |
| `seconds` | Wall time advancing and writing history, excluding compilation, setup and snapshot output |
| `residual`, `steps`, `substeps`, `retries` | Four budget errors and cumulative counts of synchronizations, accepted fine steps and rejected trials |

The residual is $\sum_i[U_i(t)-U_i(0)]-t\,\mathrm{source}+\mathrm{outward}-(0,\mathrm{force},-\mathrm{radiated},0)$. Radiation includes the ambient cooling flow. It cannot by itself measure wind energy retention.

To find the radiating cells, use `numpy.diff(a["shell_radiated"], axis=0)`. Each difference belongs to a moving shell over that output interval. A snapshot can show gas at the cutoff after it radiated. The shell losses record that energy even though the instantaneous cooling rate has dropped to zero.

## Timestep history

The CLI appends `.npz` when omitted. Both `--out output/wind` and `--out output/wind.npz` write `output/wind.npz` and `output/wind.hst`. In Python, pass `history="output/wind.hst"` to `simulate`. Reusing an output name replaces the previous files. Use `--frames` to set the number of snapshot intervals independently of the history.

```python
from movingmesh.history import read_history

h = read_history("output/flow.hst")
s = h[h["level"] == 0]
luminosity = s["dE_rad"] / s["dt"]
energy_radiated = s["dE_rad"].sum()
```

**Use level 0 for whole-domain sums.** It contains one row per accepted global step or synchronization. Level 1 resolves each accepted substep inside the moving patch, excluding guard cells. Those losses already contribute to level 0. Adding both levels double counts the patch. Rejected trials and discarded predictors leave no records.

| Columns | Meaning over the recorded region |
| --- | --- |
| `t`, `dt`, `level` | End time, step duration and time level |
| `lo`, `hi` | Cell range `[lo, hi)` covered by this row |
| `dE_rad` | Energy radiated during this step, summed over both cooling half steps |
| `dE_cd`, `dE_fs` | Contact and forward-shock contributions. The remainder is background cooling |
| `E_th`, `E_kin`, `p_r` | End-of-step thermal energy, kinetic energy and radial momentum |
| `R_cd`, `R_fs` | Half-wind tracer radius and outer face of the last ambient-dominated cell with $\rho>1.1\rho_0$ |
| `M_cold` | Ambient mass in all swept, ambient-dominated cells with $\rho>4.1\rho_0$ and $T<1.2T_{\rm cut}$ |

For a cooling flow, $\rho_0$ is the initial steady profile evaluated at the current cell radius. The forward-shock radius is a compression proxy. The mesh, timestep scheduler and history use the same cold shell. Outside the wind source, select ambient-dominated cells with $\rho>4.1\rho_0$ and $T<1.5T_{\rm cut}$. If several cold bands exist, follow the connected band containing the largest $\rho/\rho_0$. This keeps the divider inside cold gas during shell formation.

The cooling split bisects that band in radius. The contact band extends inward from the temperature drop by half the distance from that drop to the shock. The shock band ends at the shock, excluding cooling in the upstream halo. Classification uses the end of each recorded step. Missing crossings and unresolved partitions are NaN. The total loss is always recorded.

Each file starts with one ASCII line of space-separated column names followed by little-endian float64 rows. The solver writes batches of about 4,096 rows and flushes at snapshots. Call `read_history` again to map newly completed rows during a run.

## Resolving a cold interface

Set `--field-cells` and `--cooling-cells` (`field_cells` and `cooling_cells` in Python) to follow both fronts with a fixed cell count. For example, the fast-cooling run uses

```sh
.venv/bin/python -m movingmesh.wind --n 512 --conductivity 1e-5 --cfl .175 \
    --field-cells 4 --cooling-cells 16 --end .7 --frames 700 --out output/fast.npz
```

After the run, plot the six snapshots from `output/fast.npz` with the commands below. The script writes `output/profiles.png` and uses the published figure’s `dbfplot` style when available.

```sh
uv pip install matplotlib
.venv/bin/python examples/profiles.py
```

The central face initially follows the analytic expansion. When the swept density peak exceeds $4.1\rho_0$ and its cooling time drops below the age, the mesh concentrates around that peak. Once a cold shell forms, two faces independently follow its $1.5T_{\rm cut}$ crossings. The inner face follows the temperature drop from the bubble, which can move relative to the wind tracer. The second follows the temperature rise into the shocked ambient gas. The mesh keeps approximately $N/10$ cells between them with fine spacing at both ends. A limit on their closing speed protects the intervening cells during rapid collapse.

The inner spacing $h_F$ targets $\lambda_{F,\mathrm{edge}}/N_F$ using the hot-side pressure and the cooling rate just above the cutoff,

$$
\lambda_{F,\mathrm{edge}}=\frac{\sqrt{\kappa(T_{\rm cut})T_{\rm cut}^3/\Lambda(T_{\rm cut}^+)}}{P_{\rm hot}}.
$$

The Field estimate uses the combined conductivity at the cold edge, including the Spitzer limiter evaluated with the local gradient. At every synchronization, each cell between the outer cold edge $r_b$ and the shock gets its own cooling length. With upstream state $(\rho_1,v_1)$, the mesh estimates the local shock-frame speed from steady mass conservation,

$$
\ell_i=\frac{\rho_1|v_i-v_1|}{\max(\rho_i-\rho_1,0.1\rho_1)}
\frac{T_i}{(\gamma-1)\rho_i\Lambda(T_i)},\qquad
h_i=\max\left(h_F,\min\left[\frac{\ell_i}{N_c},h_F+\frac{2.5(r_i-r_b)}{N_c}\right]\right).
$$

The outer mesh relaxes toward equal increments of $\int dr/h_i$. The spacing grows gradually away from the cold edge. The floor $h_F$ limits the timestep cost when the advective cooling length becomes very short. If the requested cell count exceeds the layer's share of the mesh, the solver scales the spacings up together and keeps a buffer ahead of the shock. Check the achieved $\ell_i/\Delta r_i$ and warm-layer width when assessing convergence. For a resolution sweep, scale both targets with the total cell count.

The wind source and outer boundary stay fixed. Both concentrations move through the ordinary swept-face fluxes with no restart or remap.
