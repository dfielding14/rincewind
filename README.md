# Spherical wind bubbles

The `wind-1d` branch evolves a continuously driven wind in concentric spherical shells. It uses double-precision JAX, PLM, moving-face HLLC fluxes with an HLLE fallback for nonphysical star states, RK2 hydro, exact piecewise cooling and SDIRK2 conduction. The full multidimensional code lives on `main`.

## Run a pair

From this directory with Python 3.11 or newer, install in a separate environment. These two runs share the wind, cooling curve and conductivity.

```sh
uv venv --python 3.12
uv pip install -e .
.venv/bin/python -m movingmesh.wind --conductivity 1e-5 --out output/uniform.npz
.venv/bin/python -m movingmesh.wind --conductivity 1e-5 --inflow .003 --out output/flow.npz
```

All quantities use consistent code units with $T=P/\rho$ and $\gamma=5/3$. The defaults are 256 shells, $0.01\le r\le3$, $t_{\rm end}=1$ and 50 output intervals. Set `--rin`, `--rout`, `--n`, `--end` and `--frames` to change these. Use a domain large enough to contain the forward shock.

## Wind source

The first $\max(2,\lfloor N/32\rfloor)$ shells are fixed between `rin` and `rsrc` (default 0.04). They receive mass, outward radial momentum and gas energy at constant rates per unit volume. The integrated rates are `--mdot .01 --pdot .14 --power 1`. The injected material has

$$
v_{\rm inj}=\dot p/\dot M,\qquad
L_{\rm th}=L-\dot p^2/(2\dot M)\ge0.
$$

Set `--pdot 0` for purely thermal driving. The inner edge reflects. The flux crossing `rsrc` emerges from the solution and can differ from the source rates because of storage, pressure forces, gravity and cooling. A passive mass fraction marks injected gas. All gas in a shell shares one temperature and one cooling law.

## Ambient gas

* With `--inflow 0` the gas starts at rest with `--rho0 1 --p0 .0025`, gravity is off and the outer edge is transmissive. The default ambient temperature is at the cooling cutoff. Hotter initial gas can cool.
* With positive `--inflow`, its value is the inward mass rate $\dot M_{\rm in}$. The potential is a singular isothermal sphere with circular speed `--vc 1`, truncated at $r_t=$ `rout`. Inside, $\Phi=v_c^2[\ln(r/r_t)-1]$. Outside, $\Phi=-v_c^2 r_t/r$. The grid excludes $r=0$.

For the inflow, we solve the steady equations before switching on the wind and conduction,

$$
4\pi r^2\rho v=-\dot M_{\rm in},\qquad
v\frac{dv}{dr}=-\frac{1}{\rho}\frac{dP}{dr}-\frac{v_c^2}{r},\qquad
v\frac{d\ln(P/\rho^\gamma)}{dr}
=-(\gamma-1)\frac{\rho^2\Lambda(T)}{P}.
$$

To select a solution with only one adjustable ambient rate we impose $T(r_t)=2v_c^2/3$ and $d\ln T/d\ln r=0$ at `rin`. These are modeling choices. Initialization fails if the solver cannot find a hot, subsonic solution throughout the domain. During evolution the outer reservoir supplies the specified mass flux and the initial outer entropy. The interior supplies the pressure.

## Mesh and contact

For a reference density $\rho=K r^{-\omega}$, the energy-driven thin-shell solution gives the mesh trajectory ([Geen & de Koter, Appendix A](https://doi.org/10.1093/mnras/stab3245)),

$$
R_a=Ct^\eta,\quad \eta=\frac{3}{5-\omega},\quad
C^{5-\omega}=\frac{(3-\omega)L}{2\pi K\eta[(4-\omega)\eta-1](1+2\eta)}.
$$

For a uniform medium, $\omega=0$, $K=\rho_0$ and $R_a^5=125 L t^3/(154\pi\rho_0)$. For the cooling flow we use the subsonic scaling of [Stern et al.](https://arxiv.org/abs/1906.07737), $\omega=3/2$ and $K=[\dot M_{\rm in}v_c^2/(4\pi\Lambda(2v_c^2/3))]^{1/2}$. This approximation guides the mesh. The initial gas profile comes from the steady equations above.

Face `n//2` waits at a finite starting radius (0.08 by default) until $R_a$ catches up, avoiding a singular initial speed. The other moving faces stretch between fixed boundaries and this face. Fluxes use the exact swept volumes of the shells. The trajectory neglects inflow, gravity, ambient pressure and energy losses from the hot interior. Gas crosses the face freely. Compare `analytic` with `contact`, the outermost downward crossing of 50% wind by mass, interpolated between shell centroids. It is NaN until such a crossing exists.

**Resolution near the shell.** The number of cells is fixed. On each side of the moving face let $s$ increase uniformly in shell index from 0 at the face to 1 at the fixed boundary. The fraction of that radial interval covered is

$$
g(s)=f s+(1-f)s^4,\qquad
f_{\rm inner}=0.10,\quad f_{\rm outer}=0.04.
$$

The inner interval runs to `rsrc` and the outer interval to `rout`. This concentrates shells on both sides of the predicted radius. Cells far from it get wider. The map is monotone and linear in the moving radius, so ordinary swept-face fluxes suffice. In a strongly stalled bubble, check the measured contact against the mesh before interpreting the losses.

A cold radiative shock can have a velocity jump much larger than its sound speed. We bound the PLM velocity slope so each face satisfies $(v_f-v_i)^2/2\le P_i/[(\gamma-1)\rho_i]$. This changes the reconstruction without adding heat or clipping the conserved energy.

## Cooling and conduction

The radiative energy loss per volume is $\rho^2\Lambda(T)$. Use `--amplitude 3 --exponent 0 --cutoff .0025` for $\Lambda=A T^\alpha$ above the cutoff, or `--amplitude 0` to disable cooling in a uniform run. Alternatively, pass `--table file.dat` with two whitespace-separated columns of increasing positive temperatures and positive rates. Each interval is a power law. The final slope extends to higher temperatures. Cooling stops at the first temperature and never heats colder gas. Each isochoric cooling step integrates through all crossed intervals.

Use `--conductivity` for a nonnegative constant (default zero), or supply a JAX function of temperature, signed radial velocity and radius in Python.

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

The face conductance $G_{ij}$ is the spherical area divided by the sum of the two half-shell resistances per unit area. A zero conductivity on either side insulates the face. Both ends of the domain are insulated. Each [SDIRK2](https://tmap8.inl.gov/docs/PRs/292/site/source/timeintegrators/LStableDirk2.html) stage solves a tridiagonal system for all shell temperatures, with diagonal weight $1-1/\sqrt{2}$. For callable conductivity, an implicit predictor supplies the midpoint temperature for evaluating $\kappa$ in both stages.

**Timestep.** The hydro CFL and source speed bound each proposal. In every shell, each cooling and conduction half step must satisfy $|\Delta T|/T_{\rm before}\le 0.05$. If any change exceeds 5%, the entire step is discarded and retried at half the timestep. Only accepted steps contribute to the budgets.

## Output and conservation

The Python return value and the CLI's compressed NumPy archive have the same keys. Read a run with `a = numpy.load("output/flow.npz")`. The first axis of each history is time, including the initial state.

| Key | Meaning |
| --- | --- |
| `t`, `edges`, `analytic`, `contact` | Times, shell faces, reference radius and measured wind radius |
| `q` | Density, radial velocity, pressure and wind mass fraction |
| `U` | Shell mass, radial momentum, gas plus potential energy and wind mass |
| `injection`, `source` | Three wind rates and four integrated source rates including injected potential energy |
| `cooling`, `conductivity` | Cooling knots and rates (empty if off), and a constant or the label `callable` for a user function |
| `outward`, `force`, `radiated` | Cumulative net outward boundary fluxes, geometry plus gravity impulse, and total radiated energy |
| `shell_radiated` | Cumulative energy radiated by each moving shell, summed over both source half steps |
| `cfl`, `thermal_peak` | CFL number and the largest accepted fractional temperature changes from cooling and conduction |
| `seconds` | Wall time advancing and writing history, excluding compilation, setup and snapshot output |
| `residual`, `steps`, `retries` | Four budget errors and cumulative accepted and rejected step counts |

The residual is $\sum_i[U_i(t)-U_i(0)]-t\,\mathrm{source}+\mathrm{outward}-(0,\mathrm{force},-\mathrm{radiated},0)$. Radiation includes the ambient cooling flow. It cannot by itself measure wind energy retention.

To find the radiating cells, use `numpy.diff(a["shell_radiated"], axis=0)`. Each difference belongs to a moving shell over that output interval. A snapshot can show gas at the cutoff after it radiated. The shell losses record that energy even though the instantaneous cooling rate has dropped to zero.

## Timestep history

Each command writes a binary `.hst` file beside the snapshot archive. In Python, pass `history="output/wind.hst"` to `simulate` or a study's `run` to enable it. Each run replaces its file. The shell formation study uses one continuous history through both mesh changes.

```python
from movingmesh.history import read_history

h = read_history("output/fast.hst")
s = h[h["level"] == 0]
luminosity = s["dE_rad"] / s["dt"]
energy_radiated = s["dE_rad"].sum()
```

**Use level 0 for whole-domain sums.** It contains one row per accepted global step or synchronization. Level 1 resolves each accepted substep inside the moving patch, excluding guard cells. Those losses already contribute to level 0. Adding both levels double counts the patch. Rejected trials and discarded predictors leave no records.

| Columns | Meaning over the recorded region |
| --- | --- |
| `t`, `dt`, `level` | End time, step duration and time level |
| `dE_rad` | Energy radiated during this step, summed over both cooling half steps |
| `dE_cd`, `dE_fs` | Contact and forward-shock contributions. The remainder is background cooling |
| `E_th`, `E_kin`, `p_r` | End-of-step thermal energy, kinetic energy and radial momentum |
| `R_cd`, `R_fs` | Half-wind tracer radius and outer face of the last cell with $\rho>1.1\rho_0$ |
| `M_cold` | Ambient mass with $\rho>4.1\rho_0$ and $T<1.2T_{\rm cut}$ |

The cooling split uses the end-of-step cold layer described below. It can differ slightly from classifying a whole snapshot interval at its final time. Missing crossings and unresolved partitions are NaN. The density-based shock, cold mass and partition require a uniform ambient medium. The partition also requires a cold shell and a shock within the recorded region. Total cooling is available throughout.

Each file starts with one ASCII line of space-separated column names followed by little-endian float64 rows. The solver writes batches of about 4,096 rows and flushes at snapshots. Call `read_history` again to map newly completed rows during a run.

## Contact and shock convergence

The separate study in `studies/field_length.py` restarts a developed uniform bubble, so the initial state is identical across all refinements of a given base grid.

```sh
.venv/bin/python -m movingmesh.wind --n 1024 --conductivity 1e-5 --out output/base.npz
.venv/bin/python studies/field_length.py output/base.npz 0 1 2 4 8 16
.venv/bin/python studies/field_length.py output/base.npz 4 8 16 --shock 32
```

Use the default uniform unit-density ambient gas, constant positive conductivity and constant cooling above the cutoff. At $t=0.94$ the study subdivides the two shells around the inner temperature drop, preserving the conserved densities of each parent. The target spacing is the local Field length divided by the requested number of shells. Zero keeps the base grid. Following [Koyama & Inutsuka (2004)](https://arxiv.org/abs/astro-ph/0302126), we use

$$
\lambda_F=\sqrt{\frac{\kappa T}{\rho^2\Lambda(T)}},\qquad
\lambda_{F,\mathrm{edge}}=\frac{1}{P_{\rm hot}}\sqrt{\frac{\kappa T_{\rm cut}^3}{\Lambda(T_{\rm cut}^+)}}.
$$

The second expression extrapolates from the nearest warm cell at constant pressure. It gives the minimum length on the cooling side even when no intermediate temperature is present yet. The study sets the spacing once, then moves the patch with the $1.5T_{\rm cut}$ crossing. The patch needs an established cold shell and a short enough interval that the front stays within its wings. All restarts use the larger of the two face-relative wave speeds for the CFL bound and retain the 5% thermal limit. The forward shock follows the original mesh trajectory. `--shock` independently subdivides a band around that shock.

The script prints mean luminosities over $0.97<t\le1$ from accepted cooling losses. The divider lies halfway across the contiguous cold gas ($T\leq1.5T_{\rm cut}$) outside the inner temperature drop. This keeps a thick, still-cooling postshock layer on the shock side. The optional `divide` argument of `luminosities` is a fraction of this cold width. The contact region reaches inward from the drop by half the distance from the drop to the outermost cell with $\rho>1.1$. More central radiation is reported separately. All restart budgets start at zero. These are spatial measurements of cooling, independent of the wind tracer.

## Local stepping through shell formation

Run the two uniform gas experiments from $t=0$ with the same wind as above. Set `--frames 4` for four snapshot intervals per stage. Every accepted timestep still goes into the history. Snapshot times are synchronization points, so changing the cadence can shift individual steps. The study defaults to a fast clock spanning the contact and forward shock, with second-order Runge–Kutta–Legendre (RKL2) conduction. The main solver retains global steps and SDIRK2.

```sh
.venv/bin/python -m studies.shell_formation fast --out output/fast
.venv/bin/python -m studies.shell_formation slow --out output/slow
.venv/bin/python -m studies.shell_formation fast --clock global --diffusion sdirk --out output/ref
```

| Case | $\Lambda$ | $T_{\rm cut}=P_0$ | Refine swept gas | Track cold edge | End |
| --- | ---: | ---: | ---: | ---: | ---: |
| fast | 3 | 0.0025 | 0.068 | 0.140 | 0.7 |
| slow | 1 | 0.005 | 0.140 | 0.272 | 1.0 |

Both start with 512 shells by default (`--n`), $\rho_0=1$ and $\kappa=10^{-5}$. Before any compressed ambient gas cools, split the shocked ambient layer and 14 upstream cells into 16 children each, retaining the original face trajectories. Once at least half the swept mass is cold ($\rho>4.1$, $T<1.2T_{\rm cut}$), place four cells per local Field length at the inner temperature drop and divide the outer radiating band by another factor of four. The mesh follows the $1.5T_{\rm cut}$ crossing. Each child inherits its parent's conserved densities. The times and band widths are calibrated for these two tests. The study checks the cold fraction at both switches and verifies coverage at every output.

Choose `--clock global`, `--clock contact` or `--clock shell` for the last stage. The local methods collapse the selected fine region into one cell for the coarse predictor, interpolate guard states in time, and advance the patch at its own CFL and thermal limits. At synchronization the integrated fine fluxes, including heat, replace both coarse interface fluxes. Faces move throughout. The coarse step is at most `--ratio` (default 16) times the proposed fine step. All methods enforce the 5% thermal limit. The default CFL is 0.175.

Both SDIRK2 and [RKL2](https://arxiv.org/abs/1702.05487) accept a scalar or a JAX function of temperature, velocity and radius. RKL2 predicts the midpoint with a half super-step, then recomputes the conductances and stage count for a full step from the initial state. A constant coefficient skips the predictor. The contact mesh requires positive conductivity at the cold edge. For example, from Python use

```python
from studies.shell_formation import rkl2, run

def kappa(T, v, r):
    return 1.e-5*(1 + 2*T/(.05+T))

start, collapse, final = run('slow', 'shell', rkl2, 16, .175, kappa)
```

The three mesh sizes produce `fast-start.npz`, `fast-collapse.npz` and `fast.npz` for the fast case. Adjacent stages share the switch time. Each starts its own cumulative budgets and timer. Sum the three final values for whole-run totals. For local steps, `steps` counts synchronizations and `substeps` counts accepted fine steps. Use `studies.field_length.luminosities` on the final archive. To compare different cadences, sum the actual energy lost over each common time bin and divide by its duration.

Sharp luminosity spikes can occur as individual cells reach the cooling cutoff at the back of the forward shock. Use `--n 1024` to double the launch resolution, or `--shock 8` to double only the post-collapse shock resolution. The Field-length target stays fixed in either test. Check convergence of both the light curve and its mean. The time at which the swept gas cools can shift when changing resolution. Compare individual late pulses using the same restart state.
