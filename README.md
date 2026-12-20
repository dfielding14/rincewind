# Spherical wind bubbles

The `wind-1d` branch evolves a continuously driven wind in concentric spherical shells. It uses JAX in double precision, piecewise linear reconstruction, moving-face HLLC fluxes with an HLLE fallback, and two-stage RK2 for hydro. The full multidimensional code lives on `main`.

## Run a pair

From this directory with Python 3.11 or newer, install in a separate environment. These two runs share the wind, cooling curve and conductivity.

```sh
uv venv --python 3.12
uv pip install -e '.[test]'
.venv/bin/python -m pytest -q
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

## Numerical methods

The defaults are PLM, RK2 and backward Euler conduction. Select each method independently in Python or from the command line.

```sh
.venv/bin/python -m movingmesh.wind --reconstruction ppm --integrator rk3 \
    --diffusion sdirk2 --conductivity 1e-5 --cool-limit .05 --conduct-limit .05 \
    --out output/high-order.npz
```

* `ppm` fits a parabola to three spherical shell averages of the conserved gas and tracer, using the $r^2$ volume weight on the actual mesh. At extrema or steep transitions, the face values revert to the limited linear reconstruction. This is a compact parabolic reconstruction without contact steepening. See [Mignone (2014)](https://arxiv.org/abs/1404.0537) for the geometry of the fit.
* `rk3` uses three-stage SSPRK3 for the hydrodynamic update, including the wind and gravity. The enclosed volumes and gas integrals use the same stage weights. The last face speed enforces the exact net swept volume. The RK weights for boundary fluxes and forces are $1/6,1/6,2/3$.
* In smooth flow, the temporal order of the complete split calculation is at most two with cooling and at most one with backward Euler conduction. Use `sdirk2` for a second-order heat update. Neither the smooth-flow order nor the temperature limits bound errors at an unresolved shock or cooling layer.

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

**Conduction.** The face conductance $G_{ij}$ includes the spherical area divided by the sum of the two half-shell resistances per unit area. A zero conductivity on either side insulates that face. With $C_i=m_i/(\gamma-1)$ the backward Euler step solves

$$
C_i(T_i^+-T_i^-)=h\sum_{j=i\pm1}G_{ij}(T_j^+-T_i^+).
$$

The unknown temperatures on both sides of every face give a tridiagonal linear system. Each face exchanges equal and opposite energy. Both domain ends are insulated. Backward Euler freezes $\kappa$ at the beginning of the substep. [SDIRK2](https://tmap8.inl.gov/docs/PRs/292/site/source/timeintegrators/LStableDirk2.html) uses two implicit stages with diagonal weight $1-1/\sqrt{2}$. For callable conductivity, an extra backward Euler half-step predicts the midpoint temperature for evaluating $\kappa$ in both stages. There is no nonlinear iteration.

**Timestep control.** The solver starts from the moving-mesh CFL and wind-speed limits. It measures $|T_{\rm after}-T_{\rm before}|/T_{\rm before}$ separately for cooling and conduction in every shell, before and after hydro. The defaults `cool_limit=.05` and `conduct_limit=.05` allow up to 5% per operator per half step. If any limit is exceeded, the entire step is discarded and retried at half the timestep. No wind, radiation or boundary flux is counted twice. The next proposal uses 90% of the inferred thermal limit, subject to the hydro CFL. Set either limit to zero to disable that constraint. To reproduce the former CFL-only scheme use `--cool-limit 0 --conduct-limit 0`.

Run `.venv/bin/python benchmarks/orders.py` for the resolution and time refinement study. It uses the same physical wind in both atmospheres and a separate steep cooling table in uniform gas. For the time study, the reference on each mesh has CFL $0.35/16$ and both limits set to 0.00625. The cooling-history error sums the absolute differences in radiated energy in 50 equal time bins, normalized by the total reference radiation. This catches errors in the timing of losses that can cancel in the final energy. The reference is numerical and retains spatial error.

### Measured tradeoffs

These runs used 256 shells, $\kappa=10^{-5}$, CFL 0.35, PLM and RK2 on an M4 Max CPU. Each runtime is relative to its own CFL-only run, excluding JIT compilation. The two uniform runs differ only in their cooling law.

| Thermal caps per half step | Constant cooling history error | Runtime | Steep table history error | Runtime |
| --- | ---: | ---: | ---: | ---: |
| Off | 0.919% | 1.0× | 2.063% | 1.0× |
| Cooling 5% only | 1.231% | 1.2× | 3.965% | 1.3× |
| Conduction 5% only | 0.092% | 3.6× | 0.198% | 3.1× |
| Both 5% | 0.092% | 3.4× | 0.309% | 3.2× |
| Both 2.5% | 0.039% | 6.9× | 0.105% | 6.3× |

At 128 shells the steep table gave 0.415% with both caps off and 0.490% with both at 5%. Changing the timestep can shift a thin shell relative to the mesh. Check both spatial and time refinement for each new problem. In the 256-shell cooling inflow even the CFL-only history error was below 0.001%.

The smooth test moves the mesh through stationary gas with $\rho=1+r^3$ and constant pressure. Halving shell widths and timesteps reduced the relative mass error by a factor of four with PLM/RK2 and eight with PPM/RK3. In the bubbles, switching from RK2 to RK3 alone cost about 30% more and barely changed the integrated losses. PPM/RK2 brought the inflow contact closer to the 1,024-shell result but moved the uniform contact farther away.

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
| `reconstruction`, `integrator`, `diffusion`, `cfl` | Selected methods and CFL number |
| `thermal_limits`, `thermal_peak` | Limits and largest accepted fractional changes, cooling first, then conduction. An infinite limit is disabled |
| `seconds` | Wall time spent advancing and synchronizing, excluding compilation, setup and output |
| `residual`, `steps`, `retries` | Four budget errors and cumulative accepted and rejected step counts |

The residual is $\sum_i[U_i(t)-U_i(0)]-t\,\mathrm{source}+\mathrm{outward}-(0,\mathrm{force},-\mathrm{radiated},0)$. Radiation includes the ambient cooling flow. It cannot by itself measure wind energy retention.
