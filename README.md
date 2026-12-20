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

The heat flux is $-\kappa\,dT/dr$ with insulated boundaries. Half steps of cooling and conduction bracket hydro in reverse order. Conduction uses an implicit tridiagonal solve with coefficients frozen for each half step, which is first order in time. Check time and spatial resolution when measuring interface losses.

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
| `residual`, `steps`, `retries` | Four budget errors and cumulative accepted and rejected step counts |

The residual is $\sum_i[U_i(t)-U_i(0)]-t\,\mathrm{source}+\mathrm{outward}-(0,\mathrm{force},-\mathrm{radiated},0)$. Radiation includes the ambient cooling flow. It cannot by itself measure wind energy retention.
