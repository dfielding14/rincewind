[Rincewind](../README.md) · [Physics](physics.md) · [Moving budgets](outputs.md#follow-moving-boundaries)

# Turbulent heat transport at the wind contact

Use `--turbulence` to evolve the local strength of turbulent fluctuations and use it to conduct heat in the shocked gas. This is an **experimental one-equation closure**. It replaces the constant `--diffusivity` in that run. Both options default to off.

This page describes the default turbulent closure. See [alternative turbulence models](turbulence-models.md) to vary the instability driver, evolve the eddy length or change the heat flux.

The [model](../rincewind/turbulence.py) combines the instability and eddy scale in [Duffell (2016), equations 7 and 20–37](https://arxiv.org/pdf/1504.02200#page=4) with the mixing conductivity in [El-Badry et al. (2019), equation 21](https://arxiv.org/pdf/1902.09547#page=6). Duffell diffused all conserved densities in a supernova remnant. Here turbulence transports heat and its own intensity. It leaves the gas mass, momentum and wind mass to the Euler solver. This preserves the ambient mass coordinates used for parcel tracking.

## Try it

These two commands write a wind in uniform gas and one in a gravitational cooling flow.

```sh
python -m rincewind.wind --n 96 --end .03 --frames 6 --turbulence \
    --moving-budgets --out output/turbulent-wind.npz
python -m rincewind.bubble 10 30 8 --n 128 --end 2 --frames 10 --turbulence \
    --moving-budgets --out output/turbulent-flow.npz
```

Use `turbulence=True` in Python for the same defaults. To change the coefficients, pass a `Turbulence` configuration to `bubble` or `simulate`. For example, a prescribed initial rms Mach number gives the swept gas a source of fluctuations even when the contact is stable to Rayleigh–Taylor modes. The incoming reservoir and newly injected wind carry zero intensity.

```python
from rincewind.bubble import bubble
from rincewind.turbulence import Turbulence

model = Turbulence(initial_mach=.05, decay=2.)
a = bubble(10, 30, 8, n=128, end=2, frames=10,
           turbulence=model, moving_budgets=True)
```

The shocked layer must be resolved for this model to switch on. **Check the allowed faces before interpreting zero heat flux.** Small or vanishing transport can also be physical within the model. A decelerating light wind pushing a dense exterior can be stable, and an exactly isobaric jump alone does not drive turbulence.

## Evolved quantity

Write $X=\langle |\delta\mathbf v|^2\rangle/c_s^2$ for the turbulent Mach number squared and $c_s^2=\gamma P/\rho$. Each shell carries $M X$. The model infers an eddy speed, correlation length and diffusivity,

$$
u_{\rm t}=c_s\sqrt X,\qquad
L=r\sqrt X,\qquad
D=C u_{\rm t}L=C r c_s X.
$$

The estimate of $L$ assumes a roughly spherical expanding flow with expansion rate of order $c_s/r$. Only $X$ is evolved. It is a dimensionless proxy for fluctuations. There is no independent turbulent energy reservoir, turbulent pressure, viscous stress or dissipative heating. The equations add no energy to the gas. They also omit shear-driven stirring and any angular structure of a cooling shell.

In a [flow tube](geometry.md), the solver uses the local cross section $\mathcal A(r)$, cell volumes and volume centroids for transport. The default is $\mathcal A(r)=4\pi r^2$. The eddy length and its optional bounds still scale with radius, and the optional instability filter averages over log radius. These choices are uncalibrated in narrowing or flaring tubes.

Before limiting the fluxes, the extra outward heat flux per unit area is $-\rho D\,\partial_r T$. Here $T=P/\rho$, so the temperature diffusivity at constant density is $(\gamma-1)D$. In eligible gas the intensity equation is

$$
\partial_t(\rho X)+\frac{1}{\mathcal A(r)}\partial_r
  \left[\mathcal A(r)\left(\rho v X-\rho D\,\partial_r X\right)\right]
=\rho\left[(A+B X)\left(1-\frac{X}{X_{\max}}\right)\Gamma
             -E\frac{c_s}{r}X\right],
\qquad
\Gamma\simeq\frac{\sqrt{\max(0,-(\partial_r P)(\partial_r\rho))}}{\rho}.
$$

The two one-sided gradient products contribute equally, with zero weight from blocked stencils. The code caps $\Gamma$ at $c_s/[r\sqrt{\max(X,A)}]$ to limit sensitivity to unresolved gradients. The seed term allows growth from zero. The nonlinear factor limits the rms speed and the decay rate uses the inverse turnover time $u_{\rm t}/L=c_s/r$. Outside the eligible layer only advection and decay remain.

| Python option | Default | Meaning |
| --- | --- | --- |
| `seed` | $1.18\times10^{-5}$ | $A$, additive production in unstable gas |
| `growth` | $1.2$ | $B$, amplification of existing fluctuations |
| `mixing` | $0.102$ | $C$, efficiency of turbulent diffusion |
| `decay` | $1$ | $E$, decay per turnover time |
| `max_mach` | $0.3$ | $\sqrt{X_{\max}}$, positive and at most one |
| `initial_mach` | $0$ | Uniform initial $\sqrt X$, at most `max_mach` |

Duffell fitted $A,B,C$ with zero decay to axisymmetric adiabatic remnant simulations. Rincewind uses those three values as starting points. The decay, growth ceiling, shock exclusion and flux limits are modeling choices. **These coefficients have no calibration for radiative galactic winds.**

## Keep turbulent heat out of upstream gas

A bound on heat power alone still allows a diffusive precursor. The [eligibility test](../rincewind/turbulence.py) sets both turbulent links to **exactly zero** outside a contiguous layer around the wind contact. The solver recalculates the layer in each thermal half-step.

1. Find the outermost downward crossing of wind fraction $1/2$. Look for a reverse shock in wind and a forward shock in ambient gas, one on each side. A missing contact or shock switches off turbulent transport and production everywhere. This includes the wind-off control.
2. Flag converging faces where pressure and density change in the same direction, the pressure jump exceeds 2.5% of the lower pressure, and the velocity drop exceeds 2.5% of the sound speed on the less dense side. A drop above 25% of that sound speed also counts even without a pressure jump. **Confirming** a shock requires a local peak responsible for more than 30% of the converging velocity jumps over five faces. Across the four cells centered on the face, downstream density and pressure must exceed upstream values by 8%, mass conservation must give supersonic incoming flow in the shock frame, and $|\Delta\ln(P/\rho^\gamma)|>10^{-4}$. This rejects smooth isentropic compression. Entropy can fall across a radiating shock.
3. Starting from the contact, stop at the **nearest** flagged compression on each side, even if a second, stronger shock lies farther away. Exclude two cells on each side of every flagged face. Also stop where the gas is sonic or faster relative to the contact. Exchange requires **both** cells of a face to lie in the remaining interval. If the contact itself falls in the excluded cells, the interval is empty.

All speed tests use velocity differences. The shock can be advancing, stalled or retreating. This conservative selection can also suppress real transport when a shock is unresolved or a shell collapses close to the contact. Its reliability depends on the identification of the two shocks and the wind tracer. It does not prevent hydrodynamic waves, numerical advection or physical electron conduction from changing the upstream gas.

Within the layer use the arithmetic mean of $X$ and the smaller sound speed for $u_{\rm t}$ at a face. Half-cell resistances add with conductivity $\rho D_f$, where $D_f=C r_f u_{\rm t}\sqrt{X_f}$. Heat and intensity have separate flux bounds per unit area,

$$
|q_{\rm t}|\leq u_{\rm t}\min(P_L,P_R),\qquad
|f_X|\leq u_{\rm t}\min(\rho_L,\rho_R)\max(X_L,X_R).
$$

Prescribed conductivity and flux-limited Spitzer conduction use their original separate solve. Neither inherits the shock guard. A physical conductive precursor is still possible. The old constant $D$ can also produce a precursor, so this option excludes both `diffusivity>0` and `precursor_cells>0`.

## Numerics and diagnostics

The [integrator](../rincewind/advance.py) uses the ALE mass flux and donor-cell $X$ in both hydro stages. At fixed shell mass it splits local growth and decay about the exchange step. The backward Euler solve with frozen links returns **integrated face transfers**. The code reapplies the speed bounds, limits each face to half the available donor inventory and limits incoming intensity to half the receiver's remaining capacity. A transfer is subtracted from one neighbor and added to the other. Both ends are insulated. Donor-cell advection and backward Euler exchange are first order. Thermal step rejection, parcel entropy increments and moving-face heat budgets include the turbulent channel.

Clipping the transfer through one face can leave too much outgoing heat through the next. When any transfer is clipped, the solver checks for new extrema within each connected interval of active links. If a bound is violated beyond roundoff, the transfer through each face in that interval is restricted to conservative pairwise averaging for this step. Each neighbor can contribute at most half the cell weight. This prevents new extrema across the interval and suppresses exchange through initially flat faces in that interval for one step. It also protects the variance and evolved length. See the [four-cell counterexample and tests](../tests/test_heat_extrema.py).

This mode disables subcycling because a merged predictor cell could span a shock. The usual moving mesh follows the tracer. `field_cells` requires an independent prescribed or Spitzer conductivity and uses only that physical Field length. The separate [`shell_cells` option](#refine-the-shell-without-adding-conductivity) estimates a cold shell thickness without adding physical conductivity. Neither option directly targets a turbulent Field length.

The extra column in a checkpoint contains $M X$. Restart and conservative cell splitting preserve it. Snapshot `q`, `U`, `source`, `outward` and `residual` retain their original four components. In addition to the coefficient names and values in `turbulence_names` and `turbulence_parameters`, enabled runs include these arrays.

| Array | Location | Meaning |
| --- | --- | --- |
| `turbulent_mach2` | Cell | $X$ |
| `turbulent_diffusivity` | Cell | Nominal $C r c_s X$ before masking and saturation |
| `turbulent_growth_rate` | Cell | Eligible, capped $\Gamma$ |
| `turbulent_blocked` | Face | True at both boundaries and wherever the eligibility test forbids exchange |
| `turbulent_conductance` | Face | Instantaneous allowed heat power per temperature difference |
| `turbulent_power` | Face | Instantaneous signed outward heat power |
| `turbulent_outward` | Output | Cumulative net outward boundary transport of $M X$ |

An advected cell can have nonzero $X$ and nominal $D$ while both its faces are blocked. To check leakage, inspect **face power**, including faces upstream of a shock found independently. To measure transferred energy, use the moving-face heat integrals. These include all channels and give the turbulent contribution alone when prescribed and Spitzer conductivities vanish.

## Check the result

For the cooling-flow example above, this measures the net energy that passed through the moving tracer face and checks the powers at and ahead of the forward shock from the independent [parcel shock finder](../rincewind/shock.py).

```python
import jax
import numpy as np
from rincewind.budgets import check_budgets
from rincewind.geometry import from_run
from rincewind.physics import Cooling
from rincewind.shock import find_shock

with np.load("output/turbulent-flow.npz") as a:
    curve = Cooling(*a["cooling"].T)
    tube = from_run(a)
    locate = jax.jit(jax.vmap(lambda x, q: find_shock(x, q, 1., curve, geometry=tube).radius))
    front = np.asarray(locate(a["edges"], a["q"]))
    upstream = a["edges"] >= front[:, None]
    print("Outputs with a shock", np.isfinite(front).sum())
    print("Largest upstream turbulent power", abs(a["turbulent_power"][upstream]).max())
    print("Net contact heat", a["moving_ale"][-1, -1, 7])
    print("Net heat at the inner shell edge", a["moving_ale"][-1, 2, 7])
    print("Eligible faces by output", (~a["turbulent_blocked"]).sum(axis=1))
    print("Largest moving budget error", max(check_budgets(a).values()))
```

The [manufactured two-shock test](../tests/test_turbulence_flux.py) sets $C=10^8$, nonzero $X$ on both sides of each shock and gradients in both upstream regions. A step of $0.03$ carries $3.69758$ code energy units through the contact. The energy gains and losses on its two sides match that face integral. The sum of absolute upstream energy changes is exactly zero. Separate tests cover sharp and broadened moving jumps, missing shocks, growth, decay, ALE transport and [physical conduction through the shock](../tests/test_turbulence_wind.py).

### Resolution matters

The cooling-flow example injects $5420.25$ energy units by $t=2$. These double-precision CPU runs used the moving grid and no other conductivity. For the stress test change only the Python option to `turbulence=Turbulence(mixing=1.e8)`.

| Shells | $C$ | Net contact heat | Eligible faces at $t=2$ | Largest absolute upstream turbulent power at outputs |
| ---: | ---: | ---: | ---: | ---: |
| 128 | $10^8$ | 13.93 | 35 | 0 |
| 128 | 0.102 | 8.65 | 35 | 0 |
| 256 | 0.102 | 5.37 | 83 | 0 |
| 512 | 0.102 | 0.00364 | 0 | 0 |

The largest moving budget error is below $2\times10^{-14}$ of the injected mass or energy in each run. **The contact heat is not converged.** At 512 shells, a secondary compression in a very thin cooling layer brings the two-cell guard up to the tracer contact. No turbulent links are open in the snapshots from $t=0.8$ onward. The guard deliberately takes precedence over stirring there. Doubling the total number of cells does not necessarily resolve the collapsed shell. Local pressure deficits at an unresolved cooling edge can also mimic instability. Check the shell width in cells, shock separation, guard coverage and sensitivity to mesh and timestep before comparing with multidimensional calculations.

## Refine the shell without adding conductivity

With `--turbulence`, request `--shell-cells 12` to concentrate the mesh near the wind tracer as a thin shell forms. This option changes **only the mesh motion**. It is off by default. It adds no heat flux or diffusivity floor and leaves the shock guards and production terms unchanged.

```sh
python -m rincewind.bubble 10 30 8 --n 128 --end 2 --frames 10 \
    --turbulence --shell-cells 12 --moving-budgets --out output/turbulent-shell.npz
```

Set `shell_cells=12` in Python. Use a powered moving wind with cooling and clear `field_cells`. The largest allowed target is `n//2`. A checkpoint refinement scales the target by the ratio of grid sizes unless you override it.

The [mesh](../rincewind/mesh.py) estimates the width of a thin shell of mass $M_{\rm sh}$ cooled to $T_{\rm cut}$ in pressure equilibrium at radius $R$,

$$
\rho_{\rm cold} = P_{\rm hot}/T_{\rm cut},\qquad
\Delta_{\rm sh} = \frac{M_{\rm sh}}{\mathcal A(R) \rho_{\rm cold}}.
$$

During rapid compression use the total swept mass and the radius and pressure of the compression peak. As the local cooling time shortens, approach a spacing of $\Delta_{\rm sh}/N_{\rm sh}$, where $N_{\rm sh}$ is `shell_cells`. Once the [cold band](numerics.md#follow-the-two-thermal-interfaces) forms, use the mass in that band, the radius of its inner edge and the pressure immediately inside. The central face keeps following the tracer. The grid stretches more gradually away from it as the requested spacing shrinks. Spacing at the tracer never exceeds that of the usual graded mesh.

This is a **target**. Measure the actual count with `np.diff(a["moving_faces"][:, 2:4], axis=1)[:, 0]`. The band can be displaced from the tracer, out of pressure balance, or too thin for the available cells. This option does not use the two-edge Field length tracker or its `cooling_cells` target. Inspect the temperature drop and the postshock cooling layer separately.

The following runs repeat the cooling-flow example with the same turbulence coefficients. Times are integration seconds on one CPU node with four cores available to each run, excluding compilation. The cold cell count, allowed face count and contact radius are measured at $t=2$.

| Shells | Target | Cold cells | Eligible faces | Contact radius | Net contact heat | Steps | Seconds |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | off | 1 | 35 | 4.939 | 8.65 | 32,366 | 5.4 |
| 128 | 6 | 6 | 24 | 5.009 | 1.33 | 65,272 | 11.4 |
| 128 | 12 | 8 | 26 | 4.995 | 1.50 | 77,423 | 13.8 |
| 256 | off | 1 | 83 | 4.866 | 5.37 | 48,233 | 13.8 |
| 256 | 12 | 11 | 59 | 4.893 | 1.61 | 124,099 | 38.0 |
| 512 | off | 2 | 0 | 4.887 | 0.00364 | 140,679 | 74.5 |
| 512 | 12 | 12 | 110 | 4.856 | 2.11 | 180,453 | 102.4 |
| 512 | 24 | 23 | 125 | 4.853 | 2.09 | 270,856 | 155.9 |

At 512 shells and target 12, the cold band extended from $4.85579$ to $4.85766$, with the tracer face one cell inward from its inner edge. The forward shock lay at $6.369$. The turbulent links were open in every snapshot from $t=0.6$ on. At 128 shells and target 12 the links still closed intermittently. In all the tabulated runs the largest measured upstream power was zero and the largest moving budget error was below $10^{-13}$ of injection. At 128 shells and target 12, increasing $C$ to $10^8$ raised contact heat to $4.98$ and kept the measured upstream power zero.

**Refining the cold shell avoids the prolonged shutdown in the 512-cell example. The heat integral still depends on resolution and timestep.** At a fixed target of 12, heat increased by 31% from 256 to 512 shells. At 256 shells, halving the Courant number from 0.35 to 0.175 reduced heat from $1.61$ to $1.41$ and the guard was closed at the final output. Doubling the output frequency at the original Courant number gave $1.60$. Vary both total cell count and shell target when checking convergence.
