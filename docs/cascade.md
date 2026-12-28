[Manual](README.md) · [Contact turbulence](turbulence-models.md) · [Clouds](multiphase.md)

# Turbulent pressure, heating and line width

How much stellar power must go into random motions to sustain a broad line? What changes when the wind also spends energy accelerating and stripping clouds?

Before comparing the predicted gas speed to a measured width, [check the bias from unresolved fluctuations](line-moments.md). Each line can select a different part of the velocity distribution.

Use `turbulence=Cascade(...)` for an independent turbulent kinetic energy. Its decay heats the gas. Its isotropic stress pushes on the flow during expansion and receives work during compression. At fixed density, radiating thermal energy leaves the random speed unchanged. This is a different experiment from the [contact model](turbulence-models.md), which derives a random speed from the temperature and an evolved Mach variance. That model remains the choice for `turbulence=True`.

## Start with a steady wind

Consider injection at rest, uniform inside radius $R$, in a sphere with no gravity, cooling, clouds or radial diffusion. Both pressure components have adiabatic index $5/3$. For the same total power and mass rate the entire density, velocity and **total** pressure solution is the [Chevalier & Clegg (1985) wind](https://www.nature.com/articles/317044a0). The temperature and line width depend on the energy partition.

```python
import numpy as np
from rincewind.cascade import Cascade
from rincewind.cc85 import profile

R = 200 * 3.086e18                 # cm
mass, power = 4e26, 7e42           # g/s, erg/s
model = Cascade(fraction=.3, length=.1*R)
q = profile(R*np.array([0., 1., 10.]), R, mass, power, model)
print(1. - q["pressure"]/q["pressure_total"])
print(q["sigma"]/1.e5)             # one-dimensional rms speed in km/s
```

Here 30% of the injected power drives turbulence, but only **5.4%** of the central pressure is turbulent. The fraction peaks at 8.8% at the sonic radius and falls to 0.64% at $10R$. Setting `growth=1.` increases the last value to 1.76%. The corresponding one-dimensional speeds in the original example are 194, 214 and 9.9 km/s. Eddies that grow have longer to dissipate their energy.

![Steady pressure fractions and eddy sizes compared with a time-dependent wind for three sets of input parameters](figures/cascade-wind.png)

The shaded region supplies all the mass and power. Lines solve the steady equations. Symbols sample a gas calculation started from the ordinary wind with zero turbulent energy. The high-stirring example illustrates how a large driving length and weak drag can sustain random speeds comparable to the sound speed. See [central pressure limits and convergence tests](cascade-tests.md) for the derivation. A line observed through an aperture also depends on projected bulk motion, local emissivity, thermal broadening and instrumental response.

## The energy transfers

For a cell of mass $M$, density $\rho$, radial speed $v$, thermal energy per mass $e$ and turbulent energy per mass $k$, set

$$
K=Mk,\quad u=\sqrt{2k},\quad \sigma=u/\sqrt{3},\quad
P_k=\rho\sigma^2,\quad
E=M(\Phi+v^2/2+e+k).
$$

The Euler solver uses $P=P_{\rm th}+P_k=2\rho(e+k)/3$ for momentum, energy flux, wave speeds and mesh motion. Cooling and conduction use $P_{\rm th}$. With velocity divergence $\theta$ the local, unforced model is

$$
\frac{Dk}{Dt}=-\frac23 k\theta-C_D\frac{u^3}{L},\qquad
\frac{DL}{Dt}=\frac13 L\theta+C_Lu,\qquad
\frac{De}{Dt}=-\frac23 e\theta+C_D\frac{u^3}{L}.
$$

Drag represents the transfer of energy through an unresolved cascade into heat. At fixed volume, write $b=C_D+C_L$ and $F=1+b u_0\Delta t/L_0$. The update is exact, $k=k_0 F^{-2C_D/b}$ and $L=L_0 F^{C_L/b}$. If $b=0$ both quantities stay fixed.

| Parameter | Default | Meaning |
|---|---:|---|
| `fraction` | 0 | $\eta$, the stellar power fraction assigned to eddies, $0\leq\eta<1$ |
| `ejecta_drag` | 0 | Efficiency $m$ of heating as new stellar mass joins existing motions, $0\leq m\leq1$ |
| `length` | 0 | Stellar driving length $L_d$, positive when $\eta>0$ |
| `decay` | 1.25 | $C_D$ in the loss per mass $C_D u^3/L$ |
| `growth` | 0 | $C_L$ for free growth of $L$ in addition to isotropic expansion |
| `mixing` | 0 | Coefficient in the nominal radial diffusivity $D=C_{\rm mix}uL$ |
| `separate_wakes` | `False` | Evolve separate stellar and wake energies and lengths |

`length` has the same units as radius. There is no grid-dependent eddy floor or ceiling. Check $L$ against the thickness of the flow and the source size before interpreting it as an isotropic scale. With no stirring, zero initial energy remains zero. No Rayleigh–Taylor, viscous shear or shock production is assumed.

### Do new ejecta share the velocity of an eddy?

If stellar ejecta mix locally with moving gas, each eddy has more mass to accelerate. The heating can matter even for a cascade with no decay.

With `ejecta_drag=0.` adding mass to a cell leaves its total random energy $K$ unchanged. The energy per gram $k$ decreases. With `ejecta_drag=1.` the incoming matter carries no fluctuating velocity. Sharing the local fluctuating momentum with it converts part of $K$ to heat. Both choices add the prescribed fraction of stellar power to the motions. Neither changes the mass rate or how the mean radial momentum is added.

At fixed volume with uniform gas, a steady stellar mass rate $\dot M$ and turbulent power $D$, the source equation is
$$\dot K=D-m\,\dot M\,K/M.$$
At full drag and over a time $\Delta t$ the solution is
$$ K_1=\frac{M_0}{M_1}K_0+\frac{1+M_0/M_1}{2}D\Delta t,\qquad M_1=M_0+\dot M\Delta t.$$
Apply the same attenuation to each eddy population and its length moment between two half steps of stirring. With other mass fluxes or intermediate $m$, use the mean cell mass $\bar M$ over the step and fraction $(2\bar M-m\dot M\Delta t)/(2\bar M+m\dot M\Delta t)$, bounded below by zero.

In the [steady sphere](cascade-tests.md#central-pressure-and-the-wind-at-large-radius) with `decay=0.` and no heat transport, the central turbulent pressure fraction is $5\eta/(5+3m)$. For example `Cascade(.832, R/2., decay=0., ejecta_drag=1.)` gives 52%. Density variations can change the heating if mass is added preferentially to slower or faster material. This single-density model neglects that correlation.

With drag enabled, `turbulent_ejecta_drag` in a wind archive measures the contribution to `turbulent_dissipated`. In a cgs wind read `wind.transfers(s)["ejecta_drag"]`. It is part of `dissipated`, including when the [cascade takes time to develop](cascade-delay.md). This heat is available immediately.

### What length does the coefficient describe?

The reference drag and compression laws follow [Scannapieco & Brüggen (2010), §2.3](https://arxiv.org/pdf/1003.3234#page=5) with zero background speed. Their earlier [buoyancy model](https://arxiv.org/pdf/0806.3268#page=3) uses $C_L=1$. The source weighting and transport below are separate assumptions.

The numerical value of $C_D$ depends on the definition of $L$. If $L$ is a driving wavelength, [Mac Low (1999), equation 8](https://arxiv.org/pdf/astro-ph/9809177#page=7) gives $C_D\simeq0.50$ in driven compressible boxes. If $L$ is the longitudinal integral scale, the five high-Reynolds-number [Johns Hopkins forced isotropic snapshots](https://turbulence.pha.jhu.edu/docs/README-isotropic8192.pdf) give mean $C_D=0.081$ from $\epsilon L/(\sqrt{3}\,u')^3$, where $u'$ is the rms speed of one component. Using this value in the 13 weakly compressible cases of [Sakurai & Ishihara (2023), Table I](https://ynu.repo.nii.ac.jp/record/2000230/files/Sakurai%26Ishihara%282023%2CPRF%29.pdf) gives about 10% mean absolute fractional error in the viscous loss at measured energy and length. This comparison uses volume-weighted speeds. Neither test calibrates a cloud radius as an integral scale. The instantaneous closure misses the delayed response of dissipation and initially shrinking integral scale after forcing stops in [Yoffe & McComb (2018), figures 6–7](https://arxiv.org/pdf/1805.01238).

In the cgs wind, `Medium(cascade_delay=True, turbulence=...)` resolves [three stages of energy transfer](cascade-delay.md). This gives a heating delay and an evolving integral scale. The response to a change in driving is tested against homogeneous turbulence. Use the separate [flux memory option](flux-memory.md) to limit how fast a change in the radial eddy flux can travel.

## Evolve a wind with clouds

In `simulate` and `bubble` the stellar source deposits $\eta[\dot E-\dot p^2/(2\dot M)]$ into $K$ at size $L_d$. Total input energy stays unchanged. This excludes directed launch power. Give lengths and cloud parameters in the wind's code units. The example sets $\eta=0$ so that **only the clouds stir the gas**.

```python
from rincewind.cascade import Cascade
from rincewind.clouds import Clouds
from rincewind.feedback import Wake
from rincewind.geometry import Flared
from rincewind.wind import simulate

run = simulate(n=32, end=.01, frames=2, rho0=.01, geometry=Flared(.04, .1),
               clouds=Clouds(.002, .3, 1.e-7, .0025, launch_inner=.9),
               turbulence=Cascade(mixing=.1), wake=Wake(fraction=.5),
               confinement=True, moving_budgets=True)
for name in ("turbulent_wakes", "turbulent_dissipated", "turbulent_dropout",
             "turbulent_limited", "turbulent_residual"):
    print(name, run[name][-1])
```

For shed mass $\Delta m_s$, signed impulse $I$ on the clouds and hot minus cloud velocity $w$, the available kinetic loss is $\Delta m_s w^2/2 + Iw$. The step uses the slip that accounts for both streams' finite kinetic energy changes. `Wake.fraction` stores a share of this loss at `Wake.length` times the cloud radius $R_c$. The remainder heats the gas. Set `shed_fraction` to distinguish stripping and drag. Condensation of hot mass $\Delta m_g$ removes $\Delta m_g k$ from $K$ and adds it to the layer radiation, along with the thermal enthalpy difference and the slip energy of the condensing material.

For the [Fielding & Bryan (2022)](https://doi.org/10.3847/1538-4357/ac2f41) mass exchange law, `Wake.entrainment` adds an inverse mixing time in quadrature with the shear rate,

$$
t_{\rm eddy}^{-1}
   = C_{\rm ent}\,\frac{u}{R_c}\min\!\left[1,(R_c/L)^{1/3}\right].
$$

This is a hypothesis about the turbulent velocity difference across a cloud. Other exchange laws can use their own speed or timescale. Set `entrainment=0` to keep the original shear rate. With `confinement=True`, the clouds adjust their density to the full confining pressure $P$. The default uses only $P_{\rm th}$. Both options use the thermal temperature for hot gas cooling. Archived emission estimates include stirring, condensation of $K$ and any evolved interface area. Absorption and continuum transfer still use equal-volume spherical silhouettes and path lengths. If using the snapshot reader, access fields by name. Its tuple now includes `cloud_pressure`.

Faster mixing can reduce the rate of net condensation. In an [example with three cooling strengths](cascade-tests.md#can-wake-stirring-change-the-sign-of-cloud-growth), stirring changed the escaping cold mass rate by −13.75% to +6.26%.

### If stellar eddies are larger than wakes

The default state stores $K$ and $KL$. Mixing two sources then gives an energy-weighted length. Adding $0.01K$ at $100L$ nearly doubles the length and **reduces** the estimated velocity variance on scales below $L$ by 36%.

To test the importance of the two scales, give either wind solver the option

```python
model = Cascade(fraction=.3, length=.1*R, decay=.5, growth=1./3.,
                separate_wakes=True)
```

Use your stellar source radius `R` in the units of the wind. In `simulate`, pass `turbulence=model, wake=Wake()` together with the clouds. In the radiating wind, give these options to [`Medium`](../rincewind/radhydro/medium.py). Initial eddies supplied to that wind join the stellar population.

Each source $j$ now has its own energy $K_j=M k_j$ and length $L_j$. Sources receive exactly the same shares of the available stellar and slip power as before. Condensation removes the same fraction of both populations. Both contribute to pressure, $P_k=2\rho\sum_j k_j/3$. Three assumptions determine the response of the clouds.

1. The two velocities are uncorrelated. At each cloud radius the wake prescription uses $u_c^2=\sum_j 2k_j\min[1,(R_c/L_j)^{2/3}]$. A custom cloud law receives the full rms speed and a `driving_length` chosen to reproduce $u_c$ at **that** radius. A law using only the full rms speed continues to sample both populations at full strength.
2. Each population grows and dissipates at its own turnover rate. The heating rate per mass is $C_D\sum_j(2k_j)^{3/2}/L_j$. Even at equal sizes this differs from damping the combined energy.
3. All clouds still feed one wake population. The model omits interactions between the two cascades and the distribution of lengths within each. Check sensitivity to these assumptions, especially for a wide range of cloud masses.

The [wind comparison](cascade-tests.md#when-stars-and-wakes-drive-different-scales) shows a 6.4% gain in cold mass with one length and a 5.5% loss with separate wakes at $8.75R$ under the same forcing. Close to the cooling transition, using two scales delays recovery of the injected cold mass rate.

In a radiating wind with separate wakes, [directional wake stresses](wake-stress.md) let the wind and tube walls feel different pressures. The model relaxes the wake anisotropy over a specified number of turnovers.

In `simulate`, inspect `stellar_turbulent_energy`, `stellar_turbulent_length`, `wake_turbulent_energy` and `wake_turbulent_length`. In a radiating wind, `Wind.profile(state)` gives `k_stellar`, `length_stellar`, `k_wake`, `length_wake` and the combined one-dimensional `sigma` in cgs. Both solvers still report the combined energy and the arithmetic, energy-weighted mean length. **Use the separate lengths** to estimate mixing speeds and heating.

## Read the budgets

Use snapshots, moving budgets and checkpoint refinement with this model. It currently excludes step and parcel histories and subcycling.

In `simulate` output, `U[..., 2]` includes $K$ and `q[..., 2]` is thermal pressure. Use `pressure_total` for the momentum balance. When calling [`find_shock`](../rincewind/shock.py) on a frame, pass its `pressure_total` alongside `q` to compute the Mach number and cooling jump. The other shell fields are `turbulent_energy`, `turbulent_length`, `turbulent_pressure`, `sigma`, `turbulent_mach2` and `turbulent_diffusivity`. The Mach variance is $u^2/c_{\rm th}^2$, with $c_{\rm th}^2=\gamma P_{\rm th}/\rho$. The line dispersion `sigma` uses the same velocity units as the wind. A custom cloud law receives `s.sigma` equal to the **three-dimensional** rms speed $u$. To broaden a line in the [emission calculation](emission.md), convert to km/s and pass the desired component widths explicitly.

The cumulative columns have prefix `turbulent_`. The residual checks the following balance from the first saved frame,

$$
\Delta\sum_i K_i =
\Delta(\mathrm{injected}+\mathrm{wakes}+\mathrm{work}
-\mathrm{outward}-\mathrm{dissipated}-\mathrm{dropout}-\mathrm{limited}).
$$

A small residual verifies accounting. It can coexist with inaccurate pressure work. `work` includes numerical mixing in advection, and `limited` is an explicit numerical transfer from $K$ to heat. Inspect both as resolution changes. `dissipated` counts the modeled decay only. `dropout` is also part of `mix_radiated`. In `moving_content[..., 3]` the stored internal energy includes $K$. The [region reader](outputs.md#follow-moving-boundaries) returns separate `thermal` and `turbulent` changes. The boundary `heat` includes conduction and the radial transport of heat and $K$. The cold-shell temperature test uses $P_{\rm th}/\rho$.

### Compression and shocks

During hydro the two advected densities are $Q/V=(K/V)^{3/5}$ and $B/V=(Q/V)\rho^{1/3}L$. Both $Q/M$ and $B/Q$ stay constant in a smooth adiabatic parcel. Reconstruct $B/Q$ only between stirred cells. Transport the two densities with the actual gas mass flux and average them across both Runge–Kutta stages before recovering $K$ and $L$. A companion flux of $K$ gives the advective transfer for the work budget. This scheme assigns irreversible shock heating to the thermal gas. See [Semenov, Kravtsov & Diemer (2022), §2](https://arxiv.org/pdf/2107.14240#page=5) and [Kudoh & Hanawa (2016), equations 10–13](https://arxiv.org/pdf/1608.03206#page=2) for related treatments of nonthermal pressure.

Rarefactions can leave excessive $K$ when the reconstructed flows of total energy and $Q$ disagree. Equal adiabatic indices give a maximum principle for $f=P_k/P$ across the hydro step. Limit $f$ by the largest value among the cell and its two neighbors on either side, allowing the stellar share $\eta$ where sources are active. Preserve $L$ and total energy. Apply this only during hydro. For example, cooling can legitimately raise $f$ above its previous maximum.

### Optional radial transport

In the cgs wind, `Medium(entropy_mixing=True, turbulence=...)` selects [entropy transport and buoyancy work](entropy-mixing.md). It evolves one signed enthalpy flux and leaves the eddy energies and lengths local. With `separate_wakes=True`, choose `entropy_mixing="separate"` for independent stellar and wake response times. The following diffusion law remains the default.

Setting `mixing>0` allows exchange of specific quantities $y=(e,k,kL)$ across each interior face. Its nominal diffusivity is $C_{\rm mix}\min(u_l,u_r)(L_l+L_r)/2$, with a distance-weighted harmonic density. The magnitude of the integrated transfer of each component during a step is bounded by

$$
|H_j|\leq\Delta t\,A_f\,\min(\rho_l,\rho_r)
             \frac{\min(u_l,u_r)}{\sqrt3}\,\max(y_{j,l},y_{j,r}).
$$

The [implicit solve](../rincewind/bounded.py) reduces one common face conductance before solving for the transfers. In cell variables this gives nonnegative averaging weights shared by all three quantities. It preserves constants, nonnegative energies and the range of eddy sizes. Adding the divergences of both energy transfers to the gas update conserves total energy. The solve is first order in time. It does not mix mass, radial momentum or species in `simulate`.

Two restrictions protect pristine upstream gas. Both neighboring cells must already have $K>0$. The [local shock guard](../rincewind/turbulence.py) vetoes cells around a compressive jump. The transport needs no pair of bounding shocks, so it can act in a free wind stirred by stars or clouds. The guard can miss weak or broad shocks and can suppress real transport in smooth compressions. The speed bound limits the flux. **It does not make diffusion causal.** The [supersonic wind test](cascade-tests.md#a-stirred-upstream-wind) shows an upstream response when both sides of a cloud source have stellar turbulence.

With mixing enabled, inspect `turbulent_blocked`, `turbulent_power` (heat), `turbulent_k_power` and their bounds `turbulent_heat_cap`, `turbulent_k_cap`. These are instantaneous face powers in the small-step limit. The actual finite-step transfers also depend on neighboring faces and the timestep.

To give turbulent signals a finite speed in either wind solver, set `flux_memory=True` with positive `mixing`. This replaces the implicit radial diffusion step with [flux relaxation](flux-memory.md). It retains both restrictions above and works with separate wakes. The transport proofs below describe the default diffusion law.

### Using the kernels in another gas solver

The [cascade routines](../rincewind/cascade.py) take cell inventories $U=(M,Mv,E,M_{\rm wind})$ and pairs `KL` of $(K,KL)$. In cgs the pair has units erg and erg cm. With separate wakes, use columns for the stellar pair followed by the wake pair. The grid supplies `edge`, `center`, `volume`, `area` and `phi` in consistent units. A cell's gas energy $E$ includes $K$ and $M\Phi$. See the [wind adapter](../rincewind/stirred.py) for two stages using the actual gas mass transfers. Use `reservoir=True` in `advect` if incoming boundary material has no eddy energy. Call `pressure_limit` once after both stages, before cooling. The local `step` returns updated gas and eddies, the signed **integrated** transfers of heat and $K$ at every face, and the energy dissipated in each cell. Both end faces are insulated in this transport step. The gas update already includes the transfers. Decay redistributes energy internally.

### Why the face limits hold

Let $G_f$ be the nominal conductance in mass per time and set $w_f=(1/(\Delta tG_f)+1/M_l+1/M_r)^{-1}$ for $G_f>0$, zero otherwise. Eliminating the new cell values from a backward Euler update gives the transfer equation

$$
H_f=w_f\,[y_l-y_r+H_{f-1}/M_l+H_{f+1}/M_r].
$$

Denote the allowed transfer vector by $C_f$. Reduce $w_f$ until

$$
w_f\left(|y_{l,j}-y_{r,j}|+C_{f-1,j}/M_l+C_{f+1,j}/M_r\right)\leq C_{f,j}
$$

for every component $j$. The right side of the transfer equation then maps all admissible transfers into the same bounds. It is a contraction since $w_f(1/M_l+1/M_r)<1$. Solve the tridiagonal system for all components with that one weight. The reduced weight corresponds to a nonnegative conductance in the cell equations. It can be restrictive when neighboring caps are very different. No separate clipping of $K$ or $KL$ is needed after the solve.

### Transport with separate wakes

During hydro write $p_j=K_j/K$. Advect $Q_j=p_j Q$ and $B_j=Q_j\rho^{1/3}L_j$. Recover the combined $K$ from $Q=\sum_j Q_j$, then assign $K_j=K Q_j/Q$. Apply the pressure limit to the sum, reducing both moments of each population by the same fraction. Where the origin of eddies changes at uniform pressure and density, mixing two separately computed $(K_j/V)^{3/5}$ would cause an artificial loss of turbulent pressure.

With diffusion enabled, transfer heat and total turbulent energy with one conductance. This preserves a uniform $e+k$ during mixing. To keep wakes out of a wind that has only stellar eddies, use the share of each population common to the neighboring cells, $a_j=\min(p_{j,l},p_{j,r})$. Multiply the nominal diffusivity and speed bound by $a=\sum_j a_j$. If $a=0$, insulate the face. Otherwise let population $j$ carry $h_j=a_j/a$ of the total $K$ transfer. Each face can drain at most one quarter of either population from a cell containing both. Thus a wake can start inside a stirred wind without stopping the transport of stellar energy. This rule omits opposing fluxes of different eddies at constant total $k$.

To move the lengths, take the **updated** $K_j$ and form auxiliary masses $M_j=M K_j/K$ where the population is present. Then $K_j/M_j=k$. Using $M_j$ and $h_j$ times the reduced conductance in the same implicit equation would reproduce the prescribed transfer $h_j H_K$ exactly. Apply that equation to the moment $K_j L_j$. Each new length stays in the range of lengths already present in its population. The speed bound applies to heat and combined turbulent energy. The length moments are conserved and can mix even at zero net energy transfer.

[Check the pressure bound, convergence and upstream transport](cascade-tests.md)
