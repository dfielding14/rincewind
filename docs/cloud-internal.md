# Internal motions in the coupled wind

[Transport between layers](cloud-interior.md) uses the modeled dispersion in each layer to limit the inward flux of heat, ions and grains.

[Clouds](cloud-api.md) · [Cloud layers](cloud-skin.md) · [Model](../rincewind/cloud_internal.py) · [Wind coupling](../rincewind/radhydro/internal.py) · [Tests](../tests/test_cloud_internal.py)

This optional model treats turbulent pressure inside each cloud layer. It tracks actual energy, receives a limited share of drag work, and heats the local gas as the motions decay. A cloud can carry random internal motions at injection. Velocity spread between cloud streams is separate.

## A pressure-confined cloud

Use an isotropic random velocity distribution with one-dimensional dispersion $s$. Let $m$ be layer mass, $V$ its volume, $P$ the confining pressure, $\theta=P_{\rm th}/\rho$ the thermal pressure per unit density, $K=3ms^2/2$, and $E$ the thermal energy. Both pressure components have $\gamma=5/3$. For dilute layers in pressure balance,

$$
H=\gamma(E+K),\qquad V=\frac{\gamma-1}{\gamma}\frac{H}{P},
\qquad P_{\rm th}=P(1-\gamma K/H).
$$

The wind advects $H$ inside the cloud energy and counts $K$ as a subset. Compute a cloud's radius from its total volume divided by its population count. Use $P_{\rm th}$ to calculate temperature, ionization and cooling. Turbulent support enlarges a cloud at fixed temperature and reduces its density. This can weaken recombination and cooling enough to change the phase of the gas.

For an existing wind setup, the option is

~~~python
from dataclasses import replace
from rincewind.radhydro import CloudTurbulence

turb = CloudTurbulence(dispersion=(1.e5, 8.e5, 1.5e6), drag=0.02)
medium = replace(medium, internal=turb)
~~~

Here the dispersions are in cm/s, ordered by launch stream. A single dispersion applies to every stream. The prescribed dispersions affect injection and the optional initial cloud seed. Newly injected material carries additional enthalpy $\gamma K=5 m s^2/2$. The default wind has no internal turbulence. If clouds [split and merge across bins](cloud-collisions.md), each daughter or product inherits $K$ layer by layer. Set `CloudTurbulence(collision=0.5)` to put half the resolved kinetic energy released in each merger into stirring.

## Energy transfers

- Each layer advects its own $K$ with the mass flux. A reversible pressure impulse or a temporal pressure change multiplies $H$ and $K$ by the same ratio. Cloud velocity recoil stays in the mechanical budget.
- Freshly condensed gas enters at the receiving cloud's thermal enthalpy with zero internal $K$. Stripping returns the donor's $\gamma K$ per unit mass to the diffuse gas as heat. This credit enters the thermal stopping calculation. If exchange is confined to a skin, internal boundaries transmit the moving material's $K$. Dissolution returns everything still present.
- Use the **accepted** impulse and the recoil-corrected velocities at each exchange step to accumulate the signed drag work $W=\sum \Delta p_D w_\star$. Take $\min[f,\eta/(1+\sqrt\chi)]\max(W,0)$, limited by the kinetic energy still available after hot eddy production and the hot thermal margin. Charge the hot gas once and add the same energy to cloud enthalpy, distributed by layer mass. The default transmission factor is $\eta=1$. In a [planar collision](https://www.clawpack.org/riemann_book/html/Euler_Tammann.html) with equal initial pressure on either side, both shocks have the same pressure jump. The dense side processes a share $1/(1+\sqrt\chi)$ of the heating. Its conversion into three-dimensional interior turbulence is uncertain.
- Dissipation at $D=\alpha K\sqrt{2K/m}/R$ leaves $H$ unchanged. This raises the gas thermal energy by the kinetic energy dissipated. [Driven turbulence simulations](https://arxiv.org/pdf/astro-ph/9809177#page=7) motivate a decay time of order a crossing time. The default $\alpha=1$ adopts the full radius as the driving scale. At fixed radius, decay over time $t$ leaves $K[1+\alpha\sqrt{2K/m}\,t/(2R)]^{-2}$. The update applies half the decay before stirring and half after, using the expanded volume. Limits on fractional driving and dissipation control step accuracy.
- Internal stirring at constant pressure, without dissipation, does reversible work on the gas. For deposited energy $Q$, set $H'=H+Q$, $E'=E(H/H')^{\gamma-1}$ and $K'=H'/\gamma-E'$. In the thermal step, the roles reverse. A net radiative or chemical deposit $Q$ gives $H'=H+Q$ and $K'=K(H/H')^{\gamma-1}$. Do not add the work on $K$ to $H'$ again.

For an implicit trial temperature, find the total enthalpy $H'$ that gives the target **thermal** enthalpy $h(T)$. With $B=H(\gamma K/H)^{1/\gamma}$ this solves

$$
H'=h+B(B/H')^{\gamma-1}.
$$

The root lies between $\max(h,B)$ and $h+B$. For $\gamma=5/3$ the normalized cube root solves a quintic with a single root in that bracket. A fixed sequence of Newton steps gives the volume and density of the trial state. Use $dH'/d\ln T=h/[\gamma-(\gamma-1)h/H']$ at fixed charge state for the thermal iteration. The same root at the temperature floor gives the external energy that must be supplied. The floor can change $K$ through expansion. Its cost is charged explicitly.

## What the motion costs

An inflow of $1\,M_\odot\,{\rm yr}^{-1}$ with a 1D dispersion of 10 km/s adds $1.58\times10^{38}$ erg/s of enthalpy. This energy is an additional wind input. At a radius of 10 pc, the default initial decay time is 0.56 Myr. With only dissipation, the cloud keeps $4/9$ of its initial kinetic energy after this time.

For uniform gas with density contrast $\chi=\rho_c/\rho_h$, drag power $C_D\pi R^2\rho_h |w|^3/2$ and a fraction $f$ assigned to the interior, the maximum speed that the driving can maintain satisfies

$
\frac{s}{|w|}=\left(\frac{C_D f}{4\sqrt3\,\alpha\chi}\right)^{1/3}.
$

This estimate assumes a constant radius, mass and slip $w$, with decay heat radiated away. It can substantially underestimate the speed of a newly launched, rapidly cooling or compressed cloud. As the slip decays, the driving weakens.

~~~python
layers = wind.phases(state)
sigma = layers["cloud_dispersion"] / 1.e5   # km/s, cell × cold layers
transfers = wind.transfers(state)           # cumulative energy in erg
received = transfers["internal_drive"]
thermalized = transfers["internal_decay"]
error = wind.residuals(state)["internal_energy"]
~~~

The kinetic energy stored in the clouds equals the initial and injected kinetic energies, plus driving and signed pressure work, less decay, stripping and energy leaving the grid. Dissipation into thermal energy remains in the cloud enthalpy until the gas radiates or exchanges heat. The normal energy residual already includes the entire cloud enthalpy.

## What remains outside the model

The examples here assume pressure balance and omit cloud self-gravity. For a uniform sphere, the ratio $3PV/|W_{\rm grav}|=5(\theta+s^2)R/(Gm)$ must exceed unity by a wide margin to justify neglecting gravity. `rh.cloud_checks(wind, state)` evaluates the exact binding integral for piecewise uniform layers. With the option enabled it also returns `thermal_virial_ratio`, `internal_fraction` of pressure support and `decay_time` in seconds. The reported sound crossing time assumes adiabatic response of both components. An additional test compares the inferred rate of radius change with the internal signal speed. A quasi-static calculation can fail this test even when gravity is weak. A useful scale for adiabatic expansion is $t_s |D \ln P/Dt|/(3\gamma)$, where $t_s$ is the radial signal crossing time. Look for a large `inferred_motion` to detect rapid cooling or changes in individual cloud mass. The [finite pressure response](cloud-response.md) option uses the current interior pressure and transports each layer's volume independently.

An internal linewidth offers an estimate of line broadening only when the velocity distribution is random over the relevant emitting volume. It cannot represent a large-scale velocity gradient, separated structures, an externally driven eddy or the distribution of centers in a beam. The conservative wind model allows neither an unlimited energy source from shear nor an arbitrary fixed linewidth throughout flight. Direct energy from ambient eddies or shredded material could be important, especially when bulk slip becomes small. [Radiative cloud simulations](https://arxiv.org/html/2210.15679v2) show continuing motions after entrainment. The parameters of this model are uncalibrated.

## Can incoming material stir a cloud?

Try `internal=rh.CloudTurbulence(drag=0., capture=1.)` with an exchange law that allows condensation. Compare it with both coefficients set to zero. The capture efficiency $\eta_c$ ranges from zero (default) to one. This is a model for stirring **when the newly cooled material joins a surviving cloud**.

Independent encounters give an initially coherent [ensemble of parcels](cloud-moments.md) excess kinetic energy $x\,w^2\,dM/2$ when it acquires mass $dM$ in events of donor fraction $x$ at slip $w$. Much of this motion could persist along the flow. To estimate the isotropic share, set $x=1/(1+\sqrt{\theta_h/\theta_c})$, use the donor velocities including recoil and limit the stirring speed using the sound speed $a$ in the cooling mixture.
$$
a^2=\gamma\sqrt{\theta_h\theta_c},\qquad
dQ=\frac{\eta_c}{2}\,dM\,\frac{x w^2}{1+x w^2/a^2}.
$$
[Yang & Ji](https://arxiv.org/abs/2205.15336) found evidence for saturation of shear motions where a mixing layer cools. The interpolation and conversion to isotropic support here are hypotheses. Check the *transverse* motions in a resolved wind before using this pressure model to predict an *axial* linewidth. Apply the parcel model and the support model as alternative interpretations of the excess energy.

On each exchange substep the solver reserves at most the energy available from cooled donors. If the cloud survives, this energy contributes to `internal_drive` in the budget. `internal_capture` measures the portion of that drive due to capture. The skin can retain a fraction of the remaining donor energy. Destruction within the exchange releases the entire reserved energy as prompt radiation. These changes affect the normalization of the [cooling spectrum](parcel-cooling.md). They leave the trial blend and its cooling time, including `slip_heat`, unchanged. They also leave radiation from partial cooling and thermalization of incoming diffuse eddies unchanged. Formation of new [detached streams](stripped-gas.md) has its own energy budget and support fraction.
