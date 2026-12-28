[Manual](README.md) · [Turbulence](cascade.md) · [Wake power](feedback.md)

# How much wake motion is along the wind?

In a straight channel a sideways fluctuation carries energy without pushing the gas along the channel. In a widening channel it also does work on the flow. `radhydro.WakeStress` keeps one additional number per shell, the fraction $f$ of wake energy in axial motion. Stellar eddies remain isotropic. This is a sensitivity experiment for cloud wakes. **Neither the direction of new stirring nor the time to return to isotropy is calibrated for galactic winds.**

## Try a pair of winds

```python
import numpy as np
from rincewind import radhydro as rh
from rincewind.cascade import Cascade
from rincewind.clouds import Clouds
from rincewind.feedback import Wake

R = 3e18              # cm
edges = np.linspace(0., 2.*R, 17)
clouds = Clouds(0., 2e6, 1e29, 7e11)
eddies = Cascade(decay=.2, separate_wakes=True)

for time in (0., 1.):
    model = rh.Medium(clouds=clouds, wake=Wake(), turbulence=eddies,
                      stress=rh.WakeStress(axial_fraction=.8, return_time=time))
    wind = rh.Wind(edges, R, rh.hydrogen(), mode="cie", medium=model)
    state = wind.initial(.2, 2e6, 1e7, clouds=rh.CloudSeed(1e-26))
    state = wind.advance(state, 2e10)
    p = wind.profile(state)
    print(time, p.get("sigma_axial", p["sigma"])[12]/1e5)  # km/s
    print(wind.residuals(state)["energy"]/state.initial[2])
```

`axial_fraction` is the share of **new** wake power assigned to the wind direction. `return_time` is the number of local wake turnover times for an e-fold decrease of $f-1/3$ without strain or sources. Omitting `stress` or setting the time to zero selects the original isotropic solver. Use `np.inf` to suppress return. Setting the injection fraction to $1/3$ alone still allows strain to create anisotropy. No additional power is available to this model.

The model assumes dilute clouds. You can enable a finite cloud pressure response with `response=1/3`. [Volume displacement](displacement.md) requires isotropic stress. Omit `stress` when using displacement.

The profile retains `pressure` for thermal pressure, `total_pressure` for the mean of the three total normal stresses, and `sigma` for the orientation-averaged dispersion. With directional stresses it also gives `wake_axial_fraction`, `pressure_axial`, `pressure_transverse`, `sigma_axial` and `sigma_transverse`. Each transverse value refers to **one** of two equal directions. At sightline cosine $\mu$ to the local flow, the turbulent variance is $\mu^2\sigma_x^2+(1-\mu^2)\sigma_t^2$. Project locally before weighting by line emissivity. A resolved velocity gradient contributes separately.

## Forces and energy

Let $k_w=x+y$ be wake energy per mass, with $x=f k_w$, and let $p$ include thermal and isotropic stellar pressure. For a steady tube of area $A(r)$, define the axial and lateral strain rates $a=\partial_r u$, $b=u\partial_r\ln A/2$. The two transverse strain rates are assumed equal. This geometry is exact for radial flow in a sphere. Write

$$
P_x=p+2\rho x,\qquad P_t=p+\rho y,\qquad
E=\rho\left(\Phi+\tfrac12 u^2+x+y\right)+\tfrac32 p.
$$

The momentum flux is $A(\rho u^2+P_x)$, the wall force per unit length is $P_t\partial_r A$ and the energy flux is $Au(E+P_x)$. Accounting separately for gravity, these give internal work per volume $-P_x a-2P_t b$. With mean strain and return alone the wake obeys

$$
\frac{Dx}{Dt}=-2ax-\frac{x-k_w/3}{\tau},\qquad
\frac{Dy}{Dt}=-2by+\frac{x-k_w/3}{\tau},\qquad
\tau=T\frac{L_w}{\sqrt{2k_w}} .
$$

Thus only strain changes the trace in these equations. New wake power enters at a constant rate within a step, with its return estimated at the final turnover rate. $T$ is `return_time`. Decay, cloud dropout and cloud pressure exchange preserve the directional shares. New power still comes from slip losses through the [wake model](feedback.md). Cloud confinement and cloud mixing speeds retain their scalar prescriptions. The change in pressure **along the tube** does not imply that a spherical cloud feels this same pressure over its entire surface.

Energy diffusion and flux memory carry the fraction with the wake-energy flux and retain the scalar transport coefficients and shock guard. [Entropy mixing](entropy-mixing.md#when-the-wake-points-along-the-tube) uses axial dispersion for its enthalpy current and axial pressure for its shock guard. It leaves wake energy local. Pressure work can change the directional shares when transverse motions dominate.

## How the wind advances the stresses

The [implementation](../rincewind/radhydro/stress.py) uses two material invariants under strain alone, $x/(\rho A)^2$ and $yA$. In a steady adiabatic wind these imply constant $xu^2$ and $yA$. In a planar compression that doubles density, $x$ quadruples and $y$ stays fixed. In an isotropic expansion both scale as $\rho^{2/3}$. The only extra stored field is `state.medium.axial`.

The outer waves travel at $u\pm c_f$, with $\rho c_f^2=5p/3+6\rho x$ when redistribution is frozen. This is the diagonal limit of [Ben Nasr, Gerolymos & Vallet, §4.3](https://arxiv.org/pdf/1307.2154#page=19). The time step accounts for the frozen speed at both the current and relaxed fractions.

Both gas stages use axial pressure and this wave speed. The active energy in the Riemann problem excludes transverse wake energy. The latter enters the total energy flux through the same mass transfer that carries the wake. This preserves the passive limit in a straight tube. The shell invariants are $V(\rho x/A^2)^{1/3}$ and $M y A$, using $A=V/\Delta r$ locally. Each carries an eddy size label $\rho^{1/3}L_w$. The stellar pressure invariant is transported separately. Incoming gas from a specified reservoir has zero eddy energy. At an open edge without a reservoir the directional solver extrapolates the eddies with the gas. Numerical mixing of these nonlinear quantities contributes to `eddy_work`. The [eddy energy budget](cascade.md) records any extra conversion to heat in `eddy_limited`.

A sharp moving contact poses a separate problem. Cubing a mixture of two axial invariants can destroy pressure balance. The solver also transports a temporary reference $Z=V(P_x/A^2)^{1/3}$ and $B=Z K_x/(V P_x)$, initialized at each step. The combination $B(Z/V)^2 A^2$ recovers the same $K_x$ in a material cell and mixes axial energies linearly when pressure is constant. A numerical weight favors this form where $x/(\rho A)^2$ varies more than pressure, and the cubed invariant where pressure varies more. It uses squared relative ranges over five cells. This interpolation is a numerical choice. It introduces no extra energy into the gas.

This procedure extends the reversible invariants through a shock and assigns the remaining irreversible heat to the thermal gas. Conservation laws alone cannot fix that partition. The limiter uses the largest nearby isentropic ratios of stellar and axial energy to heat, allowing for direct stellar stirring. It leaves transverse energy passive. Invalid gas states still trigger a smaller time step.

## Physical limits

The assumed return resembles [Rotta's slow pressure redistribution](https://doi.org/10.1007/BF01330059). The directional work laws omit the rapid response of fluctuating pressure to strain. They describe one limit of [rapid compression](https://doi.org/10.1017/S0022112093003258). For incompressible, initially isotropic turbulence in uniform trace-free strain, the initial $Df/Dt$ here is $-2a/3$. Including the known rapid term gives $-4a/15$ ([Launder, Reece & Rodi, equation 11](https://doi.org/10.1017/S0022112075001814)). Any finite slow return leaves this factor of 2.5 error in the initial slope.

The scalar eddy size and decay law, zero off-diagonal stresses and equal transverse variances are assumptions. Collimation with shear, magnetic fields, shock-generated motions and nonlocal energy transport can break them. A regular spherical origin requires $P_x-P_t\to0$ there. Choose a cloud-free center when imposing a directional source that would otherwise violate this symmetry.

## What the cloud measurements constrain

A uniform, steadily stirred gas illustrates an ambiguity. If stirring balances cascade loss with coefficient $C_D$, the axial share approaches

$$
f=\frac{2 C_D T f_d+1/3}{1+2 C_D T},
$$

where $f_d$ is the injection fraction. The same axial stress can result from very different return times.

In three-dimensional single-cloud tests with initial density contrast 100 and wind Mach 1.5, averaging hot gas over cubes of one cloud radius gives axial fluctuation stress 2.24 and 2.10 times the isotropic estimate in the adiabatic and rapidly cooling cases. This pools times $1$–$3\,t_{\rm cc}$ at 16 cells per initial cloud radius. The crushing time $t_{\rm cc}$ is the initial radius times the square root of the density contrast divided by the wind speed.

Both [Athena++](https://doi.org/10.3847/1538-4365/ab929b) experiments start from the same perturbed cloud in pressure equilibrium with the wind. The idealized cooling curve leaves the unperturbed wind hot and gives an isochoric cooling time of $0.1\,t_{\rm cc}$ at the geometric mean of the initial phase temperatures and densities. There is no magnetic field or explicit conduction or viscosity.

One test supplies the **measured** hot velocity, strain and variance along trajectories. After straining and dissipating the eddies in each substep, match the measured variance. Deposit any deficit at $f_d$ and the initial cloud radius. Remove any excess proportionally. This signed correction can absorb unresolved transport or organized bulk motion.

Use the adiabatic run at eight cells per cloud radius to fit the parameters. Trajectories that entered from the quiet inlet during $1$–$3\,t_{\rm cc}$ account for 77% of the summed squared axial stress in that interval. Fitting these trajectories with $C_D=1.25$ gives $f_d=0.841$, $T=4.62$. Shortening $T$ to 1 and raising $f_d$ to 0.949 costs only 0.0011 in relative rms stress error. With $C_D=0.08$ the fit prefers no return.

![Errors in the hot axial fluctuation stress and total axial pressure in a single-cloud wind, with and without rapid cooling](figures/wake-stress-transfer.png)

The figure uses the **finer** adiabatic and rapidly cooling simulations. Each transverse slab spans the box and is one initial cloud radius thick. Include gas hotter than a tenth of the upstream wind temperature. On the left, divide the rms error in the hot fluctuation stress by the rms measured axial fluctuation stress. On the right, take the rms of the fractional errors in thermal plus axial pressure, weighted by the measured fluctuation energy.

From $1$ to $3\,t_{\rm cc}$, the directional model reduces the total axial pressure error from 10.1% to 2.58% in the adiabatic wind. With rapid cooling the error stays near 2%. From $3.25$ to $6\,t_{\rm cc}$, the adiabatic error falls from 12.2% to 6.16%, but the cooling error **rises** from 0.92% to 2.70%. A constant axial fraction fitted to the same training interval performs at least as well in these comparisons.

These conditional tests supply the total variance. At $1$–$3\,t_{\rm cc}$, subtracting organized motions in cylindrical annuli leaves only 13.0% and 12.5% of that variance in the two fine runs. Even with perfectly axial fluctuations, those remainders are too small to explain the whole slab stress if the rest is taken as isotropic. Late in both runs, downstream of the slab containing the most cold mass, the remaining motions have nearly the same axial share, 0.54. The organized motions have shares of 0.79 and 0.38 respectively. The model predicts 0.80 and 0.81 for the full variance.

The measurements motivate an axial bias and a range of return times. They do not establish that the coupled wind predicts the measured wake energy or that all the organized flow should dissipate as turbulence.

## What changes in a declining wind?

Start a [Chevalier–Clegg wind](cascade.md#start-with-a-steady-wind) with $7\,M_\odot$/yr and $4\times10^{42}$ erg/s inside 200 pc. Reduce the power linearly to one quarter between 0.15 and 0.30 Myr. Use a 1.6 kpc spherical domain, a solar collisional-equilibrium cooling curve, an 8,000 K temperature floor and no gravity or direct stellar stirring.

Launch a pulse of clouds at 220–380 pc with mass density $0.2\rho\cos^2[\pi(r-300\,{\rm pc})/(160\,{\rm pc})]$. Put 80% of the mass in $10^4\,M_\odot$ clouds moving at 300 km/s. The remaining $10^3\,M_\odot$ clouds move with the local wind. Use the [FB22 exchange rates](feedback.md) with equal mixing and cooling factors of 0.448. Store half the available slip losses in wakes at one cloud radius. Set the mixing coefficient to 0.3 and enable flux memory. Compare $f_d=0.841$, $T=4.62$ with immediate return.

![Local dispersions and stored wake energy in a declining spherical wind for two decay coefficients](figures/wake-stress-wind.png)

The upper panels show local dispersions at 0.30 Myr on a 1,024-cell grid. The lower panels sum wake energy over the volume. The small decay coefficient in the right column tests sensitivity while holding the directional model fixed.

For $C_D=1.25$, sample each profile where its specific wake energy peaks. The isotropic dispersion is 17.0 km/s. The directional result has axial and transverse dispersions 28.8 and 8.3 km/s. Random motions do less work against transverse expansion. Over 1 Myr the share of injected wake energy spent on the flow falls from 40.7% to 23.0%, while the share returned as heat by decay rises from 50.9% to 65.6%.

At $C_D=1.25$ and 0.08 respectively, the peak wake energy increases by 24.6% and 57.2%. The increase in final cold mass including outflow is only 0.071% and 0.258%. Halving the resolution changes the two peak energy increases by less than 0.4 percentage points. The runs supply floor heat totaling less than 4% of the wake input. These differences in cold mass are too small to establish a general effect on cloud survival.

Isotropic stellar motions can dilute the angular dependence. At 499 pc and 0.30 Myr, with $C_D=0.08$, the axial and transverse dispersions are 36.3 and 10.4 km/s without direct stellar stirring. Putting 15% of the stellar power into eddies at a scale of 20 pc gives 63.6 and 52.6 km/s. The isotropic model gives 55.6 km/s there. These are local velocities before sightline projection or emission weighting.

## Finite-speed energy transport

With [flux memory](flux-memory.md), the scalar cap on the sum of heat and eddy fluxes alone is insufficient. For example, heat and eddy fluxes can nearly cancel in energy while driving a pressure wave. The solver checks an additional bound before using these fluxes and in their relaxation step.

To derive it, let $e$ be specific thermal energy, $k=k_s+x+y$, $g=2/3$, $\sigma^2=gk$, and $\beta=(g k_s+2x)/k$. For specific axial fluxes $j_e,j_k$, the bound is

$$
2|g j_e+\beta j_k|<\sigma(g^2 e+\beta^2 k).
$$

It reduces to the existing $3|j_e+j_k|<\sigma(e+k)$ at isotropy. The flux diagnostic `turbulent_flux_clipped` includes this test. A failure rescales the stored flux used in that step. It leaves the total energy inventory unchanged.

In a smooth planar interior with all components present, write $P=P_x/\rho$, $D=g^2 e+\beta^2 k$, $J=g j_e+\beta j_k$, $w=j_k/k$ and $V_b=g^2 k_s+4x-\beta^2 k\ge0$. Both fluxes retain the law $D_t j_i=-j_i\partial_r u-\sigma^2\partial_r y_i$ apart from relaxation, with $y_i=e,k$. For a pressure mode at relative speed $\lambda$, the directional fractions give $(\lambda-w) k\,\delta\beta=V_b\,\delta u$. Eliminating the remaining perturbations gives

$$
\lambda=\frac{P}{\lambda}+
\frac{\lambda D+2J}{\lambda^2-\sigma^2}+
\frac{V_b}{\lambda-w}.
$$

The residues at $\pm\sigma$ are $D/2\pm J/\sigma$. The new bound makes both positive. With $|w|<\sigma$, real pressure modes interlace the distinct poles. Other smooth transport modes travel at or within $\pm\sigma$.

Use $\hat x=\max(x,k_w/3)$ and $\hat c^2=5p/(3\rho)+6\hat x$, encompassing both frozen and relaxed fractions. Put $\pi=(p/\rho+2\hat x)/\hat c^2$. Then $\sigma^2/\hat c^2\le\pi$, $P/\hat c^2\le\pi$ and $(D+V_b)/\hat c^2\le1-\pi$. Any outer speed $z=|\lambda|/\hat c>1$ satisfies

$$
z\le\frac{\pi}{z}+\frac{1-\pi}{z-\sqrt{\pi}},
\qquad z\le\left(1-\frac{2}{3\sqrt3}\right)^{-1/2}<1.28 .
$$

The last step maximizes $\sqrt\pi(z^2-\pi)$ over $\pi$. This retains the existing factor 1.28 in the wave time step. This local calculation does not address new populations, discontinuities or a clipped state.

At a shared face the [population and length fluxes](flux-memory.md) use the energy fractions of the sending cell, limited by the fractions present in the receiver. The axial share uses the same donor. In a uniform tube with a common eddy length, a signed flux can move a small change in composition while leaving $g k_s+2x$, $k$ and axial pressure uniform.

## Numerical checks

Run `python -m unittest discover -s tests -p 'test_wake_*.py'`. The tests include [waves and shocks](../tests/test_wake_waves.py), material compression, conservative exchange, the new pressure bound and [a moving tube with clouds, gravity, grains and non-equilibrium ionization](../tests/test_wake_stress.py).

![Wave speed, pressure damping, wave steepening and blast density compared with analytic solutions](figures/wake-stress.png)

Here the unperturbed wake holds 95% of the internal energy in a one-centimeter planar test. Black lines are analytic solutions and symbols sample 512 cells. Panel (a) compares frozen wave speeds with the isotropic speed $c_i$. Panel (b) shows the axial pressure perturbation relative to its initial amplitude $P_a$, with a return time of 0.03 s. Panels (c) and (d) use a frozen wake with initial $f=0.8$.

For the shock reference let $R=\rho_2/\rho_1$, $v_1$ be upstream speed in the shock frame and $q_1=2\rho_1 x_1$. Mass, momentum and energy conservation with $x_2=R^2 x_1$, $y_2=y_1$ give

$$
\rho_1 v_1^2(4-R) = R [5p_1 + q_1 (2R^2+2R+5)].
$$

The table gives worst errors over a planar gas control and wake shares from 50% to 99.9% of internal energy. The initial wake fraction $f$ ranges from zero to one. These stress tests use a Courant number of 0.49 based on the current frozen speed alone.

| Cells | Weak wave speed | Shock speed, 1000 to 1 blast | Maximum amplitude ratio for a two-cell wave |
|---:|---:|---:|---:|
| 64 | 0.572% | 5.37% | 0.495 |
| 128 | 0.281% | 3.14% | 0.499 |
| 256 | 0.100% | 1.85% | 0.500 |
| 512 | 0.028% | 1.00% | 0.500 |

The last column divides the largest acoustic amplitude after one or more steps by its initial value. Longer waves damp less. All 454 controls retained positive density and heat, with total energy residuals below $8\times10^{-15}$ of the initial energy. For a 95% wake with $f=0.8$, resolving the strong blast with 2,048 cells gives a 0.21% error in shock speed. The median transverse energy in the plateau between the shock and contact is within 0.007% of the imposed jump law. At 512 cells it is too large by a factor of two there. In a smooth 10% compression with only 0.1% thermal energy, a small numerical heat surplus still produces an 11% local temperature error at 512 cells.

In an additional 36 tests, a moving contact separates gas with different densities and axial pressure shares. The largest fractional pressure variation near the contact is $1.5\times10^{-8}$ at 128 cells and $2\times10^{-15}$ at 256 and 512 cells. Neither these controls nor the smooth wave-speed bound guarantee pressure balance or temperature accuracy in an arbitrary unresolved interface.

In a steady supersonic wind crossing repeated expansions and contractions under gravity, the relative $L_1$ error in axial specific energy falls from 1.64% at 64 cells to 0.029% at 512 cells. The corresponding transverse errors fall from 0.14% to 0.0023%.

A separate periodic tube test includes stellar and wake motions, heat and eddy fluxes, and all eight linear wave polarizations. At 1,024 cells the largest errors for the outer waves are 0.031% in speed and 0.13% in axial pressure. With a large imposed flux, moving the two populations with centered shares can create a spurious pressure wave from a change in composition. Upwinding the shares suppresses this effect. With nearly opposing heat and eddy fluxes, one short wave still reaches 1.98 times its initial amplitude in a linear norm of all eight perturbations. All 32 opposing-flux tests finish below 0.19 of their starting amplitudes after 1,536 steps. These tests use smooth positive backgrounds.
