[Accretion equations and boundary conditions](halo-accretion.md) · [Halo units](../study/halo_scales.py) · [Mass and travel times](../study/halo_budget.py)

# Can a halo accommodate a spherical cooling flow?

Choosing the sonic radius $R_s$ fixes the gas density as well as the accretion rate. Some regular transonic solutions require more gas than the halo can contain. Check the mass and time scales before evolving the gas or comparing it with a galaxy.

## Set the physical scales

Let $M=M_{200c}$ include **all** gravitating matter. The mean density inside $R=R_{200c}$ is 200 times the critical density at the chosen redshift. With $V=V_{200c}$ this gives

$$
H(z)=H_0\sqrt{\Omega_m(1+z)^3+1-\Omega_m},\quad
R=\left(\frac{GM}{100H^2}\right)^{1/3},\quad
V=\sqrt{GM/R}=10HR,\quad t_{\rm dyn}=R/V.
$$

We adopt rounded [Planck 2018 parameters, Table 2](https://arxiv.org/pdf/1807.06209#page=16), $H_0=67.4$ km s⁻¹ Mpc⁻¹, $\Omega_m=0.315$ and $\Omega_b=0.0493$. The baryon fraction $f_b=\Omega_b/\Omega_m$ is 0.157. The flat matter-plus-Λ approximation neglects radiation and suffices for the low-redshift examples here. The age used below is $\int_z^\infty dz'/[(1+z')H(z')]$.

The [flow initializer](halo-accretion.md#what-does-the-initializer-solve) assumes a flat rotation curve all the way to the cutout. Set $v_c=V$, truncate the mass at $R$, and match to a point-mass potential outside $R$. The **choice** of a flat rotation curve fixes the mass interior to $r<R$ to $Mr/R$. The halo mass definition alone only fixes the value at $R$. The initializer sets the Bernoulli parameter to zero there. No accretion shock or cosmological expansion is evolved.

## Try one dark equilibrium atmosphere

Run this in the checkout with the [ten-element archive](sarkar.md#specify-the-wind). The abundance parameter multiplies each metal/H number ratio. H and He keep their relative abundance. The particle count per gram and the loss per gram are recalculated from the new mixture. Charge exchange is off for this collisional ionization equilibrium (CIE) solution.

```python
import numpy as np
from rincewind.radhydro import cooling_flow
from study.halo_scales import Halo, GYR, KPC, MSUN, YEAR, scaled_plasma
from study.halo_budget import halo_budget

h = Halo(mass_msun=1.e12, redshift=0.)
with np.load("allpaper.npz") as archive:
    plasma = scaled_plasma(archive, metallicity=.3)
rs = .01*h.r200
r = np.geomspace(.05*rs, h.r200, 4097)
flow, rate = cooling_flow(r[0], r[-1], h.v200, rs, plasma)
b = halo_budget(h, r, flow(r))
print(h.r200/KPC, h.v200/1.e5, rate*YEAR/MSUN)
print(b["budget_fraction"][-1], b["shell_fraction"].max())
print(b["travel_time"][-1]/GYR, b["signal_time"][-1]/GYR)
```

Expect 211.55 kpc, 142.59 km s⁻¹ and 4.50 solar masses per year. The modeled gas uses 24.0% of the cosmic baryon allowance. Its peak local density is 4.52% of the assumed total density. Travel from $R$ to the sink takes 8.35 Gyr for a fluid element and 1.33 Gyr for an inward sound wave. Material starting at $R_s$ takes only 9.82 Myr. In a time-dependent calculation use `potential=h.potential` and track actual trajectories when the speed changes.

## Check mass and supply separately

Write $u=-v_r>0$, $\dot M=4\pi r^2\rho u>0$ and $r_0$ for the cutout. For a steady flow,

$$
M_g(r)=\int_{r_0}^r4\pi r'^2\rho\,dr'=\dot M\int_{r_0}^r\frac{dr'}{u}.
$$

| Quantity from `halo_budget` | Meaning |
|---|---|
| `gas_mass`, `total_mass` | $M_g(r)$ and $Mr/R$ in g |
| `budget_fraction` | $M_g(r)/(f_b M)$. Compare at $R$. Stars, the central gas and other baryon phases also need room. |
| `enclosed_fraction` | $M_g(r)/(Mr/R)$. The cutout contributes no gas to the numerator. |
| `shell_fraction` | $4\pi Gr^2\rho/V^2=G\dot M/(V^2 u)$. A value above one anywhere requires negative density in the remaining gravitating matter. |
| `inflow_rate` | Local $4\pi r^2\rho u$ in g s⁻¹ |
| `travel_time`, `signal_time`, `sound_time` | Integrals of $1/u$, $1/(u+c_s)$ and $1/c_s$ over radius, in seconds. The last omits advection. An outward acoustic wave cannot cross the sonic surface from inside it. |

An excessive shell or enclosed fraction contradicts the prescribed gravity. An excessive budget fraction contradicts an assumed cosmic baryon allotment. An individual halo's baryon fraction could differ from the cosmic mean. Ratios comfortably below one leave room to add other components, subject to their own density profiles.

The sink removes gas without changing gravity. If it stored everything below $r_0$, it would accumulate the entire mass allowed there in $Mr_0/(R\dot M)$, even starting with no matter there. In the example this time is 111 Myr. Compare the **measured** integrated sink flux with $Mr_0/R$ when interpreting an evolving calculation.

For a rough reference supply, `h.baryon_rate` uses $f_b$ times the mean halo growth rate in [Fakhouri, Ma & Boylan-Kolchin (2010), eq. 2](https://arxiv.org/pdf/1001.2304#page=7). The fit uses sums of bound subhalo masses in the Millennium simulations. Substituting $M_{200c}$ and this cosmology is approximate. The example gives 7.22 solar masses per year. Mergers, earlier storage and recycling decouple the instantaneous central inflow from this estimate. The corresponding `h.growth_time` is $f_bM$ divided by the reference supply.

## Where could a steady atmosphere have formed?

An atmosphere can relax locally well before gas from $R$ reaches the center. With $\gamma=5/3$ and bolometric loss per volume $\rho^2\Lambda_\rho$, compare

$$
t_{\rm cool}=\frac{P}{(\gamma-1)\rho^2\Lambda_\rho},
\qquad t_{\rm flow}=\frac{r}{u},\qquad
t_{\rm ff}=\frac{\sqrt{2}\,r}{V}.
$$

Here $t_{\rm ff}$ is the usual local gravitational time. For a cooling radius, find the first outward crossing of $t_{\rm cool}=t_{\rm available}$ in the hot subsonic flow. Use the time since the atmosphere formed or was last heated if known. The cosmic age `h.age` gives a generous limit. A profile extending beyond this radius is an imposed reservoir. Even a short cooling time does not establish that the gas was shock heated to begin with. See [Stern et al. (2019), §§2–3](https://arxiv.org/pdf/1906.07737#page=5).

For the example, $t_{\rm cool}(R)=10.70$ Gyr, $t_{\rm age}=13.80$ Gyr and $t_{\rm growth}=21.69$ Gyr. Reducing $R_s/R$ to 0.003 gives an age-limited cooling radius of $0.714R$ and a 15.2 Gyr crossing time. The outer atmosphere then needs a separate assembly history.

### Predict the effect of moving the sonic point

Far outside $R_s$ and well inside $R$, a nearly hydrostatic hot solution at constant $V$ has $P/\rho\simeq 2V^2/3$. Gravity releases energy at rate $uV^2/r$ per mass. For slowly varying temperature this approximately balances $\rho\Lambda_\rho$. Continuity gives

$$
\rho\simeq\left(\frac{\dot M V^2}{4\pi\Lambda_\rho r^3}\right)^{1/2},
\qquad u\simeq\left(\frac{\dot M\Lambda_\rho}{4\pi V^2 r}\right)^{1/2},
\qquad t_{\rm cool}\simeq t_{\rm flow}.
$$

The $r^{-3/2}$ density then gives the stated $P/\rho$ by hydrostatic balance. For $s=R_s/R$ and $a=c_s^2(R_s)/V^2$, regularity gives the **exact** central supply

$$
\dot M=\frac{4\pi s R V^4 a(2a-1)}{(\gamma-1)\Lambda_\rho(T_s)}.
$$

If $a$ and the cooling coefficient stay roughly fixed, $\dot M\propto s M^{5/3} H^{2/3}$, $M_g/(f_b M)\propto s^{1/2} M^{2/3}H^{-1/3}$ and the halo crossing time scales as $s^{-1/2}/H$. Cooling depends strongly on temperature and composition. Recompute the loss and the sonic solution for quantitative comparisons. For example, at $10^{13}\,M_\odot$ and the other default inputs, the required gas mass is already $3.21 f_b M$.

## Separate the effect of the sky from the effect of gravity

Compare halos at the **same circular speed**. Hold $MH$, composition,
$R_s/R$ and $r_0/R$ fixed. Changing redshift then multiplies every length
by $\ell=H_{\rm old}/H_{\rm new}$. At corresponding radii and times,
temperature and velocity are unchanged. Density and pressure scale as
$1/\ell$, travel times and $\dot M$ as $\ell$, and gas mass as $\ell^2$.
Check the baryon budget again because the total halo mass scales only as $\ell$.

The scaling also works when ions take time to react and the gas absorbs
its own radiation. Two-body emission per unit volume scales as
$1/\ell^2$. The path is $\ell$ times as long and the absorbing column is
unchanged, so the intensity produced by the gas scales as $1/\ell$ even
in opaque regions. Scale the incident sky in each frequency band by
$1/\ell$ too. Reaction rates per ion now scale as $1/\ell$, and the
gas spends $\ell$ times as long in each shell. **Ion fractions and ion
columns agree** at equal $tV/R$ and impact parameter $b/R$.

For example, compare $10^{12}\,M_\odot$ at $z=0$ with
$3.30\times10^{11}\,M_\odot$ at $z=2$. Both have $V\simeq143$ km s⁻¹.
First illuminate the smaller halo with $3.03$ times the low-redshift sky.
Then repeat using the measured or modeled high-redshift sky. Any change
between the two smaller halos comes from the radiation. The ratio
$\ell\,\Gamma_{\rm new}/\Gamma_{\rm old}$ of photoionization exposures
for each ion helps predict the response in transparent gas.
[Follow individual ions](halo-response.md) to estimate the change in
oxygen columns or the delay in hydrogen recombination.

This test assumes identical dimensionless gravity and ion populations
at the start and in the supply. It applies to the isolated flow with
two-body rates and fixed cross sections. A stellar source, evolving halo
potential, or density-dependent line suppression can break the scaling.
The [hydrogen test](../tests/test_halo_flow.py) runs both rescaled halos.

## Could the gas reach the sonic point?

For a parcel conserving specific angular momentum $j$, the circularization radius in the flat part of the potential is $r_{\rm circ}=j/V$. The ratio of centrifugal to gravitational acceleration is $(r_{\rm circ}/r)^2$ in the orbit plane. Require $r_{\rm circ}\ll R_s$ to neglect rotation at the sonic point and $r_{\rm circ}\ll r_0$ to neglect it down to the sink.

For scale, let $j=f_j\sqrt{2}\lambda' R V$ where $\lambda'$ is the halo spin of [Bullock et al. (2001), eq. 5 and Fig. 1](https://arxiv.org/pdf/astro-ph/0011001#page=3). At $\lambda'=0.035$ and $f_j=1$, $r_{\rm circ}=0.0495R$. The specific angular momentum of the accreting gas can differ from the halo mean. For the example, $f_j<0.064$ keeps the centrifugal acceleration below 10% of gravity at $R_s$. At the sink the limit is $f_j<0.0032$.

A fast parcel can overshoot $r_{\rm circ}$. For a stream with **total** Bernoulli parameter $B\le0$, positive radial kinetic energy and nonnegative enthalpy, the tangential kinetic energy $j^2/(2r^2)$ must be less than $-\Phi$. Hence at $x=r/R$,

$$
\frac{j}{RV}<x\sqrt{2(1-\ln x)}.
$$

This is only a necessary condition for passage. It already rules out $f_j=1$ inside $0.0154R$ at the reference spin. Torques, external heating and a different central potential can change the limit. [Rotating hot inflows](https://arxiv.org/abs/2306.00092) can flatten and cool near a disk interface. A nonrotating spherical sink measures mass crossing an artificial inner surface. Its flux and escaping radiation depend on how the central geometry is modeled.
