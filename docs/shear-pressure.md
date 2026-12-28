[Steady shear layers](shear-layers.md) · [Solver](../rincewind/shear_pressure.py) · [Tests](../tests/test_shear_pressure.py)

# Can the motions supporting a layer also carry its shear stress?

A wind deposits tangential momentum as it joins a cloud. If random motions carry that momentum, they also exert pressure. Giving them more energy can help them carry the stress. It changes the density and cooling, and it can demand more power than the shear supplies locally.

This diagnostic solves for a steady layer at fixed total pressure. It returns even a physically inconsistent solution so you can locate the failure. It leaves the wind unchanged.

## Try three strengths

Use the shape of the bundled [solar cooling curve](../rincewind/radhydro/solar.txt) from [Gnat & Sternberg](https://arxiv.org/abs/astro-ph/0608181). For this example alone, take the gas enthalpy proportional to temperature, ignoring changes in particle number and binding energy. Work in dimensionless units. The cloud is at 20,000 K and the wind at one million K.

~~~python
from pathlib import Path
import numpy as np
from rincewind import shear_pressure

curve = Path(shear_pressure.__file__).parent / "radhydro" / "solar.txt"
T, coefficient = np.loadtxt(curve, unpack=True)
h = T / T[0]
pressure, variance = 1., .02
rho = pressure / (.4*h + variance)
loss = rho**2 * coefficient / coefficient.max()

for g in (0., .1, .55):
    p = shear_pressure.layer(h, rho, loss, cold=2., hot=100., slip=10.,
                             pressure=pressure, variance=variance,
                             mass_flux=.001, strength=g, to_cloud=.03)
    stress = (p.covariance / p.variance).max()
    deficit = p.dy @ np.maximum(0., -p.dissipation) / p.layer.available
    print(g, stress, p.tracer_min.max(), deficit)
~~~

| Strength | Largest required velocity correlation | Minimum wind label at the cloud | Power deficit / incident power |
|---:|---:|---:|---:|
| 0 | 5.83 | 0.000034 | 0 |
| 0.1 | 0.410 | 0.000034 | 0 |
| 0.55 | 0.410 | 0.000034 | 0.0504 |

The first profile requires a correlation above one. At strength 0.1 the stress and dissipation tests pass. The tracer also passes if enough wind material was already present at the cloud surface. At strength 0.55 the motions would need an additional energy source over part of the layer. Locate it with `p.layer.fraction[p.dissipation < 0]`. **Every profile radiates 97% of the incident power.** Global energy balance alone misses both failures.

## What carries pressure and energy?

Let $Y$ run from 0 at the cloud to 1 in the wind, $w$ be the tangential slip and $j>0$ the inward mass flux per area. Tabulate gas specific enthalpy $e$, density $\rho_0(e)$ and volumetric loss $\mathcal L_0(e)$ at total pressure $P$ and constant one-dimensional velocity variance $s_0^2$. The gas enthalpy can include chemical binding. An additive constant, such as the floor enthalpy $5s_0^2/2$, cancels if included consistently in both boundaries and the table.

Take equal variances in the three directions. Prescribe the additional random specific enthalpy $q$ by choosing a strength $0\le g\le1$. With $h=e+q$,

$$
q=g(1-Y)(h-h_c),\qquad
s^2=s_0^2+2q/5,\qquad
\frac{1}{\rho}=\frac{1}{\rho_0(e)}+\frac{2q}{5P}.
$$

This assumes the gas pressure per density at given $e$ stays fixed. The random pressure is $P_r=\rho s^2$. The default loss is $\mathcal L_0(e)(\rho/\rho_0)^2$. For density-dependent line quenching, pass a vectorized `cooling(e, rho)` returning the **volumetric** loss at the new density. It should reproduce the interpolated loss on the original isobar.

Use `p.gas_enthalpy` for temperature, for example `10.**np.interp(p.gas_enthalpy, h, np.log10(T))`. The energy budget uses `p.layer.enthalpy`, which includes $q$. With $A=h_h-h_c+w^2/2$, primes denoting $Y$ derivatives and $\beta=$ `to_cloud`, the [transport law](shear-layers.md) at exponent one gives

$$
h''+w^2=\frac{\tau}{\rho_h}\mathcal L(e,\rho),\qquad
h(0)=h_c,\quad h'(0)=A\beta,\quad h(1)=h_h .
$$

The unknown $\tau$ is `p.layer.time`. The depth is $j\tau/(2\rho_h)$. `p.layer.thin_time` is the estimate from the original table at $g=0$. At the cloud, $q=0$ but $q'(0)=gA\beta$. Random enthalpy transport supplies this part of the surface energy flux.

## Three local tests

- **Stress.** At inward speed $a=j/\rho$, the magnitude of the required normal–tangential velocity covariance is $a|w|(1-Y)$. Require `p.covariance <= p.variance` everywhere. Even arbitrarily strong interior motions leave the cloud-edge variance at $s_0^2$.
- **Wind material.** If the wind label at the surface is $m_0$, its local mean is $m=Y+(1-Y)m_0$. Transport requires a normal velocity–label covariance of magnitude $a(1-m)$. A label in $[0,1]$ has variance at most $m(1-m)$, so require $a^2(1-m)\le s^2m$. Solving point by point for $m_0$ gives `p.tracer_min`. A pure cloud surface fails at finite uptake. For a supplied $m_0$, the labeled mass per capture rate is `p.layer.wind_time + m0*p.layer.cloud_time`. These two covariance tests leave the tangential flux of the label free.
- **Power.** Allow both gas and random enthalpy to diffuse. The inward flux of random kinetic energy per unit mass flux is $B=3s^2/2+(1-Y)q'$. Adding shear production and compressional work gives the required dissipation per captured mass per $dY$,

$$
S=B'+(1-Y)w^2-s^2(\ln\rho)'=(1-Y)(w^2+q'')-\frac{P_r'}{\rho}.
$$

Require `p.dissipation >= 0` throughout the layer if there is no other source of random energy. Dropping the pressure derivative can change the sign. The deficit in the example integrates $\max(0,-S)/A$ over $Y$.

## What can the calculation miss?

The solver starts from `shear.layers(...)[branch]` and increases $g$ in steps. It checks the starting time and wind slope, the emitted power and its first moment. It samples both boundaries and both one-sided pressure gradients at resolved crossings of table knots. Repeated fractions with zero weight in `p.dy` keep the two limits. The weights in `p.layer.light`, `mass` and `volume` already include the integration measure.

Sharp extrema can escape sampling. Nearby branches may merge or switch as $g$ changes. Repeat with `refine=2`, smaller `tol` and a finer gas table before using a marginal result. A numerical failure raises `ValueError` and leaves the existence of other profiles open.

The strength and flux law are trial assumptions. Passing all three tests leaves stability, the actual turbulent decay rate and [material supply](layer-limits.md) open. Check that the layer is thin compared with the cloud radius and that normal ram pressure $j^2/\rho$ is small compared with $P$.
