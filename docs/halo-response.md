# Which ions remember their earlier conditions?

The [halo experiment](halo-cooling.md) evolves the gas and the radiation
together. Two simpler calculations help explain the result. Use an
atomic plasma without charge exchange and the same rates as the evolution.

## Hold one parcel fixed

For one element, let $x_q$ be the fraction of nuclei with $q$ electrons
removed. The matrix $Q$ has one **column** per starting ion. Each column
sums to zero. Recombination removes one unit of charge. Electron impact
or absorption adds one, and some absorptions eject two electrons.
With fixed electron density, temperature and incident light,
$x(t)=\exp(tQ)x(0)$.

For example, use a [saved snapshot](halo-cooling.md) `gas` and the
`plasma` used to run it. The following predicts how oxygen at half
the virial radius responds to the unattenuated sky for 10 Myr.

```python
import numpy as np
from scipy.linalg import expm
from study.halo_response import rate_matrix
from study.halo_scales import YEAR

i = np.argmin(abs(gas["radius"] / gas["r200"] - .5))
oxygen = plasma.atomic_numbers[plasma.element] == 8
x = gas["fractions"][i, oxygen]
flux = 4 * np.pi * gas["background"]
Q = rate_matrix(plasma, 8, gas["temperature"][i], gas["ne"][i], flux)
x10 = expm(1.e7 * YEAR * Q) @ x
print(x10[5:8])  # O VI, O VII, O VIII
```

To include attenuation and halo emission, use the sum of `flux_gas` and
`flux_background` at the parcel from [`observe`](halo-observing.md).
Those arrays already include the integral over direction. For a history
of changing conditions, advance through each interval in order with its
own $Q$. Check the result by halving the interval. Compare predicted
and evolved fractions at matching radii or project both onto the same
sightline. This prediction omits changes in the gas and radiation
caused by the tracer itself. Advection across steep gradients can also
spoil a comparison at fixed radius.

### Bound the effect of unknown starting charges

Suppose we know the gas trajectory and the light along it. Would a
different mix of ions entering the halo change the O VII fraction at
the end of the trip? Repeat the experiment above for **all** possible
initial oxygen charges at once.

```python
U = expm(1.e7 * YEAR * Q)
lower, upper = U[6].min(), U[6].max()
print(lower, x10[6], upper)
```

Column $q$ of $U$ gives the outcome if every nucleus starts at charge
$q$. The final O VII fraction is a weighted average of row 6, so
it must be in the printed interval. Both extremes are attainable.
For an earlier segment of duration `dt` with rates `Q_early`,
extend the path with `U = U @ expm(dt * Q_early)`. Earlier segments
go on the **right**. Each column in the new matrix averages old
columns, so the possible range can only shrink. Try tracing a parcel
upstream from the sonic point until the width falls below 0.01.
This bounds only dependence on the initial charges at fixed electron
density, light and gas trajectory. A pressure change far upstream
can still alter that trajectory.

## Does the light slow the cooling?

Photons can heat the gas directly. They can also remove ions that would
otherwise be efficient coolants. For the same oxygen and the same parcel
as above, try

```python
from study.halo_response import thermal_rates

T, ne = gas["temperature"][i], gas["ne"][i]
_, dark = thermal_rates(plasma, 8, T, ne, np.zeros_like(flux))
_, light = thermal_rates(plasma, 8, T, ne, flux)
direct_heating = (dark - light) @ x10
lost_cooling = dark @ (x - x10)
```

Suppose `x` was initially in collisional equilibrium. The sum of the two
terms is the reduction in net thermal losses by oxygen after 10 Myr, in
erg per gram of gas per second. For an initial state out of equilibrium,
advance `x` with the dark reaction matrix too and use the resulting
fractions in place of `x` in the last line.

For one element, the gas loses thermal energy at a rate equal to emitted
minus absorbed photon power **plus** the rate at which it stores energy
in ionization. If $b_q$ is the ionization energy held per gram of gas
when all nuclei of that element have charge $q$, the latter rate is
$b^T Q x$. This term vanishes in ionization balance. It prevents
counting the full energy of a newly absorbed ionizing photon as heat.
The calculation assumes low-density atomic emission and omits neutral
collisions, molecular processes and charge exchange.

To estimate the early gas response, sum the saved losses over all
elements and multiply by gas density. Call the result
$\Delta{\cal L}(r,t)$. Before the gas moves appreciably, its extra
pressure is approximately $(\gamma-1)\int_0^t \Delta{\cal L}\,dt'$.
An outward decline of this extra pressure slows an inflow. Check that
the time is short compared to cooling and sound travel across the
pressure gradient. Predicting the late central accretion rate requires
following the changing gas and the light.

## Account for the missing neutral hydrogen

For H let $A=Q_{0,1}$ be the recombination rate per proton and
$I=Q_{1,0}$ the total ionization rate per neutral atom. Where $A+I>0$,
define $\tau=1/(A+I)$ and $x_*=A\tau$. The instantaneous neutral
fraction $x_*$ uses the **actual** electron density, temperature and light.
It need not be the fraction in a halo evolved in equilibrium.

Let $x$ be the actual neutral fraction. Its material derivative obeys

$$
\frac{Dx}{Dt}=A(1-x)-Ix,\qquad x_*-x=\tau\,\frac{Dx}{Dt}.
$$

Thus gas becoming neutral contains less H I than instantaneous balance
would predict, even when its density and temperature are identical.
For a steady spherical inflow with hydrogen mass fraction $X_{\rm H}$
and positive inward mass flux $\dot M$, the neutral mass deficit is

$$
\int (x_*-x)\,dM_{\rm H}
=X_{\rm H}\dot M\int_{\rm outer}^{\rm inner}\tau\,dx.
$$

This signed integral allows an ionizing region to cancel a recombining
region. If the gas is changing with time, use the local identity with
$D/Dt=\partial_t+v\partial_r$. A spatial gradient alone no longer
measures the lag.

## Can the gas reach 50% neutral before it reaches the sink?

Follow a parcel that has just cooled to $20\,000$ K. Let $X<1/2$
be its neutral fraction there. Count the recombinations a proton
could experience in a fully ionized hydrogen gas along the rest of
the trajectory,

$$
\mathcal A = \int \alpha(T)\,n_{\rm H}\,dt .
$$

Use the total coefficient for recombination of H II. In a steady
inflow $dt=|dr|/|v|$. For pure hydrogen with no further ionizations,
$dx/dt=\alpha n_{\rm H}(1-x)^2$. Hence
$x/(1-x)=X/(1-X)+\mathcal A$. One unit of $\mathcal A$ takes gas
from fully ionized to half neutral.

Other elements supply extra electrons. Let $y$ be their total
number of electrons, bound and free, per H nucleus. Then
$n_e/n_{\rm H}\le 1-x+y$. Even with all those electrons free
and no new ionizations, reaching $x=1/2$ requires

$$
\mathcal A \ \ge\ \int_X^{1/2}
\frac{dx}{(1-x)(1-x+y)}
=\frac{\ln(1+2y)-\ln(1+y/(1-X))}{y}.
$$

Use the pure-hydrogen limit $2-1/(1-X)$ at $y=0$. If the
parcel fails this test, removing photoionizations alone cannot
make it half neutral **along this trajectory**. Changing the
light can also change the temperature, density and travel time.
Passing the test leaves the outcome open. For instance, photons
emitted by recombining gas can ionize nearby atoms. The bound
assumes electron capture is the only source of H I. It does
not include charge exchange or grain reactions.
