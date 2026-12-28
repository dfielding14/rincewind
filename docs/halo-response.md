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
