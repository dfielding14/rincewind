[Flow tubes](geometry.md) · [Cooling-flow physics](physics.md#how-does-a-sonic-radius-fix-the-accretion-rate)

# A cooling inflow in the same tube as the wind

A variable opening changes how the ambient gas falls in. The initial profile, flux entering through the reservoir, gravity, parcel labels and the wind normalization all use the same $A(r)$. The wind and surrounding halo occupy one stationary tube. This calculation cannot describe a jet displacing a spherical halo sideways.

For example, let the solid angle grow from $2\pi$ to $3\pi$ around $2.5 R_\star$. Save a matched control by changing the power argument from 10 to 0 and giving it separate output paths.

```sh
python -m rincewind.bubble 10 10 8 --n 64 --end .02 --frames 2 \
    --omega 6.283185307179586 --fluted 1.5 2.5 .2 \
    --checkpoint output/expanding-checkpoints --out output/expanding.npz
```

The same options work from Python. Reuse a model to make the wind and its control.

```python
import numpy as np
from rincewind.bubble import bubble, compare
from rincewind.geometry import Fluted

tube = Fluted(1., 1.5, 2.5, .2, omega=2*np.pi)
options = dict(geometry=tube, n=64, end=.02, frames=2)
wind = bubble(10., 10., 8., **options)
control = bubble(10., 0., 8., **options)
excess, dp = compare(wind, control)
print(wind["inflow"], wind["injection"], excess[-1])
```

[Checkpoint refinement](running.md#refining-a-checkpoint) inherits the geometry. The new cells share each parent's conserved quantities according to their tube volumes. The gravity correction uses the new volume centroids.

## What stays fixed in a comparison?

At fixed dimensionless power $\mathcal E$, the injected power is $\mathcal E\dot M_{\rm cf}v_c^2$. Changing the area can change both $\dot M_{\rm cf}$ and the injected power. To compare at fixed **physical power**, rescale $\mathcal E$ by the inverse ratio of accretion rates, or supply rates directly to `rincewind.wind`. In either case compare against a wind-off solution for each geometry.

For $\alpha=-2/3$, $\Omega_0=2\pi$, $S_1=2.5R_\star$ and $\sigma=0.2R_\star$, these are the inward mass rates in code units.

| Sonic radius in $R_\star$ | Final opening $0.75\Omega_0$ | Final opening $1.5\Omega_0$ |
| ---: | ---: | ---: |
| 0.1 | 0.549600 | 0.532835 |
| 10 | 33.87655 | 67.75310 |

For $S=10$ almost all of the change in angle occurs **inside** the sonic radius. The exterior density and velocity profiles are essentially the same, while the section carrying the mass differs by a factor of two.

## Regular sonic conditions

Write $x=\ln(r/r_s)$, $h=d\ln A/dx$, $w=u^2/v_c^2$, $a=c_s^2/v_c^2$ and $u=-v>0$. Continuity gives $\dot M_{\rm cf}=A\rho u$. The [inflow solver](../rincewind/inflow.py) integrates the steady momentum and energy equations,

$$
y=\frac{d\ln u}{dx}=\frac{ha-1-q}{w-a},\qquad
\frac{da}{dx}=\gamma q-(\gamma-1)a(h+y),\qquad
q=\frac{(\gamma-1)r\rho\Lambda}{u v_c^2}.
$$

At the sonic point $w_s=a_s$, regularity requires $q_s=h_s a_s-1>0$. This gives

$$
\dot M_{\rm cf}=\frac{A_s v_c^4}{(\gamma-1)r_s\Lambda(T_s)}a_s(h_s a_s-1).
$$

The accreting slope follows by differentiating numerator and denominator, including $dh/dx$ at the sonic point. We shoot for zero Bernoulli parameter at the outer boundary, following the [spherical calculation](physics.md#how-does-a-sonic-radius-fix-the-accretion-rate). In a cold region at fixed $T_{\rm cut}$, set $\theta=T_{\rm cut}/v_c^2$. The velocity obeys $w-\theta\ln w-2\theta\ln(A/A_s)+2x=\mathrm{constant}$.

A tube can have no smooth solution for the requested sonic radius. A kink at $r_s=R_\star$ gives two incompatible slopes for a changing opening. For [tabulated areas](geometry.md#use-sampled-cross-sections), place $r_s$ away from $R_\star$ and every sample position outside the source. The cubic interpolant can change curvature at those points. Nonpositive $h_s$ would require a nonpositive cooling rate, so a constant-area extrapolation cannot contain the sonic point. Rapid changes in area can produce another critical point, expand the cold gas so that maintaining the floor would require heating, or compress it faster than it can radiate. The solver rejects these cases. It searches for a branch near the spherical solution and does not enumerate every transonic branch of an arbitrary nozzle. A failed shooting search alone does not prove nonexistence. For a wind in initially uniform gas, use the [direct wind driver](geometry.md#run-and-inspect-a-wind) without a sonic radius.

The [tests](../tests/test_geometry_inflow.py) compare against an independent integration in log speed and temperature, check the differential equations on both sides of the transition, and verify that a control stays steady and a refined wind conserves mass and energy.
