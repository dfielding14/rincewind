[Cloud velocity moments](cloud-moments.md) · [Velocity bins](velocity-bins.md) · [Tests](../tests/test_cloud_spread.py)

# How far do the two origins of one cloud separate?

A cloud gains faster gas along its path. Some of its material gains more momentum than the rest. Can the original gas lag far enough to experience a different ambient pressure? The [standalone diagnostic](../rincewind/cloud_spread.py) estimates this **within-cloud** separation. You supply the history of the whole cloud. No pressure, light or transport in the wind solver changes.

## Follow one cloud

Use launch radius and wind speed as units of length and speed. A constant wind overtakes a cloud initially at rest. Its speed difference from the wind decays at the sum of the gain and drag rates.

```python
import numpy as np
from rincewind.cloud_spread import CloudSpread

q = CloudSpread.sphere(radius=1.)
g, d, dt = .6, .4, .01
for i in range(300):
    t = (i + .5)*dt
    w = np.exp(-(g + d)*t)
    q, cost = q.advance(dt, w, g, fraction=.35, variance=.05, drag=d)

print(f"Original fraction {q.retained:.3f}")
for gas in (q.total, q.original, q.acquired):
    print(f"{gas.x:.3f} {gas.v:.3f} {np.sqrt(gas.var_x):.3f} {np.sqrt(gas.var_v):.3f}")
```

The surviving original fraction is 0.165. The results are mass weighted.

| Gas | Position offset | Speed offset | Position dispersion | Speed dispersion |
| --- | ---: | ---: | ---: | ---: |
| All | 0 | 0 | 0.543 | 0.047 |
| Original | −0.197 | −0.044 | 0.528 | 0.057 |
| Acquired | 0.039 | 0.009 | 0.537 | 0.039 |

The offsets are relative to the cloud centroid. Each dispersion is about its **own** population mean. The field `cov_xv` is the central position–velocity covariance. In free flight the position variance changes at twice this covariance. The original and acquired weights are `q.retained` and `q.acquired_fraction`. Ignore a record with zero weight. At launch, `sphere` puts every gram at the same speed and gives it axial position variance $R_0^2/5$. Set `retained` to an initial original fraction below one for a uniformly mixed sphere. A snapshot of a cloud with prior velocity sorting is insufficient to restart the calculation.

## Inputs along a changing path

Use one system of units. Each argument can be a scalar or a NumPy array for a batch of independent paths. Advance **forward in time** and evaluate fields at the step midpoint. The supplied path and gain rate should describe the same history.

| Argument | Meaning |
| --- | --- |
| `slip` | Signed wind speed minus centroid speed, $w=U-u$. The sign can change. |
| `gain` | Gross rate of arriving mass per cloud gram, $g=\dot M_{\rm in}/M$. Loss alone cannot determine this rate. |
| `fraction`, `variance` | Mean and variance of the local donor fraction $X$, weighted by **new mass**. |
| `drag` | Linear relaxation rate toward the wind, shared by both origins. Omit momentum already delivered with the acquired mass. |
| `shear` | Axial derivative of wind speed $\partial_r U$, in inverse time. |
| `tide` | Axial derivative of shared body acceleration, in inverse time squared. |

For a capture of $G$ grams onto $M$ grams with no other change, use $g\Delta t=\ln(1+G/M)$ and midpoint slip $w_{\rm start}\exp(-g\Delta t/2)$. For uniform stripping at rate $l$ per gram, total mass changes by $\exp[(g-l)\Delta t]$, while the original fraction changes by $\exp(-g\Delta t)$. No stripped and subsequently recovered material rejoins the surviving original label. A single shell can receive clouds of different ages. Follow each history separately before pooling their statistics.

The last three inputs default to zero. For a smooth potential $\Phi$ and confining pressure $P$, the body acceleration is $-\Phi' - P'/\rho_c$. Its derivative depends on how the cloud density $\rho_c$ responds. A changing flow-tube area affects the local fields and rates. Area divergence by itself produces no axial stretching of freely moving parcels at identical speed. Refine the step until the widths converge, especially for strong drag or compressive tides.

## What do the moments measure?

* [Velocity bins](velocity-bins.md) transport different streams through the wind. [Selective capture](selective-capture.md) can populate those bins with fast recipients and slower neighbors. The dispersion between their centroids can already include the very motion estimated here.
* [CloudEnsemble](cloud-moments.md) tracks velocity and many passive mass fractions for prescribed donors. Its pressure impulse acts in proportion to the first label. `CloudSpread` predicts the joint spread of position and velocity for two origins on a given bulk path, with a common drag coefficient. Their homogeneous pickup predictions for velocity agree.
* Internal cloud turbulence carries pressure and kinetic energy. A fast wing moving away from the head can broaden an absorption line without supporting the head. Line widths also depend on which material absorbs or emits. Only use these axial moments for a specific tracer when its weight in each origin is known.

The dimensionless product $\sigma_x|\partial_r\ln P|$ estimates a pressure variation over one spatial dispersion. A large value calls the assumed common rates into question. Sharp transitions require more information about the profile than its first two moments. In slowly cooling flows, confinement can keep the cloud compact even when its velocity dispersion is substantial. In strongly shocked flows, acceleration can differ across a cloud even before any capture. Treat the estimated dispersions as a test of the proposed pickup process.

## One update

For random, spatially uniform pickup let $R$ be the fraction of a parcel supplied by material present at the beginning of the step. Write $r=\exp(-g\Delta t)$, $a=\langle X\rangle$, $b=\langle X^2\rangle$. The [encounter law](cloud-moments.md#what-sets-the-spread) gives the moments of $R$ weighted by final mass,

$$
\langle R\rangle=r,\qquad \langle R^2\rangle=r^{2-a},\qquad
\langle R^3\rangle=r^{3-3a+b}.
$$

Weight this distribution by $R/r$ for **both** resident origins and by $(1-R)/(1-r)$ for the fresh mass. The latter inherits its recipient's position. In the new frame the parcel speed is $Rv+(1-R)(\partial_r U)x+(r-R)w_0$, where $x,v$ are offsets in the old frame and $w_0$ is the slip entering the isolated pickup step. The code averages this change and its square, then pools fresh gas with previous acquisitions. Drift and linear acceleration each have two half steps around pickup.

The returned `cost` is the extra axial kinetic energy per surviving resident gram before the last acceleration and drift. It is measured relative to sharing the captured mass evenly at every position,

$$
E_{\rm extra}=\tfrac12(r^{1-a}-r)\,
  \big\langle [w_0+(\partial_r U)x-v]^2\big\rangle_{\rm residents}.
$$

This energy comes out of the kinetic energy released in inelastic mixing. It is zero for an evenly shared gain and bounded above by the fully shared mixing loss. A wind calculation may already have spent that energy on light, stirring or relative motion between velocity bins. **Do not add this diagnostic to those budgets.**
