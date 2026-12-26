[Rincewind](../README.md) · [Manual](README.md)

# Winds with a changing solid angle

Use a stationary flow tube with cross section $A(r)=\Omega(r)r^2$. Gas variables still depend only on radius and time. The wind, swept gas and any background inflow **share the same tube**. Its sides confine the gas without exchanging mass or energy. This approximation omits lateral escape, mixing across the sides and the dynamics that determine the opening angle. With no geometry options Rincewind uses its original spherical solver.

[Nguyen & Thompson (2021), §3.1, equations 23–26](https://academic.oup.com/mnras/article/508/4/5310/6384841) illustrate two such area laws. In [their M82 analysis, §4.2 and figures 9–10](https://arxiv.org/pdf/2108.07343#page=11), they inferred separate area profiles north and south of the disk from transverse X-ray surface brightness profiles. The measured geometry brought the density and temperature closer to the observations. Including mass loading improved the match further. Rincewind implements their two **analytic examples**. It does not include the measured M82 profiles or infer mass loading from geometry.

## Choose an area law

Both models set $\Omega=\Omega_0$ for $r\le R$, where $R$ is the source radius. They join continuously at $R$. All radii are in the run's length units. Use `--omega` for $\Omega_0$ in steradians, or omit it for $4\pi$. Specifying only `--omega` selects a constant opening angle.

| Option | Behavior outside the source |
| --- | --- |
| `--fluted FACTOR CENTER WIDTH` | A smooth change from $\Omega_0$ toward $\Omega_0\,\mathrm{FACTOR}$ |
| `--flared SCALE` | Nearly cylindrical out to the break radius `SCALE` when it is much larger than $R$, then asymptotically conical |

For the fluted tube let $F=\mathrm{FACTOR}$, $S_1=\mathrm{CENTER}$ and $\sigma=\mathrm{WIDTH}$. Equations 24–26 give

$$
\frac{\Omega(r)}{\Omega_0}=1+(F-1)
\frac{e^{(r-S_1)/\sigma}-e^{(R-S_1)/\sigma}}
     {1+e^{(r-S_1)/\sigma}}.
$$

Thus $F>1$ widens the solid angle and $0<F<1$ narrows it. The **area** decreases only where $d\ln\Omega/d\ln r<-2$. Require $S_1\ge R$, $\sigma>0$ and $0<\Omega_0\max(1,F)\le4\pi$. To widen the tube, choose a source angle smaller than $4\pi$.

For the flared cylinder we normalize equation 23 at the source. With break radius $b=\mathrm{SCALE}>0$,

$$
A(r) = \Omega_0 R^2\,\frac{b^2+r^2}{b^2+R^2}.
$$

Its solid angle decreases to $\Omega_0 R^2/(b^2+R^2)$ while its area always grows.

## Run and inspect a wind

This adiabatic example doubles the opening from 2 to 4 steradians. For contraction, change the factor from `2` to `.5`. For a flared cylinder, replace `--fluted 2 .10 .008` with `--flared .20`.

```sh
python -m rincewind.wind --rsrc .04 --rout .6 --pdot 0 --amplitude 0 \
    --omega 2 --fluted 2 .10 .008 --n 128 --end .05 --frames 5 \
    --moving-budgets --out output/tube.npz
```

The Python equivalent of the geometry option is `geometry=Fluted(.04, 2., .10, .008, omega=2.)` or `geometry=Flared(.04, .20, omega=2.)`, imported from `rincewind.geometry`. The first argument must match `rsrc`. The rates `mdot`, `pdot` and `power` are **totals in the modeled tube**, distributed uniformly per unit volume between `rin` and `rsrc`. To hold the injection per steradian fixed as you vary the opening, scale all three rates with $\Omega_0$.

Archives with a tube contain scalar `geometry_*` fields. Use them to recover the volume centroid and instantaneous mass flux through the tube.

```python
import numpy as np
from rincewind.geometry import from_run
from rincewind.radial import centers

with np.load("output/tube.npz") as run:
    tube = from_run(run)
    r = centers(run["edges"][-1], geometry=tube)
    rho, v, p, wind = run["q"][-1].T
    area = 4*np.pi*r**2 if tube is None else tube.area(r)
    mdot = area*rho*v
```

The mass flux above is a cell-center estimate in the lab frame. Use the saved face budgets for time-integrated exchanges. `from_run` returns `None` for a spherical archive. See [cooling inflows in a tube](geometry-inflow.md) for the accretion solution, wind normalization and restrictions on the sonic point. The survey stopping rules assume spherical runs.

## What changes in the equations?

Replace the spherical flux divergence by $A^{-1}\partial_r(AF)$ in each of the [radial conservation laws](physics.md). The momentum equation becomes

$$
\partial_t(A\rho v) + \partial_r[A(\rho v^2+P)]
= P A' - A\rho\Phi' + A s_p.
$$

The $P A'$ term is the force exerted by the sides of the tube. It cancels the area derivative in the pressure flux. The sides are stationary, so there is no corresponding power source. An adiabatic steady wind with no sources, shocks or gravity obeys

$$
\rho v A=\text{constant},\qquad
(\mathcal M^2-1)\,d\ln v=d\ln A.
$$

Reducing the rate of divergence slows the drop in density and temperature in a highly supersonic free wind. If the area decreases, supersonic gas can decelerate. A sufficiently narrow throat can preclude a smooth supersonic solution. Resolve changes in $A$ with several cells and check the profiles at higher resolution.

## Discretization and validation

On a cell $[a,b]$, use $V=\int A\,dr$ and the centroid $c=\int rA\,dr/V$. A moving face uses its mean area $\bar A=\int_{x}^{x'} A\,dr/(x'-x)$ in both the Riemann flux and the constant-pressure force. Thus $\bar A(x'-x)$ equals the volume swept out, even across a sharp change in opening. For the limited pressure slope the first moment of $A'$ is $(b-c)A(b)+(c-a)A(a)-V$. Gravity in the logarithmic halo uses $\int A/r\,dr$ and the [hydrostatic reconstruction](numerics.md). The gravitational acceleration stays inward even where $A'<0$. All conducting channels use the local face area, including the flux saturation limit. Ambient parcel positions are found by inverting the enclosed tube volume.

Flared moments are analytic. For the fluted tube, split the transition into intervals of one sigmoid width and integrate by nine-point Gauss–Legendre quadrature. Precomputed sums cover whole intervals. Direct integration at either end avoids subtracting nearly equal volumes in thin cells.

At $t=0.05$, the example above and its two variants gave the following tracer contact radii on a 128-cell moving mesh. These are short regression checks at a single resolution.

| Tube | Final contact radius |
| --- | ---: |
| Fluted, factor 2 | 0.1663 |
| Fluted, factor 0.5 | 0.1909 |
| Flared, break radius 0.20 | 0.2415 |

All three runs used local substeps. The global mass, radial momentum, energy and wind mass residuals were below $10^{-14}$ in code units. Run the [geometry tests](../tests/test_geometry.py) with `python -m unittest discover -s tests -p 'test_geometry*.py'`. They check independent quadrature, stationary gas on a deforming mesh, pressure balance, an isentropic nozzle, inward gravity in a contracting area, conduction and budget closure.
