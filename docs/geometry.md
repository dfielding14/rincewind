[Rincewind](../README.md) · [Manual](README.md)

# Winds in a flow tube

Use a stationary flow tube with cross section $A(r)=\Omega(r)r^2$. Gas variables still depend only on radius and time. The wind, swept gas and any background inflow **share the same tube**. Its sides confine the gas without exchanging mass or energy. This approximation omits lateral escape, mixing across the sides and the dynamics that determine the opening angle. With no geometry options Rincewind uses its original spherical solver.

[Nguyen & Thompson (2021), §3.1, equations 23–26](https://academic.oup.com/mnras/article/508/4/5310/6384841) illustrate two such area laws. In [their M82 analysis, §4.2 and figures 9–10](https://arxiv.org/pdf/2108.07343#page=11), they inferred separate area profiles north and south of the disk from transverse X-ray surface brightness profiles. The measured geometry brought the density and temperature closer to the observations. Including mass loading improved the match further. Rincewind accepts both analytic area laws and [sampled cross sections](#use-sampled-cross-sections). Changing the tube shape alone adds no mass to the flow.

## Choose an area law

Both analytic models set $\Omega=\Omega_0$ for $r\le R$, where $R$ is the source radius. They join continuously at $R$. All radii are in the run's length units. Use `--omega` for $\Omega_0$ in steradians, or omit it for $4\pi$. Specifying only `--omega` selects a constant opening angle.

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

## Use sampled cross sections

For measured areas, supply `--area-table FILE` with two whitespace-separated columns, distance and area. In Python, pass `geometry=Tabulated(rsrc, radii, areas)`. Use increasing nonnegative distances, strictly positive areas and at least one sample beyond the source. For a length unit $L$, enter distances in $L$ and areas in $L^2$. If the measurements are full widths $D$, adopting a circular cross section gives $A=\pi D^2/4$.

This illustrative table widens, contracts, then widens again. The interpolation preserves these extrema.

```python
from rincewind.geometry import Tabulated
from rincewind.wind import simulate

tube = Tabulated(.04, [0., .045, .075, .12, .25], [.003, .005, .008, .007, .018])
run = simulate(geometry=tube, rsrc=tube.R, rout=.2, mdot=.2, pdot=.5, power=1.,
               p0=.05, cooling=None, n=32, end=.005, frames=2)
```

The solver builds a shape-preserving cubic interpolant (PCHIP) of **area versus distance** using all the samples. By default it holds the nearest area constant outside their range. It then uses the interpolated source area $A(R)$ to set $A(r)=A(R)(r/R)^2$ for $r<R$. A sample at zero can influence $A(R)$, but the modeled core still tapers to zero. The extrapolation and the shape of the core are assumptions. The area is continuous and its derivative can jump at the source and the ends of the data. At a join the derivative methods return the limit on the right.

In Python, use `Tabulated(rsrc, radii, areas, cone_start=z1)` to assume conical expansion at large distances. Choose $z_1$ beyond the last sample $(z_0,A_0)$. For $r\ge z_1$ the area is $A_0(r/z_0)^2$. A cubic joins the last sample to the cone with continuous area and slope at both ends. This option sets the slope at $z_0$ to zero, which can change the interpolation in the last measured interval. The curvature can jump at either end of the transition. Check how sensitive the flow is to the assumed transition length $z_1-z_0$.

Omit `--omega` with a table. If $r$ measures height along a lobe, $A(R)/R^2$ is just a normalization and can exceed $4\pi$. For a radial sector check $A(r)/r^2\le4\pi$ throughout the domain. When modeling one lobe, supply the mass, momentum and power for **that lobe**.

## Run and inspect a wind

This adiabatic example doubles the opening from 2 to 4 steradians. For contraction, change the factor from `2` to `.5`. For a flared cylinder, replace `--fluted 2 .10 .008` with `--flared .20`.

```sh
python -m rincewind.wind --rsrc .04 --rout .6 --pdot 0 --amplitude 0 \
    --omega 2 --fluted 2 .10 .008 --n 128 --end .05 --frames 5 \
    --moving-budgets --out output/tube.npz
```

The Python equivalent of the geometry option is `geometry=Fluted(.04, 2., .10, .008, omega=2.)` or `geometry=Flared(.04, .20, omega=2.)`, imported from `rincewind.geometry`. The first argument must match `rsrc`. The rates `mdot`, `pdot` and `power` are **totals in the modeled tube**, distributed uniformly per unit volume between `rin` and `rsrc`. To hold the injection per steradian fixed as you vary the opening, scale all three rates with $\Omega_0$.

Archives and checkpoint settings include the `geometry_*` fields. Tabulated tubes save the original samples as `geometry_radii` and `geometry_areas` and, if supplied, the transition endpoint as `geometry_cone_start`. Recovering the model does not require the original file. Use the fields to recover the volume centroid and instantaneous mass flux through the tube.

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

For a tabulated tube, split each cell at the source and the sample positions. On a piece with midpoint $m$ and half-width $h$, write $A=p+qt+st^2+ut^3$ with $t=(r-m)/h$. Integrating from $t=-1$ to $1$ gives

$$
V=2h(p+s/3), \qquad \int rA\,dr=mV+2h^2(q/3+u/5).
$$

For gravity, dividing the cubic by $r=m+ht$ leaves a polynomial and a logarithmic integral. A series in $h/m$ avoids cancellation on thin cells. The solver adds the moments of all pieces that overlap each cell. This works best with short measurement tables because the cost grows with the number of samples. The [tabulated tube tests](../tests/test_geometry_tabulated.py) compare the result with independent quadrature.

At $t=0.05$, the example above and its two variants gave the following tracer contact radii on a 128-cell moving mesh. These are short regression checks at a single resolution.

| Tube | Final contact radius |
| --- | ---: |
| Fluted, factor 2 | 0.1663 |
| Fluted, factor 0.5 | 0.1909 |
| Flared, break radius 0.20 | 0.2415 |

All three runs used local substeps. The global mass, radial momentum, energy and wind mass residuals were below $10^{-14}$ in code units. Run the [geometry tests](../tests/test_geometry.py) with `python -m unittest discover -s tests -p 'test_geometry*.py'`. They check independent quadrature, stationary gas on a deforming mesh, pressure balance, an isentropic nozzle, inward gravity in a contracting area, conduction and budget closure.
