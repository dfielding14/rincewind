[Manual](README.md) · [Wind and plasma](radhydro.md) · [Area laws](geometry.md)

# Ionizing light in a confined wind

How much ionizing light reaches the end of an outflow? A narrow channel can keep the gas dense while letting photons escape through the sides. Specify the gas area with `geometry`. To illuminate the gas, also set `tube` to the number of polar angles in **each** hemisphere. This choice models **one straight lobe with circular cross sections**. The coordinate called `radius` in `Wind` is now height $z$ along its axis.

## Change the opening beyond the cluster

These two runs start with identical gas and stars out to 50 pc. The cone keeps widening. The flared tube widens slowly until 250 pc. The [cluster](../examples/ionizing_cluster.py) supplies the same total mass, power and photons per second to each lobe.

```python
import numpy as np
from examples.ionizing_cluster import cluster, pc, Myr
from rincewind.geometry import Fluted, Flared

R = 50*pc
cone = Fluted(R, 1., R, R, omega=np.pi)
flared = Flared(R, 5*R, omega=np.pi)
for shape in (cone, flared):
    wind = cluster(geometry=shape, tube=16, tube_faces=[.5*R, .75*R])
    end = wind.advance(wind.initial(1., 8000.), .5*Myr)
    peak = wind.profile(end)["velocity"].max()/1.e5
    total = end.photons[:2].sum()
    inner, outer, side = end.light_boundary[:3].sum(axis=1)/total
    print(type(shape).__name__, peak, float(outer), float(side))
```

At 0.5 Myr the flared tube has a lower peak speed. A larger fraction of the light has escaped through its sides. The fractions count both cluster and transported wind photons since launch. The two lobes started with the same ambient density, so they contain different total gas masses.

| Lobe | Gas cells | Peak speed [km/s] | Outer fraction | Side fraction |
|---|---:|---:|---:|---:|
| Cone | 50 | 311 | 0.000055 | 0.646 |
| Cone | 200 | 334 | 0.000055 | 0.636 |
| Flared | 50 | 144 | 0.000017 | 0.807 |
| Flared | 200 | 150 | 0.000017 | 0.799 |

The snippet uses 50 cells. For 200, change the example to 201 equally spaced edges and set `radius=edges[40]`. The temperature and neutral fraction change sharply in the swept layer. Resolve it before using its line emission. This example has only hydrogen.

For a cooling control with `mode="cie"`, supply just `geometry`. To use measured widths $D(z)$, supply `Tabulated(R, heights, np.pi*widths**2/4)` from `rincewind.geometry`. Use cm for every length. All three area laws taper as $z^2$ below $R$. Set the first gas edge above zero to leave this end open to radiation over a finite disk. The gas still obeys the boundary conditions of the [flow solver](radhydro.md).

[Nguyen & Thompson (2021), Sections 3.1 and 4.2](https://arxiv.org/pdf/2108.07343) discuss how the area affects galactic winds and infer separate area profiles for the two sides of M82. The radiation model here is an additional assumption. For axial distance, `omega` sets $A(R)/R^2$. A circular cone with this normalization has half-angle $\arctan\sqrt{\Omega/\pi}$. Even `omega=4*np.pi` describes a lobe when you select `tube`. Omit both options for spherical gas and light.

For gas supplied by a surrounding halo, choose between [steady accretion through the tube and a spherical inflow projected onto it](halo-accretion.md#choose-how-the-halo-feeds-a-lobe). The choice changes the wind-off evolution.

## Look through the lobe

An area law alone cannot specify a sightline. Supply an inclination and positions on the sky in cm. Positive $y$ follows the projected axis and $x$ runs across it. Measure inclination from the direction to the observer. Use `side=-1` to reflect the lobe through the origin.

```python
from rincewind.radhydro import CircularLobe, columns, intensity

view = CircularLobe(inclination_deg=80., side=1)
xy = pc*np.array([[0., 80.], [30., 80.]])
ds, mu = view.paths(wind.grid(end), xy)
v_los = mu*wind.profile(end)["velocity"]
neutral = columns(wind, end, xy, view=view)[:, 0]
light = intensity(wind, end, xy, view=view)
```

Both `ds` [cm] and `mu` have shape `(sightlines, cells)`. The gas moves along the axis. Positive `v_los` means recession. For an annulus on the sky, sample both $x=b\cos\phi$ and $y=b\sin\phi$. Average columns or emerging intensities with area weights $b\,db\,d\phi$. For a slit, sample $x,y$ inside the slit with weights $dx\,dy$. Apply the aperture **after** attenuation on each sightline.

The [projection](../rincewind/radhydro/projection.py) joins the two circular faces of each cell with a straight wall. It scales both radii together to match the cell volume. This is exact for cones and cylinders. On a curved wall the radius can jump between cells. Observer rays can cross empty gaps and re-enter the same lobe. No second lobe or obscuring galactic disk is added. An integral of the snapshot spectrum can differ from the escape during evolution, which uses a different angular approximation.

## Gas volumes and photon paths

For the gas, solve the [conservation laws in a stationary tube](geometry.md#what-changes-in-the-equations). The wall exerts the axial pressure force $\int P\,dA$ and does no work. Gas volume and its centroid use integrals of the supplied area. A [material face](radhydro.md#follow-the-edge-of-the-bubble) advances by the signed volume swept out. A bracketed Newton solve finds its new height. The ion inventory moves with the mass. A potential, if supplied, is a function of height.

The [radiation sweep](../rincewind/radhydro/tube.py) makes the following approximations.

1. Connect face circles with straight walls. At each angle $\theta$ to the axis, the projected areas of both ends and the wall determine where rays enter and leave. The isotropic background enters everywhere on the exterior. A ray that exits any surface is lost. No radiation comes back from the surrounding gas or another lobe.
2. Mark the source surface at $R$. For the directions reaching a given height, distinguish the rays that also pass through this disk. To resolve variations in illumination, mark additional heights in cm with `tube_faces`. The solver splits radiation cells at these heights without subdividing the gas. It groups rays by the first marked face they cross going up the lobe and uses the same groups in reverse. Rays in each group share a mean intensity.
3. To work out visibility even through a constriction, project the disks onto a common transverse plane. Their centers shift by $\Delta z\tan\theta$. Rays that see a mark lie in the intersection of **all** the disks between that mark and the current face. The projected area normal to the ray is the area of the intersection times $|\cos\theta|$.
4. In each cell, rays hitting both faces have length $\Delta z/|\cos\theta|$. All other rays share the mean length of chords with at least one end on the wall. Scale both lengths by the ratio of gas volume to straight-wall volume. Projected area times length then sums to the gas volume at every angle. Use the [exponential segment solution](radhydro.md#light-travel-time) for uniform absorption and isotropic emission. Each absorbed photon contributes $E_\gamma\cos\theta/c$ of axial momentum.

This is a stationary approximation. `light_travel` and the spherical `annuli` option are unavailable. The radiation within a group has no transverse structure. Errors in chord length can be important when a cell or wall is optically thick. Stellar emission is uniform per volume inside $R$, with no imposed beam. As in the spherical solver, `self_light=False` lets the wind cool without its photons acting back on the flow.

## Can pressure steer the flow?

An X-ray contour can curve more sharply than the gas could turn. As a check, let the outer radius be $a(z)=\sqrt{A(z)/\pi}$ and suppose each gas element travels at fixed $s/a$, where $s$ is its distance from the axis. Outside the injection region, take the density $\rho$ and axial velocity $u$ to be uniform across each disk. The transverse acceleration is then $(s/a)(a' D_t u + a''u^2)$, where $D_t u = \partial_t u + u\,\partial_z u$. With no transverse body force, the pressure required across the disk varies quadratically in $s$. Its minimum is

$$ P_{\min} = \overline P - \frac{\rho a}{4}\left|a' D_t u + a''u^2\right|. $$

If this is negative, scalar pressure cannot steer the assumed streamlines at the modeled mean pressure $\overline P$. Even for positive pressure, the transverse motion adds a fraction $a'^2/2$ to the axial kinetic energy. The solver and its observer model omit this motion. These checks apply on smooth intervals in a single stream. Transverse gravity, magnetic stresses, shocks and different streamline patterns change the test.

## Check the budgets

Rows 0 to 2 of `state.light_boundary` count photons escaping through the inner end, outer end and sides, respectively. Their sum is `state.photons[3]`. Each column is one energy group summed over radiation sources.

Multiply rows 3 and 4 by `wind.inputs.plasma.photon / 2.99792458e10` to read signed axial momentum in g cm/s per group. Row 3 records what escapes. Row 4 records what the beams transfer to matter, **including any passive screen**. The screen's share does not accelerate the gas. For photons at the group energy the weight in either row is simply the signed axial direction cosine. If scattering shifts the photon energy, the weight also includes its ratio to the group energy.

The incoming isotropic background and the isotropic sources each have zero net axial momentum. `wind.residuals(state)["light_momentum"]` checks the sum of the two signed impulses in each group. Check `"photons"` against all light entering and emitted into the modeled bands, and `"momentum"` and `"energy"` against the gas budgets. Closure alone says little about the accuracy of the illumination.

## Check the illumination

Refine three things independently.

- Increase `tube` to resolve the range of directions reaching each height. For a narrow lobe and six or more angles, the sweep concentrates rays near the axis to sample the stellar disk seen from the far end.
- Add `tube_faces` inside an extended source and around another bright or absorbing layer. Mark a throat if the gas grid misses its narrowest point. The marks stay at fixed heights even when gas faces move.
- Refine the gas near transitions in temperature, opacity or area. Place a gas face at the source edge for comparisons with fixed spherical shells.

The [transport tests](../tests/test_radhydro_tube.py) compare the light crossing 100 transparent cells with the [exact view factor between coaxial disks](https://www.thermalradiation.net/calc/sectionc/C-41.html). They also integrate the inverse-square field from a glowing cylinder one radius tall. At a receiving disk one radius beyond that source, the single mark at the surface overestimates the light by 27%. Eight evenly spaced marks reduce the error below 0.5% at 32 angles per hemisphere. Refining only the gas mesh leaves the transverse averaging error.

The effect can be much larger for wind light. In a transparent cylinder of constant radius, place a thin emitting layer five radii downstream of the mark. At an open end another twenty radii beyond the layer, the sweep gives 3.6 times the correct illumination. Marking the far edge of the layer reduces the error below 0.1% at 128 angles. A source moving through a fixed set of marks can therefore have a time-dependent error.

For a uniform conical source of height and base radius $R$ feeding a transparent cylinder, integrate the scalar flux $F$ over pairs of source and receiver points. Each source element of luminosity $dQ$ contributes $dQ/(4\pi d^2)$ at separation $d$. Average $F$ over a thin layer just below the open end. For cylinder lengths from $0.5R$ to $20R$, the largest overestimate was 28% with one mark, 4.5% with the three heights in the example and 0.96% with eight evenly spaced marks. This check used 64 angles and 32 source cells. These synthetic problems test specific geometries and optical depths. A swept, partly opaque layer needs its own resolution check.

## Where to mark wind emission

Use an earlier run to locate gas that illuminates a distant part of the wind. For emission from the evolving ions, calculate photons per second in each cell and band.

```python
from rincewind.radhydro import charge, tube

net = wind.inputs.plasma
p = wind.profile(end)
at = charge.interval(net.logT, p["temperature"])
rates = charge.spectrum(net, at, end.ions*net.weight*p["ne"][:, None])
extra = tube.emission_faces(wind.grid(end).edge, rates, R)
marks = np.r_[.5*R, .75*R, extra]
```

Give `tube_faces=marks` to a fresh run. To target specific energy bands or other emitters, supply their rates. With `count=1`, the helper marks the height enclosing 95% of the exterior light. By default it splits the emission into two regions, minimizing the rate-weighted variance of height within them, and marks each in the same way. A cell counts at its upper face. The outer boundary cannot add another ray family and is excluded.

This rule favors outward propagation from thin layers. It reduces the error in the thin-layer example above to less than 1% with 32 angles. For an extended source, try `quantiles=(.5, .95)` to mark both the median and the 95% height of each region. This gives up to four extra marks. For a moving source, sample several times and check that the marks span its trajectory. A faint source seen through much less opacity may need separate marks. Recheck the local field and ion fractions with the new heights.
