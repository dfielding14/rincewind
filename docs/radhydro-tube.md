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

## Launch from a disk

A sightline across a starburst can miss both pointed lobes. To give the hot gas a finite width at the midplane, wrap the outer area law in [`Disk`](../rincewind/radhydro/disk.py). Start the grid at $z=0$. Supply the mass, power and stellar photons for **one** lobe. Here $R$ is the height of the source. Its radius at the midplane is $a_0$.

$$
A(z) = \pi a_0^2 + [A(R)-\pi a_0^2]\,(z/R)^2, \qquad 0 \le z \le R.
$$

The wall has zero slope at the plane. Above $R$ the original area law is unchanged. Its slope can jump at $R$. Gas and stars are supplied uniformly per volume. Each lobe has source volume $R[2\pi a_0^2+A(R)]/3$. In this example $a_0=R$ and the inner and outer walls join smoothly, with $A(z)=\pi(R^2+z^2)$ throughout.

```python
import numpy as np
from examples.ionizing_cluster import cluster, pc, Myr
from rincewind.geometry import Flared
from rincewind.radhydro import Disk, CircularLobe

R = 50*pc
outer = Flared(R, R, omega=2*np.pi)
for shape in (outer, Disk(outer, R, mirror=False), Disk(outer, R)):
    wind = cluster(geometry=shape, tube=16, tube_faces=[.5*R, .75*R])
    end = wind.advance(wind.initial(1., 8000.), .1*Myr)
    ds, _ = CircularLobe(80.).paths(wind.grid(end), [[.9*R, 0.]])
    impulse = 0. if end.boundary is None else -end.boundary[0, 1]
    escaped = end.photons[3].sum()/end.photons[:2].sum()
    print(ds.sum()/pc, float(impulse), float(end.energy[2]), float(escaped))
```

| Source | Path through one lobe [pc] | Gas pressure impulse [g cm/s] | Light impulse on gas [g cm/s] | Fraction of photons escaping |
|---|---:|---:|---:|---:|
| Pointed | 0 | 0 | $6.04\times10^{39}$ | 0.484 |
| Disk, open to light | 22.5 | $4.95\times10^{42}$ | $3.67\times10^{39}$ | 0.341 |
| Disk, identical opposite lobe | 22.5 | $5.14\times10^{42}$ | $5.22\times10^{39}$ | 0.295 |

For both disk runs the **gas sees a symmetry plane**. Its pressure there supplies axial momentum. The first row of `end.boundary` records the signed outward fluxes integrated over time. Only column 1, momentum, can be nonzero there. The second row records the outer boundary. Incident clouds reflect, adding their impulse to `end.source[1]`. No ions or grains pass through the plane. The fixed and moving grids use the same partial source volumes. Supply a finite potential $\Phi(z)$ if needed. The singular spherical logarithmic potential and the accreting inner boundary are unsuitable here. Only the radiation hydrodynamics solver accepts `Disk`.

By default a **transparent midplane** connects identical lobes. Radiation from stars, cooling gas and scattering on the far side crosses into the modeled lobe. The sweep marks the plane and the same heights on both sides, keeping track of which disks each ray crosses. The exterior receives the sky background. Equal photon rates cross the plane in both directions, so neither crossing counts as escape. For two different lobes, evolving each with its own reflected twin approximates their illumination. Set `mirror=False` to let photons escape at the base and the sky enter there. Neither option simulates an absorbing galactic disk.

As an [accuracy check](../tests/test_radhydro_disk.py), let a transparent cylinder of unit radius glow uniformly from $z=-1$ to 1, with one photon per second emitted in each half. Direct integration gives 0.10792 photons/s across the disk at $z=2$. With 32 angles per hemisphere, marking only the source ends and the plane overestimates the rate by 7.9%. Marking each quarter of the source height on both sides reduces the error to 0.54%.

### Where does the thrust come from?

Set $\pi a_0^2=A(R)$ for a cylindrical source. Consider a steady adiabatic flow with uniform mass injection at rest, no external forces and a sonic point at $R$. The straight wall exerts no axial force. The thrust $A(P+\rho u^2)$ therefore equals the midplane pressure force $A P(0)$ throughout the source. With $x=z/R$, the mass flux is $x\dot M$ and the specific energy is $\dot E/\dot M$. These two constraints give

$$
u_*^2=\frac{2(\gamma-1)}{\gamma+1}\frac{\dot E}{\dot M},
\qquad \frac{u(z)}{u_*}=\frac{x}{1+\sqrt{1-x^2}},
\qquad A P(0)=(1+1/\gamma)\dot M u_* ,
$$

where $u_*=u(R)$. For a pointed source $A(0)=0$ and the wall supplies the thrust through $\int_0^R P\,dA$. Opening a disk shifts part of this force to the midplane. The two forces can balance the momentum flux without injecting any mass at the plane.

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

Two lobes can overlap on the sky, especially around a finite launch disk. Add their columns directly. For intensities, attenuate the far light through the near gas and count the sky only once. At $80^\circ$, side $+1$ is closer. Here both sides have the same state.

```python
near = intensity(wind, end, xy, view=CircularLobe(80., 1), transmission=True)
far = intensity(wind, end, xy, view=CircularLobe(80., -1))
T = near["transmission"]
stars = near["stars"] + T*far["stars"]
gas = near["wind"] + T*far["wind"]
sky = T*far["background"]
```

If scattering is enabled, combine the `"scattered"` terms the same way as `"wind"`. For an exactly edge-on view, a ray along the common cap belongs to both grids. Use only one lobe for that ray.

## Gas volumes and photon paths

For the gas, solve the [conservation laws in a stationary tube](geometry.md#what-changes-in-the-equations). The wall exerts the axial pressure force $\int P\,dA$ and does no work. Gas volume and its centroid use integrals of the supplied area. A [material face](radhydro.md#follow-the-edge-of-the-bubble) advances by the signed volume swept out. A bracketed Newton solve finds its new height. The ion inventory moves with the mass. A potential, if supplied, is a function of height.

The [radiation sweep](../rincewind/radhydro/tube.py) makes the following approximations.

1. Connect face circles with straight walls. At each angle $\theta$ to the axis, the projected areas of both ends and the wall determine where rays enter and leave. The isotropic background enters everywhere on the exterior. Rays that exit through the exterior are lost. A disk with an identical twin has an interior midplane.
2. Mark the source surface at $R$. For the directions reaching a given height, distinguish the rays that also pass through this disk. To resolve variations in illumination, mark additional heights in cm with `tube_faces`. The solver splits radiation cells at these heights without subdividing the gas. It groups rays by the first marked face they cross going up the lobe and uses the same groups in reverse. Rays in each group share a mean intensity.
3. To work out visibility even through a constriction, project the disks onto a common transverse plane. Their centers shift by $\Delta z\tan\theta$. Rays that see a mark lie in the intersection of **all** the disks between that mark and the current face. The projected area normal to the ray is the area of the intersection times $|\cos\theta|$.
4. In each cell, rays hitting both faces have length $\Delta z/|\cos\theta|$. All other rays share the mean length of chords with at least one end on the wall. Scale both lengths by the ratio of gas volume to straight-wall volume. Projected area times length then sums to the gas volume at every angle. Use the [exponential segment solution](radhydro.md#light-travel-time) for uniform absorption and isotropic emission. Each absorbed photon contributes $E_\gamma\cos\theta/c$ of axial momentum.

The radiation within a ray group has no transverse structure. Errors in chord length can be important when a cell or wall is optically thick. Stellar emission is uniform per volume inside $R$, with no imposed beam. As in the spherical solver, `self_light=False` lets the wind cool without its photons acting back on the flow. The `annuli` option is for spherical shells only.

## Light travel time

By default the light adjusts within each gas step. With a variable source, compare its duration with the light travel time to the gas of interest. For example, light takes 652 years to cross 200 pc along the axis. To follow a burst, set `light_travel=True` in NEI on a fixed grid. In the cluster example above, try `max_step=5*pc/2.99792458e10` for 5 pc cells. Supply source ages and photon rates to `Wind` as in the [restart test](../tests/test_lobe_delay.py). Neither a moving material face nor molecular chemistry supports this option in a lobe.

The lobe starts filled with the unattenuated sky. Each sweep advances one [photon count per segment](radhydro.md#light-travel-time). The solver keeps separate counts for through rays in each marked group, rays entering from the side and headed for a face, and rays headed out the side. With a twin, light reaching the plane enters the opposite lobe in the same step. The two sides must have identical histories. At fixed opacity and without scattering, integrate over a flash that starts and ends with empty paths. Absorption in each cell and escape at each boundary then agree with the integrated stationary calculation.

**A sharp pulse can arrive early.** A count carries no record of position along a segment. Consider light transmitted through a segment of length $\ell$ at fixed opacity and constant step $\Delta t$. Write $T=\ell/c$. The sweep holds back a fraction $\min(1,T/\Delta t)$. At each subsequent step it releases a fraction $\min(1,\Delta t/T)$ of the light still held. This gives a mean delay of $T$ and adds a variance of $T|\Delta t-T|$ to the pulse. Only $\Delta t=T$ shifts it exactly one step. The variances add along a chain of through rays. For photons born uniformly inside a segment of optical depth one, even the mean escape delay is biased low, $0.339T$ compared with $0.418T$ from direct integration.

In the [axial test](../tests/test_lobe_delay.py), a pulse born in the first of eight transparent cells has the correct mean delay of 7.5 cell crossing times. Halving or doubling the matched step sends some light to the far end before the earliest possible arrival.

How large can this error be? In an open cylinder of radius 50 pc, let the first 0.1 pc glow uniformly for 40.77 years. Mark its edge and place the far end another 100 pc away. Use constant absorption of $0.01\,{\rm pc}^{-1}$ and no sky. Direct integration gives 1.566% of the light reaching the far end with a mean arrival time of 375.82 years from turn-on. With 32 angles the sweep gives 1.567% and 375.85 years. Yet for $c\Delta t=\Delta z/2$, **25.5%, 11.0% and 3.4%** of the light reaching that end arrives before 326.16 years with 16, 64 and 256 equal downstream cells. For $c\Delta t=\Delta z$ none arrives early in this test.

Reduce the cell width and `max_step` together and check the early fraction as well as the mean delay. The gas and chemistry can force shorter steps than `max_step`. Unequal steps can shift even the mean delay of transmitted light. Resolve the absorption length, especially inside sources and where a bright initial sky meets opaque gas. Also refine angles and marked heights. The sides still use mean chords, and a curved wall changes the through lengths. The [snapshot spectrum](#look-through-the-lobe) omits travel time to the observer.

### Resolve a flash on the same gas grid

To store several photon counts along each chord in a fixed lobe, choose a target crossing time in seconds and a positive integer limit on the number of pieces. For the 5 pc cells in the cluster example, try

```python
step = 1.25*pc/2.99792458e10
wind = cluster(geometry=flared, tube=16, light_travel=True,
               max_step=step, light_grid=(step, 8))
```

Starting from each beam's inlet, the solver divides a chord into lengths $c\,\text{step}$ and a possible shorter remainder. If this takes more than eight pieces, it uses eight equal ones instead. All pieces share the cell's opacity and emission per volume. Their lengths stay fixed even when the actual time step changes. The gas grid, angular groups and mean chords are unchanged. In a standalone sweep, call `p = tube.subdivide(p, step, 8)` before `tube.isotropic(p, sky)`.

At fixed opacity and constant steps equal to the target, each full piece shifts transmitted light by exactly one step. The shorter remainder adds at most $\Delta t^2/4$ to the variance. Capping long chords and varying the step can each broaden the signal further. In the absorbing cylinder above with 16 downstream cells, set the target and step to $100\,{\rm pc}/(64c)$. With one count per chord, 29.3% of the light reaching the far end arrives early. With eight slots per chord, none arrives early. Alternating the step by ±5% around the same target brings the early fraction to 1.7%. **Check the pulse shape as you refine.** Reduce both times together and increase the cap so the paths of interest have enough pieces.

**Scattering can send light ahead of the front even if every piece matches the step.** Light scattered at one end of a gas cell is re-emitted throughout it. Heating and changes in opacity also affect the whole cell. Refine the gas grid wherever these processes matter.

Omit `light_grid` to keep one count per chord. The cap multiplies the memory for photon counts and the number of segment updates, including slots of zero length. The example adds an axis of length eight after the cell axis in both `state.stored` arrays. The [budget checks](#check-the-budgets) work with either layout. Keep the target and cap unchanged on restart.

### Periodic illumination at fixed opacity

Suppose the stars brighten and dim together every 3,000 years. How much of this variation reaches the far end, and when does it peak? Freeze a gas snapshot and use [`echo.harmonic`](../rincewind/radhydro/echo.py). It needs no time steps. Here the only absorber is neutral hydrogen and the sky and gas emission stay constant.

```python
import numpy as np
from examples.ionizing_cluster import cluster, pc
from rincewind.geometry import Flared
from rincewind.radhydro import echo

w = cluster(geometry=Flared(50*pc, 250*pc, omega=np.pi), tube=16)
state = w.initial(.001, 8000., ions=[1., 0.])
p, net = w.inputs.chords, w.inputs.plasma
k = (state.ions*net.weight) @ net.sigma / w.inputs.grid.volume[:, None]
k = k[p.source.parent]                           # opacity in each radiation cell
stars = .01*w.inputs.history[1][0, 2:]           # 1% of the launch rate in each band
q = p.source.stars[:, None]*stars
omega = 2*np.pi/(3000*31557600.)
steady, _, _ = echo.harmonic(p, k, q, 0., 0.)
light, incident, count = echo.harmonic(p, k, q, 0., omega)
H = light.boundary[1].sum()/steady.boundary[1].sum()
print(abs(H), -np.angle(H)/omega/31557600.)       # fraction retained, lag in years
```

On this grid, the variation at the far end is 99.7% as large as it would be with instantaneous transfer. Its peak lags by 718 years.

Use a nonnegative, real opacity $k$ [cm⁻¹]. Supply emission amplitudes $q$ [photons/s] by radiation cell and band, sky amplitudes [photons/cm²/s/sr] by band, and angular frequency $\omega$ [rad/s]. Add `p.source.fraction[:, None]*gas_rate[p.source.parent]` to `q` for a specified variation of gas emission in photons/s per gas cell and band. For fixed spherical shells, use `rays.Chords`, the shell rates and opacities directly, and `light.escaped` for escape. The delay across an empty central cavity is included.

Amplitudes may be complex. A variation $\mathrm{Re}(q e^{i\omega t})$ acquires a factor $e^{-i\omega s/c}$ over distance $s$. Replacing $k$ by $k+i\omega/c$ in the sweep integrates this delay exactly along each adopted chord, including for uniform emission within it. Absorption uses the real $k$. In each band, `(k*light.path).sum(0) + light.escaped + 1j*omega*count` equals `q.sum(0) + incident`. Here `count` is the amplitude of the photon inventory in flight.

The phase gives a lag only up to whole periods and becomes unreliable near zero signal. It can differ from the mean travel time of a flash. Refine the angular grid and marks to check the chord approximation. This diagnostic omits evolving opacity, scattering, the response of the emitters to the light, and further delay to the observer.

## Can pressure steer the flow?

An X-ray contour can curve more sharply than the gas could turn. As a check, let the outer radius be $a(z)=\sqrt{A(z)/\pi}$ and suppose each gas element travels at fixed $s/a$, where $s$ is its distance from the axis. Outside the injection region, take the density $\rho$ and axial velocity $u$ to be uniform across each disk. The transverse acceleration is then $(s/a)(a' D_t u + a''u^2)$, where $D_t u = \partial_t u + u\,\partial_z u$. With no transverse body force, the pressure required across the disk varies quadratically in $s$. Its minimum is

$$ P_{\min} = \overline P - \frac{\rho a}{4}\left|a' D_t u + a''u^2\right|. $$

If this is negative, scalar pressure cannot steer the assumed streamlines at the modeled mean pressure $\overline P$. Even for positive pressure, the transverse motion adds a fraction $a'^2/2$ to the axial kinetic energy. The solver and its observer model omit this motion. These checks apply on smooth intervals in a single stream. Transverse gravity, magnetic stresses, shocks and different streamline patterns change the test.

## Check the budgets

Rows 0 to 2 of `state.light_boundary` count photons escaping through the inner end, outer end and sides, respectively. Their sum is `state.photons[3]`. Each column is one energy group summed over radiation sources.

Multiply rows 3 and 4 by `wind.inputs.plasma.photon / 2.99792458e10` to read signed axial momentum in g cm/s per group. Row 3 records what escapes. Row 4 records what the beams transfer to matter, **including any passive screen**. The screen's share does not accelerate the gas. For photons at the group energy the weight in either row is simply the signed axial direction cosine. If scattering shifts the photon energy, the weight also includes its ratio to the group energy.

For an open lobe the isotropic background and the internal sources each supply zero net axial momentum. **With a twin**, the sky enters only through the sides and top, so row 3 subtracts its incident momentum from the escaping momentum. An additional row 5 records the signed outward impulse through the plane in the same units. It is negative because a photon going out toward the twin and one coming in from it both increase this lobe's axial momentum. The two lobes receive opposite impulses in galactic coordinates.

`wind.residuals(state)["light_momentum"]` checks the sum of the signed impulses in each group. Check `"photons"` against all light entering and emitted into the modeled bands, and `"momentum"` and `"energy"` against the gas budgets. Closure alone says little about the accuracy of the illumination.

With `light_travel=True`, the residuals include the change in light still inside the lobe. Checkpoints save `state.stored` as two arrays, inward and outward. Each has one entry per radiation cell, polar angle, path and energy group. The path count is `wind.inputs.chords.through.shape[-1] + 2`. From `rincewind.radhydro` import `tube`. Then `tube.inventory(state.stored)` sums the counts and `tube.momentum(wind.inputs.chords, state.stored)` weights them by the signed direction cosine. Multiply the latter by the group energy divided by $c$ to get momentum. With [dust scattering](dust-scattering.md), each array has twice as many columns. Use the first half for number and the second half for energy and momentum.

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
