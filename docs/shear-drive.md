[Thin cooling fronts](thin-front.md) · [Stress and power](shear-pressure.md) · [Ion fluxes](layer-reactions.md)

# Can stirring limit how fast a cloud grows?

A radiating surface can shed energy faster than it can transport momentum.
In a steady layer the incoming gas must lose the velocity it had along
the surface. The same motions that transport this momentum support the
gas against compression. Both effects change the supply of cooling gas.
`ShearDrive` tries this idea in a wind. **It is an experimental
closure.** Its parameters have no universal calibration.

Can the pressure profile in the layer be sustained locally?
[Carry wind eddies into the layer](layer-entropy.md#use-in-a-wind)
to test a different energy supply and account for their pressure work.

## Check two cloud surfaces

Start with hydrogen to see where the thin front approximation breaks down.
The whole example runs in cgs units.

~~~python
from rincewind import radhydro as rh
from rincewind.cascade import Cascade
from rincewind.clouds import Clouds
from rincewind.cloud_laws import CloudTail

clouds = Clouds(0., 0., 1.e28, 8.e11, f_cool=1., f_mix=1.,
                law=CloudTail(thin_front=1.))
gas = rh.Medium(clouds=clouds, implicit=True, slip_heat=1.,
                interface_light="path", skin_heat=.03,
                internal=rh.CloudTurbulence(1.e6, drag=0.),
                turbulence=Cascade(.1, 1.e17), layer_support=1.,
                shear_drive=rh.ShearDrive())
wind = rh.Wind([0., 1.e18, 2.e18], 1.e18, rh.hydrogen([13.6, 54.4, 500.]),
               medium=gas)
for T in (1.e4, 1.5e4):
    state = wind.initial(1., 1.e6, 5.e7, ions=[0., 1.], eddies=(3.e6, 1.e17),
                         clouds=rh.CloudSeed(1.e-25, temperature=T))
    p = rh.driven_layer(wind, state, cell=0, stream=0)
    print(T, p.checks)
~~~

| Cloud temperature | Time ratio | Depth / head radius | Fraction of cloud required | Time to supply the wind material |
|---:|---:|---:|---:|---:|
| 10,000 K | 1.004 | 0.487 | 0.817 | 730,000 yr |
| 15,000 K | 0.990 | 0.480 | 0.062 | 8,370 yr |

The cooler layer has enough room but needs nearly all the cloud mass.
If this surface appeared 10,000 years ago, only the warmer layer has
had time to assemble at the current rate. Reducing the inward flux makes
the layer thinner and reduces the required masses. The time to supply
the wind material at that flux stays the same. Compare to an actual
history of growth when the source is changing.

The wind step uses table integrals. `driven_layer` solves a boundary
value problem for one surface independently on the CPU. If the ordinary
layer has several solutions, use `branch=1` to continue the next one
to higher pressure. Check sensitivity with `refine=2, tol=1.e-6`.
Inspect the following entries of `p.checks`.

- `time_ratio` is the steady time divided by the estimate in the wind.
- `width_over_radius` and `cloud_fraction` should be small for a thin
  layer around an intact head. Sum `diffuse_fraction` and `volume_fraction`
  across the streams in the same cell. Fractions above one would require
  unavailable material or space. `fill_time` is in seconds.
- Check `correlation` against the chosen limit and `marker` against
  `p.tracer_min.max()`. A negative `dissipation_min` means that somewhere
  the motions require extra power. `power_deficit` integrates this demand
  as a fraction of incident power.
- `surface_rms` is the minimum rms fluctuation of gas enthalpy, relative
  to the cloud mean, if parcels alone carry the heat at its surface.
  Large values require a broad range of temperatures or other transport.

## Can the layer already be in the cloud?

Old cloud material may contain wind from earlier encounters. If we
assign some of it to a layer now, there must be energy as well as mass
to support the inferred structure. For the recovered layer,
`stored_energy` gives a lower bound in erg. It counts thermal and
random kinetic energy, ionization energy where evolved, and the
kinetic energy of shear about the layer's own mean velocity. With
total pressure $P$, volume $V$, binding energy per gram $I$, slip $w$
and velocity fraction $Y$, the bound is
$$
U=\frac{PV}{\gamma-1}+\int I\,dm+
\frac{w^2}{2}\int(Y-\bar Y)^2 dm .
$$
The mass weights are the uptake rate times `p.layer.mass`. A different
choice of rest frame can only increase the shear term. This estimate
omits normal flow. In `rh.driven_limits` only the first term is used,
with a lower bound on volume.

`cloud_energy_fraction` divides $U$ by the enthalpy of the whole
cloud stream in the radial cell, including random motions and ionization.
Sum this fraction over patches of one stream. A value above one rules
out fitting the layers entirely inside that cloud at its measured energy,
even if it can recover all its stored pressure work. Layers can also
occupy space and draw on energy from the surrounding wind. Delivery
of that energy takes time. During formation, light from the interface
can be different from its steady value.

## Could another solution form sooner?

Inside the loop above, try

~~~python
    minimum = rh.driven_limits(wind, state, cell=0)
    print(minimum["fill_time"]/3.15576e7)
~~~

Any such steady layer needs at least **28,100 yr** in the cooler case
and **6,370 yr** in the warmer one. This rules out the cooler surface
at 10,000 yr even if we missed a faster solution. The test assumes
no prior supply and steady uptake. With a history, compare the required
mass (time × current uptake) to the wind material still available.
[Follow the formation of the layer](forming-layer.md) to see how
it can radiate before it is steady.

The first six inventory checks above each have a [lower bound](layer-inventory.md).
They apply to the tabulated equilibrium cooling law. Use
`strength=(0., 1.)` to allow support to vary across the layer.
Increase `refine` or vary `pivot` to tighten a loose bound.
Small bounds alone do not establish that a steady layer can form.

## Where does the stirring power come from?

The [steady pressure model](shear-pressure.md) assumes a plane surface,
negligible normal kinetic energy and the same diffusivity for heat,
momentum and mass. Write $y=0$ at the cloud and $1$ in the wind. The
wind delivers tangential speed $w$, after any bow shock, and energy
$A=h_h-h_c+w^2/2$ per gram above the cloud boundary. The total enthalpy
$h=e+q$ includes the gas enthalpy $e$ and extra random enthalpy $q$.
Set

$$
q=g(1-y)(h-h_c),\qquad
s^2=s_0^2+q/c_p,\qquad
\rho=\frac{P}{\theta(e)+s^2}.
$$

Here $P$ is total pressure, $\theta=P_{\rm gas}/\rho$ and $c_p=5/2$
in units of $\theta$. The [common variance](thin-front.md) $s_0^2$
at the two edges sets part of the pressure. Its constant enthalpy
drops out of the steady layer equation. **Without shared support
the uptake rate is zero.**

Set $k=w^2/(2A)$, $B=s_0^2+h_c/c_p$, and $E=A/c_p$. Use

$$
g=\min\left(\text{strength},\frac{k}{1.5+k},\frac{s_0^2}{B}\right).
$$

The strength ceiling defaults to 0.25. The second bound leaves enough
shear power for dissipation where $0\le h'\le1.25A$ and $\theta$ increases
with $e$. Indeed, on this part of the layer the dissipation per unit $y$
is at least $(1-y)[2kA(1-g)-2.4g h']$. Check the rest of the profile
explicitly. The last bound keeps $s^2/(\theta+s^2)\ge g(1-y)$ when
the binding energy is nonnegative.

The wind sets aside a fraction $\beta$ (`skin_heat`) of the incident
heat paid by capture. Of this, a fraction $g$ drives cloud motions up
to the actual loss of tangential kinetic energy. This stirring is shared
by mass across cloud layers. The remainder goes into the outer layer
as heat. Diffuse eddy energy lost during capture is accounted for
separately and radiated. The constant surface variance is a pressure
match and carries no independent energy budget in the wind.

## What limits the mass flux?

Let $j$ denote uptake per exposed area. Equal directional variances
give $j|w|(1-y)/\rho\le\alpha s^2$. Set `correlation` to choose
$\alpha$ (default 0.15). The cloud also returns resident gas to
the layer. Use the donor blend fraction $f$ for the wind fraction at
the surface and $r=(1-f)/f$ for recycled grams per fresh gram. These
are trial **origins** of material within the layer, independent of the
tracer marking stellar ejecta. The local wind fraction is
$Z=f+(1-f)y$.

Energy conservation gives $0\le h-h_c\le Ay$ for a physical layer
with nonnegative loss. Thus $P/\rho\le B+Ey$. Put
$\eta=\max(g,s_0^2/(B+E))$. Then $s^2\ge\eta(1-y)P/\rho$.

| Limit | Sufficient cap |
|---|---|
| Shear stress | $j\lvert w\rvert\le\alpha\eta P$ |
| Transport of the wind label | $(j/P)^2\max(E,Br)\le\eta$ |
| Eddy travel within the layer | $4(j/P)^2(B+27E/256)\le\eta$ |
| Cloud gas crossing the surface in both directions | $(jB/P)^2(4+f)(1-f)\le f^2s_0^2$ |

Both drives also enforce the last limit at the cloud itself. Use the
actual surface density and rms normal speed in place of $P/B$ and
$s_0$. A shock can raise the adopted pressure and density of the
cooling layer far above those of the participating cloud gas. A quiet
surface can limit capture even if the interior is turbulent.

For the second row require $(j/\rho)^2(1-Z)/Z\le s^2$ everywhere.
For the third require $D/s$ to fit inside the layer, or
$2(j/\rho)(1-y)^2\le s$. The maximum of $y(1-y)^3$ is $27/256$.

To derive the last row, let wind material occupy a mass fraction
$f$ and cross inward once. Resident gas crosses at gross flux $jr$ in
each direction. Apply the inequality between the mean absolute speed
and rms speed separately to the two groups. Their combined mean
square speed is at least $(j/\rho_c)^2[1/f+4r^2/(1-f)]$. Subtract
the squared mean and use $\rho_c\ge P/B$. All these estimates are
upper limits on uptake. The [cloud growth law](cloud-growth.md)
can give a smaller flux.

## Can the surface radiate fast enough?

The [thin front integral](thin-front.md) puts the luminous gas
near $y=0$. There $dh\simeq de/(1-g)$. Use the extra variance
$g(e-h_c)/[(1-g)c_p]$ to compute the density and collisional
quenching of the lines. Form the running integral
$I(e)=\int_{h_c}^e\mathcal L\,de'/[(1-g)\rho_h]$ from the volumetric
loss $\mathcal L$ and the wind-edge density $\rho_h$. The first time
estimate is $\tau=A^2(1-\beta^2)/(2I(h_h))$.

This can fail when cooling is weak just above the cloud temperature.
Multiply the steady equation $h''=\tau\mathcal L/\rho_h-w^2$ by $h'$.
In the same approximation the solution stalls if
$(\beta A)^2+2\tau I(e)-2w^2(h-h_c)<0$. Increase $\tau$ just enough
to avoid stalling at any knot, using
$h-h_c\simeq\min(h_h-h_c,(e-h_c)/(1-g))$ on the first ascent. For
$\beta=0$ also test the slope at the cloud edge. This corrects
the **rate**. The thin estimate of the **spectrum** can still
be poor in a layer that nearly stalls.

The estimated depth is $j\tau/(2\rho_h)$. Limit it to `width` times
the surviving head radius. The default is 0.5. For this cap use
$P/(s_0^2+h_h/c_p)\le\rho_h$. The approximate $\tau$ can still miss
a thick layer. The wind step does not enforce the inventory or age tests.

## What can coexist?

Use one atomic `CloudTail` path with exponent 1 and supported pressure
in both phases. The resolved gas can evolve its ions, grains and photons
in spherical or varying-area geometry. Choose `interface_light=False`
to remove emitted light or `"path"` to transport its ionizing part.
The [equilibrium cooling path](thin-front.md) supplies a spectral
shape. Transferred atoms keep their charges and associated energy.
Actual energy released in the wind can differ from $A$.

To test whether turbulent motion could transport non-equilibrium ions,
use the separate [charge transport check](layer-reactions.md).
For an alternative that reacts and returns those ions during uptake,
use a [cooling parcel](parcel-cooling.md). The driven layer excludes
molecular donors, grain passage erosion, heating by captured eddies,
selective capture and detached streams. Compare with `shear_drive=None`.
Unless you explicitly enable this model it has no effect on cloud rates,
transport or radiation.

[Rate and pressure](../rincewind/radhydro/shear_drive.py) ·
[Cooling and emission](../rincewind/radhydro/capture.py) ·
[Tests](../tests/test_shear_drive.py)
