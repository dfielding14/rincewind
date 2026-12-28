[Stirring and growth](shear-drive.md) · [Minimum time for assembly](layer-inventory.md)

# Can a surface shine before wind material reaches the cloud?

Fresh wind can heat a cloud surface almost immediately. The first gas
to cool there can be gas from the cloud itself. Luminosity could then
overstate the delivery of newly captured wind to the cloud interior.

`forming_layer` is a time-dependent **diagnostic** for this situation.
It evolves a column of initially pure cloud material between a wind
and the rest of the cloud. Start from a single snapshot of a wind
using `ShearDrive`. The diagnostic never changes the wind.

## Try a young surface

Run the [two-surface example](shear-drive.md#check-two-cloud-surfaces)
and continue with its 15,000 K cloud. Assign just enough gas from
the cloud to match the mass of the steady layer.

~~~python
import numpy as np

gas, rates = rh.cloud_rates(wind, state)
G = float(rates.grow[0, 0])
fraction = G*p.layer.mass.sum()/float(gas.M[0, 0])
ages = 3.15576e7*np.array([100., 1000., 10000.])
frames = rh.forming_layer(wind, state, 0, ages,
                          fraction=fraction, time=p.layer.time)
for q in frames:
    print(q.rates["captured"]/G, q.light.sum()/(G*p.layer.available))
~~~

| Time exposed | Wind mass arriving at the cloud / incident rate | Radiated / incident power |
|---:|---:|---:|
| 100 yr | 0.045% | 80.3% |
| 1,000 yr | 15.3% | 97.9% |
| 10,000 yr | 89% | 99.9% |

The starting mass is 7.4% of the available cloud. Using the same
procedure for the 10,000 K cloud would take more than 100%. Choose
a smaller `fraction` in that case. The amount exposed is an input.
Try halving it. A thinner surface can deliver gas sooner and leave
more of the energy to heat the cloud.

Choose a nonnegative history relative to the nominal wind rate $G$
with `supply=lambda t: min(t/ages[0], 1.)`. Include any times when
the source jumps in `ages`. Omitting `time` uses the wind's estimate
of the cooling time to set the diffusivity. Neither the heat reaching
the cloud nor the mass of wind reaching it is prescribed. Even at
late times the cloud heat fraction can differ from `skin_heat`.
The default supply jumps from zero to $G$ and can initially demand
unrealistically fast mixing.

## Where did the wind go?

`rates` uses cgs units and `totals` integrates each rate over time.

| Key | Quantity at the boundary of the slab |
|---|---|
| `incoming` | Wind mass entering the slab |
| `captured` | Fresh wind delivered to the cloud interior |
| `momentum` | Tangential impulse delivered to the interior |
| `heat` | Power or energy delivered to the interior above the incoming cloud enthalpy |
| `light` | Power or energy radiated by the slab |
| `external` | Energy deposited outside the slab as the wind slows down |

For example, the difference between `q.totals["incoming"]` and
`q.totals["captured"]` equals `q.mass @ q.origin`, the wind mass
still within the layer. Check the same balance for momentum, using
`q.velocity`, and for energy, using `q.energy`. The wind enters at
relative speed $w$ carrying $A=h_h-h_c+w^2/2$ per gram. Include
light and external heating as losses when balancing energy. `q.light` gives individual
zone powers at `q.temperature` and `q.density`. This light would
replace the wind's interface emission in an observation.

## Equations

Use the column mass measured from the cloud divided by the nominal
flux per area $j$ as coordinate $m$. Set $y=v/w$, $z$ equal to the
new wind fraction and $H=e+ky^2$. Here $e=(h-h_c)/A$ includes
additional random motion and $k=w^2/(2A)$. Even for zero slip,
$y$ describes mixing with a perfectly absorbing cloud. Use the
[same pressure law](shear-drive.md) and equilibrium cooling table
as the steady model.

With supply multiplier $u$ and fixed time parameter $\tau$ the
inward flux for each $X=y,z,H$ is

$$
J_X=u X+K\partial_m X,\qquad
K=\tau(\rho/\rho_h)(1-y)^2.
$$

Evolve $\partial_t X=\partial_m J_X$. For $H$ subtract the rate
$\mathcal L/(\rho A)$, limited locally to keep $e\ge0$. This
excludes radiation paid by the initial cloud gas. Cooling of gas
already at the cloud enthalpy can radiate newly arriving power.

By default all three fluxes at the wind edge equal $u$. At the cloud set
$y=H=0$. Let $uj/f$ of local gas enter the interior and
$uj(1-f)/f$ of resident gas return each second per unit area,
where $f$ is the wind share of the [donor blend](cloud-growth.md).
Thus $J_z(0)=u z(0)/f$. Each gram of wind delivered is counted
once. The net mass entering the interior after subtracting the
return flow equals the wind supply. The slab keeps the same
mass while its physical thickness changes.

In a steady state with $u=1$, $J_y=J_z=1$ gives $z=f+(1-f)y$.
During assembly $z$ starts at zero and this relation need not
hold. The shared transport gives $H\le y\le z$. It also gives
a positive local rate $2kK(\partial_m y)^2$ of conversion from
tangential kinetic energy to $e$ and an additional
$uk(1-y)^2$ at the wind edge. Applying the transport separately
to $e$ without these terms would lose energy.

Check `entry_fraction`, the fraction of all incident slip energy
converted at the wind boundary. It can approach one when a fast
wind strikes initially slow, dense gas. Depositing this heat in
the cloud gas can dominate the resulting luminosity. Try `entry=0`
to send the entire boundary term to `external` or choose an
intermediate fraction to deposit here. No temperature or spectrum
is assigned to the rest. The incident impulse stays fixed.
The impulse reaching the cloud can change with the resulting
density and diffusivity.

## A bound independent of the cooling law

Call the fixed slab mass $M$, the mass of wind supplied so far $B$
and the mass of wind delivered to the interior $C$. Even infinitely
fast diffusion has a limit,

$$
C\le B-f M\left[1-\exp\big(-B/(f M)\big)\right].
$$

To see this, $0\le z\le1$ and both boundaries have
$\partial_m z\ge0$. Differentiating its transport equation shows
that this slope stays nonnegative everywhere for smooth positive
$K$, even if $K$ changes with time. Thus the face value $z(0)$
cannot exceed the mean $(B-C)/M$. Integrate
$dC/dB=z(0)/f\le(B-C)/(M f)$ from zero. The difference scheme
preserves this ordering. `checks["delivery_limit"]` integrates the
same inequality on its implicit time steps and converges to the
displayed value in grams. For very little wind, at most
$B^2/(2fM)$ can reach the interior in the continuum limit.

## What to check

- Separately double `cells` and halve `step`, the fractional step in age.
  `budget` measures relative error in the three integrated balances.
  `cooling_error` compares the time step's radiated power to the
  cooling law at its end, relative to nominal incident power,
  in zones above the floor. An earlier step may have skipped a
  narrow cooling peak even if this error is zero. Check the
  temperatures as well as the total light on refinement.
- Inspect `width` in cm. Compare `correlation` to the chosen
  stress limit and `origin` to 1. These estimate the required
  velocity and tracer covariances at zone centers. They can miss
  extreme boundary gradients. They do not test the power needed
  to sustain random motions.
- If `eddy_length` exceeds one, at least one zone requires $D/\sigma$
  greater than the full width. The local turbulent interpretation
  is then suspect. `floor_light` is power radiated by zones held
  at the cloud enthalpy, relative to the nominal input.
- The model assumes constant total pressure, unchanged donor
  properties, instant diffusive response and collisional ionization
  equilibrium. It neglects normal inertia and the back reaction
  of the cloud interior. The prescribed pressure support can
  demand power beyond that released by the shear. Compare with
  [evolving mixtures](stripped-gas.md) for a wind that transports
  both ions and grains out of the clouds.

[Time integration](../rincewind/_formation.py) · [Analytic tests](../tests/test_forming_layer.py) · [Wind example](../tests/test_shear_drive.py)
