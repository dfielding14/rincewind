[Manual](README.md) · [Cold clouds](multiphase.md)

# Do small and large clouds travel together?

At a given pressure, large clouds have less area per unit mass. They feel less drag per unit mass and can also accrete gas more slowly per unit mass. Even clouds launched together can reach different speeds. Use a separate cold stream for each **launch mass** to test this effect. The streams exchange mass, momentum and energy with the same hot gas.

## Run two streams

~~~python
from rincewind.clouds import Clouds, Sizes, rates
from rincewind.physics import Cooling
from rincewind.wind import simulate

sizes = Sizes(masses=[1.e-8, 1.e-6], weights=[.6, .4])
model = Clouds(mdot=.002, velocity=.3, mass=sizes, temperature=.0025)
run = simulate(rho0=.01, clouds=model, n=32, frames=2, end=.006)

C = run["cold_classes"][-1]    # class, cell, field
mass, momentum = C[..., 0].sum(1), C[..., 1].sum(1)
print("Mean velocity of each class", momentum/mass)
cooling = Cooling(*run["cooling"].T)
r = rates(run["q"][-1], C, model, cooling)
print("Net growth of each class", (r.grow-r.loss).sum(1))
~~~

Weights are nonnegative **mass fractions** summing to one. Class $i$ receives $w_i\dot M_c/m_i$ clouds per time. If you supply an initial cold profile, the same weights divide its mass. Every class starts with the specified speed and stellar wind fraction zero.

Try `Sizes.power_law(1.e-8, 1.e-5, bins=8, slope=-2.)` for an injected number distribution $dN/dm\propto m^{-2}$. Each logarithmic bin uses the mean individual mass in that bin and its fraction of the total mass. This preserves both count and mass in every bin. Compare several bin counts to check convergence of area and exchange rates. Classes retain their launch labels even if their current masses cross.

## Prescribe a launch speed distribution

`Sizes(..., velocities=[v1, v2, ...])` overrides `Clouds.velocity` for injection. Supply one finite nonnegative speed per class, in code units for `simulate` or cm/s for [cgs transport](cold-grid.md). Omit `velocities` for the common launch speed. An initial `cold_profile` still supplies its own velocity.

~~~python
sizes = Sizes([1.e-6, 1.e-6], [.5, .5], velocities=[.2, .6])
model = Clouds(mdot=.002, velocity=.4, mass=sizes, temperature=.0025)
~~~

The two streams have the same mass and share an annulus. Their momentum and kinetic energy rates are $\dot M_c\sum_i w_i v_i$ and $\tfrac12\dot M_c\sum_i w_i v_i^2$. Here the kinetic power is $0.10\dot M_c$. A single stream at the mean speed $0.4$ supplies $0.08\dot M_c$. The launch budget also includes enthalpy and the local gravitational potential. Changing the velocity spread at fixed mean changes the power.

The archive records class speeds as `cloud_velocities`. For a line profile, use the **evolved** class velocities from `cold_classes` and weight each contribution by its emissivity or opacity after projection. A spectrum built from total shell momentum divided by total shell mass loses the spread of the streams. The [tests](../tests/test_launch_velocities.py) measure the surviving velocity variance for a ballistic two-speed flow. See [velocity bins](velocity-bins.md) for a population with mergers or breakup.

## Separate clouds by launch radius

Accelerated clouds can share a shell with newly injected, slower clouds. To keep their velocities separate, split the launch annulus into several classes of the **same** individual mass. Weight adjacent intervals by their volumes to preserve the original injection per unit volume, including in partly covered cells.

~~~python
import numpy as np
from rincewind.clouds import Clouds, Sizes
from rincewind.radial import volumes

edges = np.linspace(1., 4/3, 9)                  # in units of rsrc
annuli = np.column_stack((edges[:-1], edges[1:]))
V = volumes(edges)                               # spherical volume ratios
sizes = Sizes([1.e-6]*len(V), V/V.sum(), annuli=annuli)
model = Clouds(mdot=.002, velocity=.3, mass=sizes, temperature=.0025)
~~~

For a flow tube, compute `V = volumes(rsrc*edges, geometry)` with the same source radius and tube as the simulation. Keep `annuli` in units of `rsrc`. Each pair must lie within `launch_inner` and `launch_outer`. Pairs may overlap, for example to inject several masses in each interval.

These intervals constrain only injection. Clouds move freely between shells, and an initial cold profile still uses the class weights everywhere. The archive stores the pairs in `cloud_annuli`. Compare profiles and `cold_merged` as you increase both the class count and the mesh resolution. Clouds born at different times within one interval still share one velocity per shell.

## Two different single-size controls

Keep total cold mass and initial speed fixed. To match **count**, use the number-weighted mean individual mass, `sizes.mean`. To match **projected area**, use

$$
m_A=\left(\sum_i w_i m_i^{-1/3}\right)^{-3}.
$$

Area per unit mass scales as $m^{-1/3}$ for spheres of common density. With the default [FB22 law](multiphase.md#when-do-clouds-grow), the area control gives the same initial ram force and stripping. It gives an upper bound on gross condensation. The condensation per area scales as $\min(\sqrt{\xi},\xi^{1/4})$, a concave function of radius at fixed gas state and slip. The control radius is the area-weighted mean radius. The inequality follows by averaging. **After the speeds diverge, equal area no longer guarantees equal drag or stripping.**

For example, split the mass equally between radii $0.55 R_A$ and $5.5 R_A$. At $\xi(R_A)=1.25$ and equal growth and stripping area factors, the initial condensation-to-stripping ratio drops from 1.057 for one size to 0.901 for the pair. The initial sign of net growth reverses.

## Read the result

- `cold_classes` has shape `(frame, class, cell, 5)`. Its five fields are mass, momentum, energy, wind mass and count. Divide mass by count in occupied cells to get the current individual mass. Each stream has its own velocity and is removed when this mass falls to `destroy_fraction` times its own launch mass.
- `cold_U` is the sum over classes. It retains their full kinetic energy. At fixed radius, replacing all speeds $u_i$ by their mass-weighted mean $\bar u$ would discard $\sum_i M_i(u_i-\bar u)^2/2$. For a radial kinetic flux use the third velocity moment of the streams. Keep only positive velocities for an outward flux.
- `cloud_masses` and `cloud_weights` record the launch spectrum. `cloud_mass` is its number-weighted mean. `Clouds.from_run(run)` restores the model. `model.classes()` returns one scalar-mass model per stream. A custom law receives the individual launch mass and injection rate of that class.
- `cloud_filling` and all integrated budgets include every class. The reported `cold_merged` is kinetic energy lost in averaging streams **within** each class. No averaging occurs between classes during transport.

The [spectral projections](projections.md) use each class separately. Column densities add over classes. For Poisson clouds sum the effective optical depths on each ray before exponentiating, averaging over the source or applying an instrument response. Summing flux decrements or using the radius from total mass and count can bias a partially saturated line.

## How the shared gas responds

[Transport](../rincewind/cold_flow.py) acts on each class separately. For [exchange](../rincewind/multiphase.py), predict the shared hot state using the sum of all reactions. Evaluate the midpoint condensation $G_i$, stripping $L_i$ and drag impulse $D_i$ for each class. Here $G_i$ and $L_i$ are masses transferred over the substep. For pure condensation the [temperature limit](cloud-events.md) applies to $\sum_i G_i$, with the available donor mass divided in proportion to the requests.

All classes use the same hot donor velocity $v_{h*}$. To see how to find it, write $\Delta M_i=G_i-L_i$ and $\Delta p_i=G_i v_{h*}-L_i v_{i*}+D_i$. The [kinetic energy identity](multiphase.md#transport-and-budget-checks) gives $v_*=v+(\Delta p-v\Delta M)/a$ for any phase, where $a=M'+\sqrt{MM'}$ and $M'$ is the new mass. Substitute the cold donor velocity into the impulse and use the opposite total impulse on the hot gas. With $b_i=1/(1+L_i/a_i)$, the result is

$$
v_{h*}=v_h-\frac{\sum_i b_i[L_i(1-\Delta M_i/a_i)(v_h-v_i)+D_i]}{a_h+\sum_i b_iG_i},
\qquad
v_{i*}=v_i+\frac{G_i(v_{h*}-v_i)+D_i}{a_i+L_i}.
$$

The same calculation with wind fractions and zero drag gives the wind mass transfers. The cost is linear in the number of classes and the result is independent of their order. [Tests](../tests/test_cloud_sizes.py) cover opposite slips, identical sizes, temperature limits, dissolution and second-order time convergence of smooth exchange.

## Limits

The examples use `population="fixed"`, so there are no collisions, breakup or transfers between classes. Use [bins in current mass and velocity](cloud-bins.md) to model these processes. Each cell still averages clouds of the same class injected at different times. The smallest clouds can set the time step for the entire grid. Check convergence in radial resolution as well as class count. Check that the filling fraction stays small and that cloud sound crossing times are short enough for pressure balance. In a broad spectrum a large cloud might sweep through many small ones even at small filling fraction. The geometric encounter rate with class $j$ is $(N_j/V)\pi(R_i+R_j)^2|v_i-v_j|$ for uncorrelated positions and purely radial speeds.
