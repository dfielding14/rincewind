[Manual](README.md) · [Wind solver](radhydro.md) · [Run the example](../examples/radiating_clouds.py)

# Evolve a cloudy, radiating wind

How much cloud material survives a crossing of the source region? A fast wind can accelerate clouds, heat them with starlight, and lose energy as gas mixes onto their surfaces. Each process has its own budget.

Use the [stripped gas model](stripped-gas.md) if the material leaving a cloud
needs its own velocity, radiation field and chemical history.

On `physics/integrated` run `python examples/radiating_clouds.py`. This short calculation needs no external data. It injects one solar mass of clouds in 20,000 years into one expanding lobe. The two layers of each cloud have their own temperatures and hydrogen populations. The diffuse gas supplies their confining pressure. The source gives 10% of its mechanical power to isotropic turbulence.

| Shells | Cloud mass, Fielding & Bryan | Cloud mass, mixing parcel | Photons escaping, mixing parcel |
| ---: | ---: | ---: | ---: |
| 24 | 0.6388 | 0.6471 | 99.502% |
| 48 | 0.6280 | 0.6380 | 99.496% |
| 96 | 0.6251 | 0.6369 | 99.491% |
| 192 | 0.6240 | 0.6368 | 99.487% |

Masses are in solar masses. They include the photoionized skins. The change on the first grid doubling is as large as the change on switching laws. On the last doubling both masses change by less than 0.2%, while the two laws differ by 2%. Now try doubling the number of cloud layers. Does the difference persist?

## Add one process at a time

`Wind` alone evolves diffuse gas and ions. Add `medium=Medium(...)` to follow additional material. All inputs to this solver use cgs units.

| What to change | Choice |
| --- | --- |
| Inflow | `reservoir=flow` and `wind.initial_flow(flow)` start a [transonic cooling flow](halo-accretion.md). Compute `flow` for the chosen area or project an existing spherical atmosphere into the lobe. |
| Area and light paths | Omit `geometry` for spheres. In a [tube](radhydro-tube.md) supply `geometry` and `tube`. Source rates are the totals for **one lobe**. The lateral boundary lets light escape. |
| Clouds | `Medium(clouds=Clouds(...))` uses [Fielding & Bryan (2022)](https://doi.org/10.3847/1538-4357/ac2f41). [Sizes](cloud-sizes.md) sets a mass, weight and optional speed for each class. See [exchange laws](cloud-laws.md) and [writing your own](cloud-api.md). |
| Initial and injected material | `wind.initial(..., clouds=CloudSeed(density, velocity, temperature))` seeds an existing population. `Wind(age=times, cloud_scale=factors, ...)` multiplies `clouds.mdot` by an interpolated factor. The time knots are in seconds. |
| Turbulence | `turbulence=Cascade(...)` evolves [eddy energy and length](cascade.md). The coefficient `mixing` controls heat transfer across radial shell faces. `wake=Wake(...)` lets clouds [stir the diffuse gas](feedback.md). |
| Grain growth and erosion | Build `dust.mixture(net, sizes=8, mixing=True)` with a metal network. Pass the result as `dust` in `Medium`. The initial depletion factors `ambient_dust`, `wind_dust` and `cloud_dust` default to 0, 0 and 1. |
| Scattering | `scattering=True` includes [transport scattering by dust](dust-scattering.md) and tracks the work of the force on each phase. |
| Charge and heat | `mode="nei"` follows charge in time. `Medium(implicit=True)` solves for heat, charges and the radiation field at the end of each chemistry step. Use `Wind(change=.05)` to check the default `.1`. |
| Stopping ions | [An ion beam](beam.md) couples surface encounters to momentum and heat, with optional exchange between cloud layers. Use `beam=Beam()` with an `InterfaceCX` table. |
| Returning oxygen | [Interface charge exchange](interface-cx.md) follows diffuse O through finite neutral surface columns. Supply `interface_cx=InterfaceCX(...)` with H-donor cross sections and cascade yields. |

**Check the units of cloud temperature.** `Clouds.temperature` is $P/\rho$ in erg/g at injection. For gas fractions $x$ this equals `K_B*T*(x @ (net.weight + net.electrons))`. Use `Medium(cloud_ions=...)` to change the initially neutral stage distribution. `CloudSeed.temperature`, `Medium.cloud_floor` and the temperatures in `wind.phases` are in kelvin. `CloudSeed.density` is stream mass divided by shell volume.

## How far have the clouds traveled?

A newly launched stream can spread numerically far ahead of its leading clouds. A faint tail can dominate a distant sightline. To sharpen the front, use `Medium(clouds=cold, cloud_advection="linear")`. The default `"upwind"` assumes uniform mass per volume in each cell. Use the default with [volume displacement](displacement.md), which needs matching cloud and diffuse energy fluxes.

For dilute streams, mass per radial length $q=A\rho_{\rm stream}$ obeys $\partial_t q+\partial_r(v q)=0$ between sources. The linear option reconstructs $q$ from $M/\Delta r$ for each stream. It limits the centered slope so each face value lies between neighboring cell averages. The outgoing mass is the face value times the distance traveled relative to the face. This preserves a steady stream of constant $q$ and $v$ through a varying area, even on a moving grid. Exact remapping of stationary uniform **volume** density in a varying area is a property of the default method.

At each [Runge–Kutta stage](https://www.math.umd.edu/~tadmor/pub/linear-stability/Gottlieb-Shu-Tadmor.SIREV-01.pdf), the two face values sum to $2q$. Assigning each value to its adjacent half of the cell accounts for the full mass. If a face sweeps more than half a cell width, the excess distance draws from the other half. Overlapping sweeps trigger a retry. The wall at the origin reflects an incoming stream even if the spherical face area vanishes. All layers, species, grains and moments travel with the same fraction of the donor. Velocity and composition gradients still mix at first order.

In a [contracting tube test](../tests/test_cloud_advection.py) with 96 cells and constant acceleration, the fraction of a uniform packet in cells wholly ahead of its exact leading edge falls from 17.1% to 5.7%. The integrated absolute mass error for a smooth Gaussian falls from 45.3% to 5.2%. Neither method enforces a strict arrival time. Compare cloud counts, `stream_loss` and the signal in the aperture of interest as you refine the radial mesh.

## Find the cloud skins

```python
from examples.radiating_clouds import cluster, Msun
wind, state = cluster()
phase = wind.phases(state)
active = phase["mass"][:, 1] > 0.
print("Inner and outer temperatures [K]")
print(phase["temperature"][active, 1:])
steps = wind.transfers(state)
print("Accreted and stripped mass [solar masses]")
print(steps["growth"]/Msun, steps["shedding"]/Msun)
```

By default the cloud shares incoming material and supplies stripped gas across all layers. With `layers=4, exchange_depth=.1` the [outer tenth by mass](cloud-skin.md) takes part instead. Hold that depth fixed when varying the layer count.

`phase["mass"]` has axes `[shell, phase]`. Phase zero is the diffuse gas. Each stream adds its layers in order from center to surface. Mask empty phases before averaging. `layers=2` puts 3/4 of the mass in the core. For a chosen partition supply a tuple of positive weights. `phase["cloud_radius"]` and `phase["interface_area"]` have axes `[stream, shell]`. Wrinkling increases the mixing area. Radiation and ram drag see the geometric cross section.

`wind.profile(state)` returns diffuse gas properties. The Euler flux uses total pressure. `pressure` excludes turbulent pressure, and `temperature` uses gas particles after depletion. `wind.phases(state)["flux"]` gives the scalar group flux in each phase. For background sightlines `radhydro.columns(..., by_phase=True)` returns `[sightline, phase, ion]`. Columns are ensemble means. The transmitted intensity also depends on how many optically thick clouds cover an individual sightline.

With per-ion emission tables, `state.medium.interface` gives the prompt photon rate by shell and band, averaged over the last accepted step. `radhydro.intensity` includes it in the wind spectrum even with `self_light=False`. In that case the evolution omits wind photons from both the radiation field and `state.photons`. Set `Medium(interface_light=False)` to omit the prompt spectrum from the evolution and sightlines. Both switches leave the bolometric interface loss in the gas energy budget.

The default estimates this spectrum at one mixed temperature. Set `interface_light="path"` with `CloudTail` or a `MixingParcel` cooling path to [integrate the band yields](parcel-cooling.md#which-photons-does-the-layer-emit) across the temperatures visited before capture or escape.

For a complete wind using non-equilibrium ions during capture, see [returning the cooled ions](parcel-cooling.md#returning-the-cooled-ions). That option also changes the time to capture, the charges entering the cloud and the radiated energy.

The optional [oxygen capture spectrum](interface-cx.md) has a separate budget. `interface_light` controls mixing emission only. `self_light` controls feedback from both sources.

## Close the budgets

By default, the diffuse energy includes gravitational potential, kinetic energy, thermal energy and stored eddy energy. A cloud stream carries potential and bulk kinetic energy plus **enthalpy**. Binding energy is tallied from the ions separately. This approximation assumes a dilute ensemble in instantaneous pressure balance. Check the maximum filling and the ratio of cloud sound-crossing time to the time over which pressure changes.

- If clouds cannot maintain pressure balance, [follow their volume and surface speed](cloud-response.md).
- If clouds occupy an appreciable fraction of each cell, [displace the diffuse gas](displacement.md). This option requires a positive effective viscosity.

For independent streams with isotropic pressure, you can combine both options to [let expanding clouds compress the wind](cloud-compression.md). At high filling or during rapid expansion, check whether clouds could still remain separate spheres.

Use `wind.phases(state)["filling"]` for cloud volume divided by shell volume. The dilute model assigns the whole shell to diffuse gas, so this fraction must stay much smaller than one. `state.medium.peak_filling` tracks the largest fraction so far, including just before and after radiation updates. Within $10^{-8}$ of unity, further evolution raises `radhydro.AdvanceError`. Inspect or save its `state` and check earlier snapshots to see where the dilute assumption failed. Smaller timesteps cannot restore the missing volume.

- `wind.residuals(state)` returns signed mass, tracer, momentum, energy, eddy energy and photon residuals. Normalize each by its supply. The residuals account for changes in binding energy, reabsorption, and energy added at a temperature floor.
- `wind.transfers(state)` gives cumulative quantities. `mixing_loss` includes `partial_loss` from parcels radiating before they escape. `infrared` is the energy leaving as dust emission. `cloud_floor` measures floor heating in clouds. `cloud_out` in `state.medium` holds material exported from the domain.
- Report `stream_loss`, `projection_loss`, `gravity_error` and `eddy_limited` even if the residuals are small. Projecting several velocities onto a single stream or a fixed velocity grid can remove kinetic energy. These corrections can matter physically.

`Medium(cloud_trace=1.e-8)` relaxes the chemistry tolerance in streams below this fraction of the local diffuse mass. Every layer in a stream has the same weight. All streams still carry their mass, heat and material. Increase accuracy by decreasing the threshold. Zero, the default, enforces the tolerance in every populated stream. For a small ion column or faint line, check against zero.

Compare across shell count, cloud layers, angular rays, time steps and grain bins. Vary just one at a time. Photon conservation can be excellent even when a cooling region occupies a single shell. In a tube, repeat with extra rays tangent to bright regions. Use `wind.save(state, path)` and `wind.resume(path)` for an exact restart with the same code and input tables.

For a closer look at the material moving between phases, [follow a mixed parcel](parcel-cooling.md). [Cold fine-structure emission](cold-lines.md) can be sensitive to collisional de-excitation, shielding and the supply of electrons. The [H₂ bounds](h2-bounds.md) flag circumstances where an atomic network may be inadequate.

To let molecules alter the evolving pressure, light and chemistry, use the
[molecular wind model](molecular-wind.md).

## Could these clouds maintain pressure balance?

```python
from rincewind.radhydro import cloud_checks

checks = cloud_checks(wind, state)
suspect = ((checks["virial_ratio"] < 1) |
           (abs(checks["adiabatic_motion"]) > 1))
print("Check these stream and shell indices", np.argwhere(suspect))
```

Set `previous=earlier_state` to include changes in pressure and cloud radius at fixed position. Without it the estimate assumes a steady flow. Use snapshots close enough in time to resolve the pressure change. Empty clouds have undefined ratios. Motions compare the required speed of a cloud surface to its mean radial sound speed. The crossing time adds the acoustic travel times through the layers. A large adiabatic speed warns that a single pressure throughout the cloud may be a poor approximation. Net heat can oppose or enhance the motion. Supply `net_heat` in erg/s per stream and shell to include it at fixed mass. The inferred speed also reflects changes in the cloud population.

The thermal virial ratio is $3 P V/|W|$ for **one** cloud, where $W$ is the gravitational energy of its concentric layers. For uniform density this gives $5(P/\rho)a/(Gm)$ for radius $a$ and mass $m$. The calculation omits surface pressure, magnetic stresses and internal turbulence. A ratio near or below unity flags a regime where ignoring self-gravity is hard to justify. Compare `freefall_time` and `sound_time`, both in seconds, to the wind age.

## Inject warm gas into cold clouds

On a fixed grid, try `Medium(clouds=clouds, implicit=True, source_fraction=0.01)`
when a layer has cooled far below its injection temperature. The default of
zero retains the full launch enthalpy in the transport step.

Suppose a layer contains mass $M$ and has specific enthalpy $h$. A warmer
source adds mass $\Delta M$ at $h_s>h$. If $\Delta M<M$, advect the
new mass with enthalpy $h\,\Delta M$ and put $(h_s-h)\Delta M$ into
the implicit energy equation of that layer. Injection still supplies its
full energy, momentum and composition. This allows radiative cooling to
balance steady heating without forcing a large intermediate temperature
excursion during grain reactions and mixing. New layers and cooler sources
receive their full enthalpy during transport. A destroyed cloud gives its
reserved heat to the diffuse gas along with its remaining mass. In a
[sectional population](cloud-collisions.md), reserved heat follows the
material in each layer through both population steps.

While reserving heat, limit $\Delta M/M$ to `source_fraction`. Timestep
checks still apply to thermal and ionic changes. Reduce both `source_fraction`
and the wind's `change` in a convergence test. Check the cost of the
temperature floor, ion abundances, grain growth and the timing of rapid
cooling transitions. This first-order treatment deposits the excess energy
in the original cell after advection and mass exchange. Use it only if the
launching stream and layer remain there over the step. Smaller steps
can be needed in a moving front or in a thin illuminated skin.
