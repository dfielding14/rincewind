[Manual](README.md) · [First calculation](getting-started.md)

# Choose a model for a wind

Start with the [spherical bubble](getting-started.md). Then ask what the extra physics is meant to explain. The **cold shell** is ordinary gas in the wind solver that has radiated energy. The **clouds** are a separate population with its own motion and mass supply. A run can contain both, either or neither. Turning on clouds does not convert the cold shell into clouds.

## One coupled calculation

```python
from rincewind.bubble import bubble
from rincewind.budgets import check_budgets
from rincewind.clouds import Clouds, Sizes
from rincewind.geometry import Flared
from rincewind.turbulence import Turbulence

sizes = Sizes(masses=[1.e-5, 1.e-4], weights=[.5, .5])
clouds = Clouds(mdot=.02, velocity=.3, mass=sizes, temperature=.5 * 10**-1.5)
run = bubble(sonic=.1, energy=50., speed=5., n=64, end=.5, frames=10,
             geometry=Flared(R=1., scale=1.5), turbulence=Turbulence(),
             clouds=clouds, moving_budgets=True)

print("Total cold mass by launch class", run["cold_classes"][-1, :, :, 0].sum(axis=1))
print("Peak sampled cloud volume fraction", run["cloud_filling"].max())
print("Largest moving budget error / injection", max(check_budgets(run).values()))
```

In [`bubble`](running.md#set-the-wind-relative-to-the-inflow), `sonic` sets $S=R_{\mathrm{sonic}}/R_\star$ for the cooling inflow through the tube. Power is in units of the inflow mass rate times the square of the circular speed. The hot injection rate follows from power and speed. `clouds.mdot` supplies additional cold mass per unit time in code units.

**Did the clouds gain mass?** The two `weights` split the cold supply equally. By $t=0.5$ we have injected $0.02\times0.5/2=0.005$ mass units in each class. The final masses on the grid are about 0.0100 and 0.0087. Both classes have gained mass from the diffuse gas. Check the [cloud budgets](outputs.md#account-for-cold-clouds) to separate exchange from losses through the boundaries.

## Which combinations work?

| Question | Use | Check |
| --- | --- | --- |
| How does collimation change the wind? | [Flow tube](geometry.md) with analytic or measured area | Inflow also depends on area. Compare `injection[2]` when holding absolute power fixed. |
| How much heat crosses the resolved shell? | [Turbulent transport](turbulence.md), `shell_cells` and [moving budgets](outputs.md#follow-moving-boundaries) | Turbulence replaces constant diffusivity. Test the driving scale, shock guard, spacing and timestep. |
| Can one cloud stir the gas around another? | [Eddy energy and length](cascade.md) with [cloud wakes](feedback.md) | Check where the kinetic power comes from. Independently vary the heat flux, the extent of the wake and the [direction of stirring](wake-stress.md). |
| Does shell formation depend on mesh motion? | [Follow the cooling gas](material-shell.md) or [fit two contacts](inner-contact.md) | For spherical gas with turbulence. Compare from launch and check heat at each edge separately. |
| How much cold gas survives? | [Cloud exchange](multiphase.md) and [launch classes](cloud-sizes.md) | Check filling, pressure balance, radiative losses and kinetic energy removed when clouds share a velocity. |
| What can I see from Earth? | [Absorption and emission](projections.md) | A tube gives intrinsic emission and absorption along a central ray. Off-axis viewing needs a three-dimensional shape. |
| How does photoionization change the wind itself? | [Coupled radiation hydrodynamics](radhydro.md) | Use cgs units and specify the source spectrum. Compare the [wind-off controls](halo-accretion.md) and runs with and without cooling radiation. |
| Can my radiating wind carry dust and clouds? | [Cloudy wind in cgs](radiating-clouds.md) | Use a sphere or an open circular lobe. Test the cloud filling, layer count, pressure adjustment time, grain sizes and cooling assumptions. |
| Can cooling gas ionize the inflow? | [Starlight and cooling radiation](radiation.md), [oxygen](radiation-oxygen.md) | Use a spherical, single-fluid wind with `face_budgets=True` to track accretion. Check the photon budget, cumulative heating and time between snapshots. |
| How much ionizing light escapes a cloudy wind? | [Cloud shielding](radiation-clouds.md) or [direct starlight along the tube axis](radiation-axis.md) | Choose fixed ion fractions or stationary hydrogen balance. A sphere gives total escape. A tube gives transmission along one ray from a central point source. |
| How much light returns to the aperture after absorption? | [Resonant scattering and fluorescence](radiation-lines.md) | Use a spherical wind with clouds. Specify the lower-state population and the aperture. |

The [archive tools](radiation.md) predict ionization and spectra on a given flow. In the [radiation hydrodynamics solver](radhydro.md), photons also change the cooling, pressure and momentum. It has its own source history and initial gas profile.

For clouds in the moving-mesh solver, consider where gas mixes. A pressure-confined cloud can exchange mass with the gas and radiate at its surface. The turbulent diffusivity models heat transport through the **resolved** gas. Decide which interfaces each model represents before using both in one calculation.

## Build up to a radiating wind

Use the [radiating wind checks](validation.md#test-a-radiating-wind)
to decide what to refine as you add each source of light or mass.

1. Start with the [cooling halo](halo-accretion.md) and leave the wind off. Compare equilibrium cooling with time-dependent ion populations. Add starlight and light from cooling gas separately. Record the inward mass flux and ion columns before launching the wind.
2. For a collimated outflow, [specify a lobe](radhydro-tube.md). If the source has a finite width at the midplane, try a [starburst disk](radhydro-tube.md#launch-from-a-disk). Enter the rates for one lobe. Compare the same projected regions of model and data.
3. Begin with the [cloud example](radiating-clouds.md) and the default Fielding & Bryan exchange law. Compare [growing tails](cloud-growth.md), [internal motions](cloud-internal.md) or [detached gas](stripped-gas.md) one change at a time. Check cloud filling, pressure adjustment and the kinetic energy lost when streams merge.
4. For radiation from cloud interfaces try [integrating the emitted spectrum](parcel-cooling.md#which-photons-does-the-layer-emit). Compare an equilibrium cooling path with a [reacting layer](parcel-cooling.md#returning-the-cooled-ions) that returns its newly formed ions to the cloud. Keep track of which photons leave the system and which heat another part of the wind.
5. With a network that includes metals, [add dust](dust.md). Check the grain inventory of each phase, the [light absorbed by grains](dust-infrared.md) and the [return of atoms to the gas](dust-evolution.md). Test [charging](grain-charge.md) and [molecule formation](molecular.md) where the gas is cold and shielded.

### Which options work together?

The [open-lobe test](../tests/test_coupled_lobe.py) starts with an inflow and adds enriched ejecta to the hot gas. Its clouds capture gas, erode grains and emit photons when highly charged oxygen encounters neutral hydrogen. The eddies mix heat and lose energy to the gas. This four-cell calculation uses synthetic atomic rates to check conservation and exact restart. For a physical prediction use measured rates and check spatial, angular and time resolution.

| Your choice in `radhydro.Medium` | What to vary or check |
|---|---|
| Independent cloud streams | Use [layers](cloud-skin.md) to resolve how far starlight penetrates. Try [charge exchange](interface-cx.md) with implicit ionization and a measured table of cross sections and photon yields. |
| Capture along a long wake | Try [`CloudTail(capsule=True)`](cloud-growth.md#how-much-of-a-stretched-tail-can-the-cloud-fill) to limit the length by the volume of newly acquired material. Check pressure changes and obstruction along the active surface. |
| `stripped=StrippedGas(...)` | Follow [moving mixtures](stripped-gas.md) and limit their supply by the stress at the cloud surface. Test the [number of birth speeds](birth-enthalpy.md) and the [period during which fresh gas enters each group](stripped-gas.md#keep-successive-generations-apart) independently. |
| [Cloud collisions](cloud-collisions.md) or [capture into velocity bins](selective-capture.md) | Use a sectional population. The selective model has one layer and can track [grain erosion during capture](grain-passage.md). Surface charge exchange requires independent streams. |
| `cascade_delay=True` | Compare [heating with a delay](cascade-delay.md) to heating at a single eddy scale. Keep the integral length fixed between runs. |
| `entropy_mixing=True` | [Transport enthalpy](entropy-mixing.md) by displacing gas adiabatically. Test whether heat still reaches the inflow ahead of the shock. |
| `cloud_advection="linear"` | [Sharpen the cloud front](radiating-clouds.md). Compare profiles at two resolutions before interpreting clouds far ahead of the peak. |
| `breakup=FamilyBreakup(...)` | Use [internal cloud motions to expose fragments](family-breakup.md) in separate streams. Vary the fraction of motion available for spreading. Check the kinetic energy lost when velocities are averaged. |
| Significant cloud volume | Use [displacement](displacement.md) with positive viscosity and isotropic pressure. Independent streams can [adjust their pressure gradually](cloud-compression.md). Sectional bins and detached gas require instantaneous balance. For [flux memory](porosity.md) also set `porosity_lag > 0`. Displacement excludes selective capture and entropy mixing. |
| `molecular=Molecular(...)` | Follow [H₂ in the wind](molecular-wind.md). Resolve the cloud skin and count the photons used for dissociation. [CO chemistry](carbon.md) is a separate calculation on gas trajectories. |
| `capture_nei=.04` | [Evolve charge states during capture](parcel-cooling.md#returning-the-cooled-ions). Use a growing tail with full slip heating. Compare to a separate run for molecular gas or surface charge exchange. |
| `shear_drive` | Use a thin atomic front with motions in both phases. Compare [support created by shear](shear-drive.md) with [support carried in by the wind](layer-entropy.md#use-in-a-wind). Try [`EntropyDrive(inventory=True)`](layer-budget.md) to limit the material required. Check [how long the layer takes to form](forming-layer.md). |

Each line counts a different part of the flow. For instance, charge exchange can generate an oxygen photon while the oxygen nucleus stays in the hot wind. Condensation can move that nucleus into a cloud. A larger line luminosity by itself does not measure a larger mass transfer. Check both `wind.transfers(state)` and `wind.residuals(state)`.

To calculate many optically thin lines from saved samples, keep the [temperatures and speeds of the emitting ions](emission-moments.md) together. A single mean temperature or velocity can give a good estimate of the total gas energy while misplacing nearly all the light in a line.

## Follow the moving mesh through the code

1. [`bubble`](../rincewind/bubble.py) sets the cooling inflow. [`simulate`](../rincewind/wind.py) assembles the mesh, injection and initial state and requests snapshots.
2. [`advance`](../rincewind/advance.py) moves cell faces and evolves the diffuse gas. In each snapshot, `q` contains density, velocity, pressure and wind mass fraction. `U` contains cell integrals of mass, momentum, energy including the potential and wind mass. Turbulent variables have their own output keys.
3. [`multiphase`](../rincewind/multiphase.py) couples the gas to the [cold streams](../rincewind/cold_flow.py). The five fields in `cold_U` are mass, radial momentum, energy (kinetic, potential and cloud enthalpy), wind mass and count. A single launch mass allows [fragmentation and coagulation](population.md). With `Sizes`, choose [fixed launch classes](cloud-sizes.md) or [bins in current mass and velocity](cloud-bins.md). Each class has its own velocity per cell and is saved separately in `cold_classes`.
4. [Check conservation](outputs.md#close-the-budgets), then compare resolutions. If a cold layer barely spans a few cells, do not interpret its mass or temperature as a resolved measurement. For a single-fluid wind with heat exchange disabled, the [entropy test](entropy.md) can constrain numerical mixing.
5. Give the wind physical units and construct an observable. [`Units`](../rincewind/observables.py) takes length in kpc, velocity in km/s and mass in solar masses. `units.to_radiation(X=.75, mu=.62)` passes the same scales to the radiation code. Compare with a measurement through the same aperture and in the same velocity bins.

## Three short investigations

- [Can a narrow outflow explain the Chandra temperature profile of M82?](m82.md) Change the area profile or the viewing angle in [the example](../examples/m82.py).
- [Can different clouds produce the same wind?](cloud-scale.md) Change the cloud size and two exchange coefficients together in [the example](../examples/cloud_scale.py). Predict the mass, column and line depth before running it.
- [How much cloud light falls inside an aperture?](balmer.md) Predict the Hβ spectrum while varying the supply of ionizing photons in [the example](../examples/balmer.py).
