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
print("Peak cloud volume fraction", run["cloud_filling"].max())
print("Largest moving budget error / injection", max(check_budgets(run).values()))
```

In `bubble`, $S$ selects a cooling inflow through the tube. Power is in units of the inflow mass rate times the square of the circular speed. The hot injection rate follows from power and speed. `clouds.mdot` supplies additional cold mass per unit time. The two `weights` divide that mass between the launch classes. These choices are illustrative.

## Which combinations work?

| Question | Use | Check |
| --- | --- | --- |
| How does collimation change the wind? | [Flow tube](geometry.md) with analytic or measured area | Inflow also depends on area. Compare `injection[2]` when holding absolute power fixed. |
| How much heat crosses the resolved shell? | [Turbulent transport](turbulence.md), `shell_cells` and [moving budgets](outputs.md#follow-moving-boundaries) | Turbulence replaces constant diffusivity. Test the driving scale, shock guard, spacing and timestep. |
| How much cold gas survives? | [Cloud exchange](multiphase.md) and [launch classes](cloud-sizes.md) | Check filling, pressure balance, radiative losses and kinetic energy removed when clouds share a velocity. |
| What can I see from Earth? | [Absorption and emission](projections.md) | For a tube, only the intrinsic emission and a central absorption ray are defined. Off-axis viewing needs a three-dimensional shape. |
| Can cooling gas ionize the inflow? | [Starlight and cooling radiation](radiation.md), [oxygen](radiation-oxygen.md) | Reprocess a spherical wind. Check the photon budget, cumulative heating and time between snapshots. |
| How much light escapes a cloudy wind? | [Cloud shielding](radiation-clouds.md) and [line scattering](radiation-lines.md) | Both require a sphere. Cloud ionization may be fixed or in hydrogen equilibrium. Line scattering requires the lower-state population and a choice of aperture. |

The photons change the predicted ionization and spectra. They do not change the pressure or the cooling of the calculated wind. A pressure-confined cloud can exchange mass with the gas and radiate at its surface. The turbulent diffusivity models heat transport through the **resolved** gas. Decide which interfaces each model represents before using both in one calculation.

## Follow the state through the code

1. [`bubble`](../rincewind/bubble.py) sets the cooling inflow. [`simulate`](../rincewind/wind.py) assembles the mesh, injection and initial state and requests snapshots.
2. [`advance`](../rincewind/advance.py) moves cell faces and evolves the diffuse gas. In each snapshot, `q` contains density, velocity, pressure and wind mass fraction. `U` contains cell integrals of mass, momentum, energy including the potential and wind mass. Turbulent variables have their own output keys.
3. [`multiphase`](../rincewind/multiphase.py) couples the gas to the [cold streams](../rincewind/cold_flow.py). In `cold_classes` the first four fields have the same meaning as in `U`. The fifth is cloud number. Fragmentation and coagulation change that number within a class. Two clouds from the same class share one velocity per cell. Different classes keep their own velocities.
4. [Check conservation](outputs.md#close-the-budgets), then compare resolutions. If a cold layer barely spans a few cells, do not interpret its mass or temperature as a resolved measurement. The [entropy test](entropy.md) can constrain numerical mixing in a spherical wind with heat exchange disabled.
5. Give the wind physical units and construct an observable. [`Units`](../rincewind/observables.py) takes length in kpc, velocity in km/s and mass in solar masses. `units.to_radiation(X=.75, mu=.62)` passes the same scales to the radiation code. Compare with a measurement through the same aperture and in the same velocity bins.

## Two short investigations

- [Can a narrow outflow explain the Chandra temperature profile of M82?](m82.md) Change the area profile or the viewing angle in [the example](../examples/m82.py).
- [Can different clouds produce the same wind?](cloud-scale.md) Change the cloud size and two exchange coefficients together in [the example](../examples/cloud_scale.py). Predict the mass, column and line depth before running it.
