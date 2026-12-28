[Cold transport](cold-grid.md) · [Size classes](cloud-sizes.md) · [Tests](../tests/test_velocity_bins.py)

# Resolving cloud velocities at the same mass

Two clouds of the same mass can have different radial velocities at the same radius. A sectional model with one velocity per mass interval averages them together. Optional velocity bins preserve independent streams within a mass interval.

```python
from rincewind.clouds import Clouds, Sizes
from rincewind.population import Sectional

speed = 8.e6                   # cm/s
sizes = Sizes([1.e35, 2.e35], [.6, .4])  # g, injected mass fractions
sizes = sizes.resolve_velocity([0., 2.e7], launch=speed)
model = Clouds(1.e25, speed, sizes, 1.e12, population=Sectional())
```

The example has six classes. At each of two masses, it separates infall, outward speeds below 200 km/s and faster outflow. `Sectional()` leaves splits and mergers disabled. The [pair law](pair-law.md) describes the options for enabling them.

## Choosing intervals

Supply increasing finite interior boundaries in the same units as `Clouds.velocity`. Values on a boundary go into the bin above it. The two end bins extend to infinity in their respective directions. Mass boundaries are the geometric means of adjacent pivots. Each bin retains its actual mean mass $M/N$ and velocity $p/M$.

`resolve_velocity` repeats each increasing mass pivot and its optional launch annulus across the velocity bins. If `Sizes.velocities` is supplied, each pivot's weight goes to the bin containing its prescribed speed. Otherwise pass the shared speed to both `resolve_velocity(..., launch=speed)` and `Clouds`. The model checks the bin of every nonzero weight when injection is on. Launch speeds must be nonnegative. Negative velocities can arise dynamically or be supplied in the initial inventory.

To inject at several speeds **at the same mass**, specify the full grid directly. For example, `Sizes([1.e35, 1.e35], [.5, .5], velocity_edges=[2.e7], velocities=[1.e7, 3.e7])` injects equal mass at 100 and 300 km/s in cgs. Use zero weight for bins that receive no injection. A bin can represent only one launch speed. See [launch budgets and profiles](cloud-sizes.md#prescribe-a-launch-speed-distribution).

The flat class index is `mass_index * velocity_bins + velocity_index`. To inspect a single snapshot, reshape the class axis to `(len(sizes.pivots), len(sizes.velocity_edges)+1)`. Archives include the interior boundaries as `cloud_velocity_edges`, which `Clouds.from_run` restores. Omit `resolve_velocity` for the original mass grid.

## Energy and count

In a sectional population the solver sorts streams before the first event step and after hot–cold exchange. Equal-mass daughters inherit the parent velocity. The product of a merger goes to the interval containing $m_i+m_j$ and $(m_i v_i+m_j v_j)/(m_i+m_j)$. Each merger dissipates $\tfrac12 m_i m_j(v_i-v_j)^2/(m_i+m_j)$. The default assigns this energy to `collision_loss`. In a [radiating wind](cloud-collisions.md) some of it can drive internal cloud motions.

Each occupied bin still has one velocity. Pooling streams with distinct velocities in one bin removes their kinetic variance. The event and rebinning steps record this separately as `projection_loss`. The [radial transport step](cold-grid.md) records its own averaging loss as `merged`. A stream can cross a velocity boundary during transport and mix with material in its old bin before the next sort. Check both losses when refining the grid. The dense pair arrays grow quadratically with the total number of classes.

In extremely light cgs transport tails, a merger product can have representable mass even when its count underflows. The event step skips both sides of a pair if either ordered half-count is below eight times the smallest positive normal floating-point value. The same cutoff applies to split counts. It leaves the parents intact for those events.

## Collision-free crossing

Two tagged packets start at radii 1.32 and 1.68 with velocities $+1$ and $-1$. Both have unit mass and unit individual cloud mass. At time 0.36 they should have swapped places. With 64 spherical cells, no gravity, no hot–cold exchange and no population events, the results are

| Velocity bins | Initial mass across the midpoint at the end | Initial kinetic energy lost in transport |
|---|---:|---:|
| One | 46.6% | 99.2% |
| Two, separated at zero | 99.3% | 0% |

The one-bin result diffuses the tag while almost stopping the flow. The two-bin result preserves both speeds but still spreads each packet over neighboring cells.

## Merger test with an exact solution

Take a homogeneous unit volume with total count and mass both one. Clouds of unit mass have equal probabilities of velocity $-1$ or $+1$. For a constant merger kernel of two and no splitting, $\dot N=-N^2$, giving $N(1/2)=2/3$. The kernel samples partners independently of their velocities. A cluster of $k$ initial clouds has mean squared momentum $k$, hence mean kinetic energy $1/2$ regardless of $k$. The exact total kinetic energy at $t=1/2$ is $1/3$ and the energy lost to collisions is $1/6$.

The calculation uses eight mass pivots from 1 to 8, velocity boundaries halfway between evenly spaced speeds from $-1$ to $+1$, and 32 time steps. Energies are in units of the initial total mass times the squared initial speed.

| Velocity bins | Bulk kinetic energy | Collision loss | Projection loss |
|---:|---:|---:|---:|
| 2 | 0.290444 | 0.159626 | 0.049930 |
| 3 | 0.321424 | 0.165660 | 0.012917 |
| 5 | 0.332738 | 0.166635 | 0.000627 |
| 9 | 0.333338 | 0.166657 | 0.00000409 |
| 17 | 0.333342 | 0.166658 | 0.000000434 |

All five runs give $N=0.666685$. Refining only velocity leaves an error in the count from the finite timestep and a spread of masses in the last mass bin. This constant-kernel test isolates the numerical losses. The physical sticking probability in a galactic wind is uncertain.

Run `python -m unittest discover -s tests -p test_velocity_bins.py` for both controls and the underflow checks. The test helpers `crossing` and `mergers` reproduce the tables.
