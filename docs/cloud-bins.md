[Cloud dynamics](multiphase.md) · [Binary event rates](pair-law.md) · [Validation](kinetic-validation.md)

# Follow evolving cloud masses and velocities

A small fragment can accelerate while its heavier parent still lags behind. Two clouds can merge into one moving at an intermediate speed. To follow both processes, use `Sizes` and `population=Sectional(...)`. Each bin holds a cloud count, a mass, a radial momentum, an energy and a mass of stellar wind material. Individual cloud mass and velocity follow from the moments in each bin.

## Launch one mass into three bins

~~~python
from rincewind.cloud_laws import MixingParcel
from rincewind.clouds import Clouds, Sizes
from rincewind.population import Sectional
from rincewind.wind import simulate

grid = Sizes([1.e-8, 2.e-8, 4.e-8], [0., 1., 0.])
events = Sectional(fragment_efficiency=.3, stick_probability=.4, turbulent_speed=.05)
model = Clouds(.002, .3, grid, .0025, population=events,
               law=MixingParcel(stretch=1.), f_mix=1., f_cool=1.)
run = simulate(clouds=model, n=32, end=.006, frames=2)
C = run["cold_classes"][-1]
M = C[..., 0].sum(axis=1)
print("Mass by bin", M)
print("Mean radial speeds", C[..., 1].sum(axis=1)/M)
print("Splits and mergers", run["cloud_fragmented"][-1], run["cloud_coagulated"][-1])
print("Count budget error", run["cold_residual"][-1, 4])
~~~

Only the middle bin receives injected clouds. In this short test the three masses reach about $1.46\times10^{-6}$, $1.06\times10^{-5}$ and $2.45\times10^{-9}$ in code units. The speeds are 0.306, 0.299 and 0.286. Breakup adds 98.7 clouds and mergers remove 0.065. Counts represent expectations and can be fractional.

Use [FB22 or another mass law](cloud-laws.md) with the same population to isolate the effect of [cloud stretching](cloud-area.md). The example uses large, illustrative event rates. It tests the early evolution and [budget closure](../tests/test_cloud_sources.py). The flow has yet to reach steady state.

## What does each bin represent?

- With the default `population="fixed"`, classes retain their [launch labels](cloud-sizes.md) as they grow or shrink. There are no interclass transfers.
- With `population=Sectional()`, classify streams by **current** mass. The class masses must increase. Their geometric means mark the interior boundaries. The first and last intervals have open outer ends. Each bin holds the actual mean mass $m=M/N$ and velocity $v=p/M$. Zero injection weights leave room for redistribution.
- Add [signed velocity boundaries](velocity-bins.md) to distinguish streams in the same mass interval. For example `grid.resolve_velocity([0., .35], launch=.3)` gives nine bins. Use the new grid for `Clouds.mass`.
- Enable binary splits or mergers using [Sectional parameters or your own kernel](pair-law.md). Remnant dissolution uses `destroy_fraction` times the **smallest** grid mass. Keep this physical threshold fixed when changing the mass range.

The [population solver](../rincewind/kinetic.py) assigns each product to a single interval and lets its mean mass evolve. This is related to [moving-pivot population balances](https://doi.org/10.1016/0009-2509(95)00355-X). It carries no mass variance within an interval. The product of a merger has mass $m_i+m_j$ and velocity $(m_iv_i+m_jv_j)/(m_i+m_j)$. Each of two daughters inherits the velocity of its parent. Extensive inventories such as individual ion populations or grain counts follow their donors.

## Three distinct kinetic energy losses

For material of mass $M_i$ reaching a common bin at speed $v_i$, the final stream moves at the mass-weighted mean $\bar v$. The kinetic energy lost is $\sum_i M_i(v_i-\bar v)^2/2$. The wind archive distinguishes the following contributions.

| Field | Physical or numerical meaning |
| --- | --- |
| `cloud_collision_loss` | Inelastic collision energy of the resolved relative velocities. Per event the loss is $m_i m_j(v_i-v_j)^2/[2(m_i+m_j)]$. We assume this energy escapes. |
| `cloud_projection_loss` | Additional velocity variance discarded by averaging material in a mass and velocity bin, including when the mean mass crosses a bin boundary. |
| `cold_merged` | Variance discarded in radial transport, including the overlap of injected and advected material. |

The energy budget includes all three, plus mixing radiation and gravity work errors. Count changes from injection, splitting, mergers, dissolution and escape have their own budget. A small energy residual means that these gains and losses balance. Large numerical losses can still alter the solution. In the short example the transport and binning losses are $7.35\times10^{-10}$ and $7.87\times10^{-12}$, both far larger than the physical collision loss of $9.92\times10^{-17}$.

## Discretization and resolution

Two half steps of binary events bracket the hot–cold exchange. Events use a two-stage explicit Runge–Kutta method. In each stage, bin $i$ spends the fraction $\Delta t[b_i+\sum_j K_{ij}N_j/V]$ of its clouds, where $b_i$ is its split rate and $K_{ij}$ the symmetric merger kernel. The timestep resolves gross depletion even when births and deaths balance. The same nonnegative transfer fractions apply to momentum and composition. Count gets two daughters per split and one product per unordered pair.

Exchange changes individual mass and speed. Reassign each whole stream to the interval containing the new values. This avoids spreading a single growing mass over adjacent bins, but whole-stream boundary crossings can make rates jump. Expect second-order time convergence for smooth sources and first-order spatial accuracy for [cloud transport](cold-grid.md). Switches, rebinning and dissolution can lower the time order.

Check radial resolution, timestep, bin width **and** mass and velocity range. A broad tail near an open boundary can have nearly the right mass and a badly biased area or momentum flux. At fixed density the equal-cloud approximation within each bin overestimates spherical area because $m^{2/3}$ is concave. [Independent analytic tests](kinetic-validation.md) quantify this error for growth of a broad tail at constant total count. [Counterstream tests](velocity-bins.md) quantify the loss of kinetic energy at fixed individual mass.

For an observational test independent of the binning, ask [whether the wind can supply enough pressure to confine the optical clouds in M82](m82-cloud-pressure.md).
