[Cloud dynamics and budgets](multiphase.md) · [Built-in exchange laws](cloud-laws.md) · [Fragmentation and coagulation](population.md)

# Write a cloud prescription

Set `Clouds(law=...)` to change how fast clouds gain mass, shed mass and experience drag. Set `population=...` independently to change the number of clouds. The defaults are `law="fb22"` and `population="fixed"`. Both [wind drivers](multiphase.md) use the same conservative update for every prescription.

For example, keep FB22 growth and drag, and shed mass on a timescale of five cloud crushing times.

```python
from rincewind.clouds import Clouds, Exchange, fb22
from rincewind.wind import simulate

def my_law(s, model, cooling):
    base = fb22(s, model, cooling)
    return Exchange(grow=base.grow, loss=s.M / (5 * s.tcc), drag=s.drag)

clouds = Clouds(.002, .3, 1e-7, .0025, law=my_law)
run = simulate(clouds=clouds, rho0=.01, n=32, end=.006, frames=2)
print(run["cloud_shed"][-1], run["residual"][-1])
```

In this short run the clouds shed about $2.42\times10^{-6}$ units of mass. The combined mass, momentum, energy and tracer budgets close to within $10^{-14}$ in double precision.

A function or callable object can compute all three channels from scratch. It must be pure and traceable by JAX. Use `jax.numpy` and `jnp.where` for conditions on shell arrays. Branches on fixed model parameters or `cooling is None` can use ordinary Python.

## What to return

Return `Exchange(grow, loss, drag)` in code units. Each entry is a finite scalar or an array of shape `(n,)`. Omitted fields default to zero. **Rates are totals for each shell.** Multiply a per-cloud rate by `s.N` or a volumetric rate by `s.volume`.

| Field | Meaning |
| --- | --- |
| `grow` | Nonnegative hot-to-cold mass per time |
| `loss` | Nonnegative cold-to-hot mass per time |
| `drag` | Signed radial force on the clouds, zero or in the direction of `s.slip` |

To include the cooling of material that returns to the hot gas, supply `RadiatingExchange(grow, loss, drag, partial)` from `rincewind.clouds`. The last field is nonnegative extra power lost by the gas. The [parcel model](partial-cooling.md) bounds this by the remaining enthalpy of the gas entering its interface. A custom law must impose its own physical bound.

Use both gross rates when both processes operate. Even when `grow == loss`, the phases can exchange momentum and wind tracer and the mixing layer can radiate. The [donor velocities, enthalpy and radiation model](multiphase.md#where-do-momentum-and-energy-go) stay fixed. Adding the momentum of condensing gas to `drag` would count it twice. The force must vanish at zero slip. Custom laws can transfer mass at zero slip and choose their own cooling dependence.

Exchange stops where there are no clouds or the gas has $T_h \le (1+10^{-10})T_c$. Invalid active values appear as `NaN` in rate diagnostics and trigger rollback in the solver. A persistent failure raises `FloatingPointError`. Gross rates and slip damping also constrain the timestep. For a rapidly varying imposed law, check convergence by reducing `step_fraction` and the output interval.

For events between bins, see [custom binary rates](pair-law.md#custom-binary-rates). To change cloud number in a single stream, use the same signature and return `Counts(fragment, coagulate)` from `rincewind.clouds`. These fields give nonnegative numbers added and removed per shell per time. They change $N$ and hence $M/N$ at fixed mass, energy and momentum. Number changes are allowed wherever clouds are present. The optional `frequency` field supplies an additional inverse timescale for the timestep limit. The solver updates $N$ before applying the usual [destruction threshold](multiphase.md#when-do-clouds-grow). Check `cloud_fragmented`, `cloud_coagulated`, `cloud_destroyed` and column 4 of `cold_residual`.

## Inputs to either function

`model` is the `Clouds` instance. `cooling` is a [cooling table](physics.md) or `None`. `s` contains the following local quantities evaluated at each stage, including the predicted midpoint.

| Fields | Meaning |
| --- | --- |
| `M`, `N`, `mass` | Cold mass and effective count in the shell, and current individual mass $M/N$. The launch mass is `model.mass`. |
| `rho`, `pressure`, `vh`, `vc`, `slip` | Hot density and pressure, hot and cloud velocities, and $v_h-v_c$ |
| `zh`, `zc` | Hot and cold wind mass fractions |
| `radius`, `chi` | Cloud radius in pressure balance and internal cloud to hot density ratio |
| `tcc`, `tcool`, `inv_cool`, `inv_mix`, `xi`, `drag` | FB22 crushing and mixed-gas cooling times, inverse cooling and mixing times, mixing to cooling time ratio, and signed drag |
| `volume`, `position`, `time` | Shell volume, radial centroid and scalar time |
| `hot_mass`, `f_cool` | Diffuse mass per shell, when supplied, and the model's dimensionless condensation coefficient. In [occupied volumes](displacement.md) the mass can be much smaller than `rho*volume`. |
| `present`, `active` | Valid population and gas, and the subset with hotter gas |

In empty shells `s.mass`, `s.chi` and `s.radius` are positive placeholders. A disabled process has infinite characteristic time. The FB22 diagnostic `xi` is zero when `inv_mix` vanishes.

## Recompute rates from an archive

```python
from rincewind.clouds import coupled_rates
from rincewind.physics import Cooling
from rincewind.radial import centers, volumes

model = Clouds.from_run(run, law=my_law)
table = run["cooling"]
cooling = Cooling(*table.T) if len(table) else None
x = run["edges"][-1]
r, counts = coupled_rates(run["q"][-1], run["cold_U"][-1], model, cooling,
                          volume=volumes(x), position=centers(x), time=run["t"][-1])
print(r.grow.sum(), counts.fragment.sum())
```

`rates(...)` returns the eight exchange and geometry fields. With [partial cooling](partial-cooling.md) a ninth field gives the extra emitted power. You can read `r.partial` for any model, including those that return zero. Both helpers accept `volume`, `position` and `time` as optional arguments. Provide the ones your prescription needs.

For built-in models, use `Clouds.from_run(run)` and [checkpoint as usual](multiphase.md#command-line-and-checkpoints). Archives record `cloud_law`, `cloud_population` and their JSON parameters. Older archives without these names use FB22 and fixed number. User callbacks leave only a label in the archive. Keep their code and parameter values and pass the original callbacks to `from_run`. Checkpoints refuse user callbacks because their code and captured state cannot be verified at restart.

For a long run with your own law, put its frozen dataclass in
[`cloud_laws.py`](../rincewind/cloud_laws.py) and register the class under
a unique name in `LAWS` at the bottom of that file. Keep its parameters
as dataclass fields and keep the implementation inside the package, where
the checkpoint records a digest of the source. Then use
`model.metadata(checkpoint=True)` to check the registration. The same
rules apply to `radhydro.Wind.save`. Test a restart in a fresh process
before a long run.

## Use local exchange on another grid

[exchange_cells](../rincewind/cloud_sources.py) takes cell volumes, positions and potentials directly. Use this interface for cgs arrays, a non-spherical tube or a plasma cooling function. Use [transport_grid](cold-grid.md) for motion across faces. Neither kernel advances the other.

~~~python
import jax.numpy as jnp
from rincewind.clouds import Clouds
from rincewind.multiphase import exchange_cells, frequency_cells

M = 1.e36                             # g
volume, phi = jnp.array([1.e61]), jnp.array([-4.e14])  # cm^3, erg/g
U = M*jnp.array([[1., 5.e7, 8.e15, 1., 1., 0.]])
C = M*jnp.array([[1., -4.e6, -3.895e14, 0., 1.e-35, 0., 1.]])
model = Clouds(0., 0., 1.e35, 1.e12, law="mixing-parcel")
fields = lambda s: dict(inv_cool=1.e-11, sigma=3.e6)
freq = frequency_cells(U, C, volume, phi, model, fields=fields)
dt = .5*model.step_fraction/freq
gas, cold, b, peak = exchange_cells(U, C, volume, phi, dt, model, fields=fields)
assert peak <= model.step_fraction
print("Two material inventories", gas[:, -2:]+cold[:, -2:])
~~~

Enable JAX double precision for cgs. `U` has shape `(cell, 4+q)`. `C` has shape `(bin, cell, 5+q)`, or `(cell, 5+q)` for a single mass. Both start with mass, momentum, energy including potential and wind mass. Cold energy uses enthalpy. Column 4 of `C` holds cloud count. The last $q$ entries are **extensive** inventories with the same meaning in both phases. In the example their sum equals the carrier mass. Each inventory stays at $10^{36}$ g across the two phases.

The two kernels accept the same optional inputs. Supply one scalar timestep in seconds to `exchange_cells`. Reject and shorten a step if the returned peak exceeds `model.step_fraction`, any required quantity is nonfinite, or a physical inventory is invalid.

| Input | Interpretation |
| --- | --- |
| `position`, `time` | Cell centers in cm and time in s. Both are visible to callbacks. |
| `temperature` | Current cloud $P/\rho$ in erg/g, scalar or per bin and cell. Must agree with the energy column. Use `cloud_temperature(C, phi, model)` from `rincewind.multiphase`. Defaults to `model.temperature`. |
| `fields(s)` | Dictionary supplying any of `inv_cool`, `inv_cold`, `inv_capture`, `inv_mix` (s⁻¹), `sigma` (3D rms cm/s), `driving_length` (cm), and `release` (fraction of excess enthalpy emitted). Values broadcast to the populated bin and cell axes. For [multiple blends](cloud-mixtures.md), `inv_capture` also accepts a leading path axis. Local cooling times use internal energy. [Parcel capture](interface-law.md#allow-for-cooling-below-the-mixed-temperature) can use the inverse time along a cooling trajectory. |
| `KL` | Columns of turbulent energy $K$ in erg and its driving-length moment $K\ell$ in erg cm. $K$ is already included in the gas energy. Optional `wake` supplies stirring and partitions dissipated kinetic energy. |
| `cloud_K` | [Internal kinetic energy](cloud-internal.md) per cloud layer in erg. In a law, `s.cold_sigma` is the 1D rms speed across these layers. It is `None` without this reservoir. |
| `confinement` | If true, include $(\gamma-1)K/V$ in the pressure confining clouds. Use thermal pressure for hot enthalpy and mixed cooling. |
| `surface` | [Interface inventory](cloud-area.md) required when `model.stretching` is true. Initialize with `sphere_measure(C)` from `rincewind.clouds`. |

A stretching law can define `shape_decay(s)` and return a nonnegative inverse time to damp `s.shape - 1`. See the [cloud tail](cloud-growth.md#can-a-long-tail-keep-capturing-gas) for an example.

The local state exposes `s.temperature`, `s.temperature_ratio` (hot to cloud $P/\rho$), `s.confining`, `s.shape`, `s.sigma`, `s.driving_length`, and the two passive concentrations `s.passive_hot` and `s.passive_cold`. The gas fields are shared by the cloud bins. Callbacks see the predicted state, including updated concentrations. A user mass law runs on each class separately. A [binary event law](pair-law.md#custom-binary-rates) sees all classes together.

The third return value is an integrated `Ledger`. `b.hot` is the change in `U`, including dissolved remnants. `grow`, `loss`, `drag` and `radiation` give per-bin transfers before remnant dissolution and the final event step. `remnant` contains the full returned cold inventory. `dropout` is the part of `radiation` drawn from hot turbulent energy. `partial` is the part of `radiation` emitted by [escaping gas](partial-cooling.md). `wake_energy` is energy stored in hot turbulence. Use `b.KL` and `b.surface` as the new inventories. Both are `None` when their processes are disabled.

`fragment`, `coagulate`, `collision_loss` and `projection_loss` are totals per cell. The energy removed is the sum of `radiation` over bins plus those two kinetic losses. The collision loss is assumed to escape. The projection loss is numerical. `hstar` and `cstar` give the hot and cold donor **velocities**. `radius` is the midpoint cloud radius. If several [temperature crossings](cloud-events.md) occur during a step, these three quantities are time averages. Use the integrated losses for energy accounting.
