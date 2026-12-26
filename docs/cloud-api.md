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

Use both gross rates when both processes operate. Even when `grow == loss`, the phases can exchange momentum and wind tracer and the mixing layer can radiate. The [donor velocities, enthalpy and radiation model](multiphase.md#where-do-momentum-and-energy-go) stay fixed. Adding the momentum of condensing gas to `drag` would count it twice. The force must vanish at zero slip. Custom laws can transfer mass at zero slip and choose their own cooling dependence.

Exchange stops where there are no clouds or the gas has $T_h \le (1+10^{-10})T_c$. Invalid active values appear as `NaN` in rate diagnostics and trigger rollback in the solver. A persistent failure raises `FloatingPointError`. Gross rates and slip damping also constrain the timestep. For a rapidly varying imposed law, check convergence by reducing `step_fraction` and the output interval.

To change cloud number, use the same signature and return `Counts(fragment, coagulate)` from `rincewind.clouds`. These fields give nonnegative numbers added and removed per shell per time. They change $N$ and hence $M/N$ at fixed mass, energy and momentum. Number changes are allowed wherever clouds are present. The optional `frequency` field supplies an additional inverse timescale for the timestep limit. The solver updates $N$ before applying the usual [destruction threshold](multiphase.md#when-do-clouds-grow). Check `cloud_fragmented`, `cloud_coagulated`, `cloud_destroyed` and column 4 of `cold_residual`.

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

`rates(...)` returns only the original eight mass-exchange and geometry fields. Both helpers accept `volume`, `position` and `time` as optional arguments. Provide the ones your prescription needs.

For built-in models, use `Clouds.from_run(run)` and [checkpoint as usual](multiphase.md#command-line-and-checkpoints). Archives record `cloud_law`, `cloud_population` and their JSON parameters. Older archives without these names use FB22 and fixed number. User callbacks leave only a label in the archive. Keep their code and parameter values and pass the original callbacks to `from_run`. Checkpoints refuse user callbacks because their code and captured state cannot be verified at restart.
