[Rincewind](../README.md) · [Default turbulence model](turbulence.md) · [Moving budgets](outputs.md#follow-moving-boundaries) · [Turbulent pressure](cascade.md)

# Compare turbulence models at a wind contact

For a wind driven by stellar stirring or cloud wakes, see the [independent energy and length model](cascade.md). It evolves isotropic pressure and returns dissipated energy to the thermal gas.

Use `--turbulence` or `turbulence=True` for the local, one-equation model. Three optional changes test different assumptions about the growth and transport of fluctuations. Each coefficient defaults to zero. A positive value enables that change independently of the others.

| Question | Example CLI option | Effect |
| --- | --- | --- |
| Does growth depend on gradients in a single cell? | [`--rt-scale .003`](filtered-rt.md) | Average pressure and density gradients over a fixed width in log radius before computing the Rayleigh–Taylor frequency. |
| Does the history of the eddy size matter? | [`--length-growth 1`](eddy.md) | Advect and diffuse a physical length $L$. Let it grow at the turbulent speed and use it for decay, diffusion and the acoustic limit. |
| Can rapid cooling increase heat transfer? | [`--entrainment .4`](entrainment.md) | Diffuse specific enthalpy and allow an increased heat flux bound when cooling is fast compared with eddy turnover. |

**All three are experimental.** They retain the [shock guard](turbulence.md#keep-turbulent-heat-out-of-upstream-gas), separate physical conduction and single timestep of the original model. Turbulence redistributes heat and its own scalars. It does not transport mass, add pressure or supply energy. Even the two-equation model evolves Mach variance and length, with no independent kinetic energy reservoir. The entrainment speed is a heat-flux estimate and adds no mass to the wind.

## Compare one change at a time

Both `rincewind.wind` and `rincewind.bubble` accept the options above with `--turbulence`. For example, change only the driver in a cooling-flow run.

```sh
python -m rincewind.bubble 10 30 8 --n 128 --end 2 --frames 10 \
    --turbulence --rt-scale .003 --shell-cells 12 --moving-budgets \
    --out output/filtered.npz
```

In Python, compare the same wind and grid with different closures.

```python
from rincewind.bubble import bubble
from rincewind.budgets import check_budgets
from rincewind.turbulence import Turbulence

models = {
    "local": Turbulence(),
    "filtered": Turbulence(rt_scale=.003),
    "evolved length": Turbulence(length_growth=1.),
    "enthalpy": Turbulence(entrainment=.4),
}
for name, model in models.items():
    a = bubble(10, 30, 8, n=128, end=2, frames=10, shell_cells=12,
               turbulence=model, moving_budgets=True)
    heat = a["moving_ale"][-1, -1, 7]
    open_faces = (~a["turbulent_blocked"]).sum(axis=1)
    print(name, heat, a["radiated"][-1], open_faces, max(check_budgets(a).values()))
```

The options also combine, for example `Turbulence(rt_scale=.003, length_growth=1., entrainment=.4)`. A growing length changes both the bound on the growth rate and the turnover time in the entrainment law. Filter width remains independent of the eddy length. Set `length_min` and `length_max` to bound the evolved scale relative to radius. The CLI equivalents are `--length-min` and `--length-max`.

When using `jax.jit` on `rincewind.turbulence.mix` or `diagnostics` directly, set `static_argnames=("model", "cooling", "geometry")`. Supply `L` for an evolved length and `cooling` for radiative entrainment. `mix` appends the updated length to its usual temperature, variance and integrated heat outputs when `L` is present. Both wind commands handle these details automatically.

## Read the diagnostics

The [original arrays](turbulence.md#numerics-and-diagnostics) retain their names. `turbulent_diffusivity` is the nominal scalar diffusivity $D$. With entrainment enabled, the unsaturated heat conductivity is $c_p\rho D$. The following arrays clarify which scale and flux limit the solver used.

| Array | Location | Meaning |
| --- | --- | --- |
| `turbulent_length` | Cell | Scale used in $D$, either $r\sqrt X$ or the bounded evolved length |
| `turbulent_heat_cap` | Face | Instantaneous absolute power bound after shock exclusion |
| `turbulent_length_state` | Cell, evolved length only | Advected length before applying the local bounds |
| `turbulent_length_outward` | Output, evolved length only | Net cumulative outward boundary transport of $ML$ |
| `turbulent_entrainment_speed` | Face, entrainment only | Estimated radiative inflow speed |
| `turbulent_damkohler` | Face, entrainment only | Ratio of eddy turnover time to mixed-gas cooling time |

Use the moving contact **heat integral** to compare transport. It includes any physical conduction. Inspect the instantaneous face powers and count open faces to distinguish changes in the flux law from changes in shock separation. A large diffusivity or a large bound can coexist with negligible heat exchange. Vary cell count, shell target and timestep before drawing conclusions about a radiative shell. A closed energy budget alone gives no evidence of convergence.

When hot shocked gas borders a cold shell, compare the original mesh with the experimental [outer contact fit](outer-contact.md) and the [fit to both shell faces](inner-contact.md). For a new launch, test the [material shell mesh](material-shell.md) that follows the cooling gas before the cold band forms. Run the [entropy audit](entropy.md) on a companion wind without clouds or heat transport to check for numerical cooling at the interfaces.

## Restart and refine

Use a separate checkpoint folder for each configuration. The default model keeps the original six parameter names and five checkpoint columns. Experimental models record all coefficients in `turbulence_names` and `turbulence_parameters`. Only evolving the length adds a sixth column, $ML$. The four gas columns in snapshot `U` and the gas budgets have the same meaning in every run.

Numbered checkpoints preserve both scalars and their boundary integrals. [Refinement](../rincewind/refine.py) splits $MX$ and $ML$ conservatively and retains the model parameters. Existing six-parameter configurations are readable. The usual code and JAX version checks still apply. To import a compatible older completed output into a finer run, review the changes before using `--allow-code-change`. In-place restart requires matching code, JAX and setup.
