[Rincewind](../README.md) · [Manual](README.md)

# Running a wind

Use [`bubble`](../rincewind/bubble.py) to set the wind power and speed relative to a cooling flow. Use [`wind`](../rincewind/wind.py) to set the injection rates, domain and cooling curve in code units. Both call the same solver. The choice of ambient gas sets the gravity and the boundary conditions.

Run the commands from the repository root after [installation](getting-started.md). Both commands require `--out` and append `.npz` if needed. The Python functions return the same [arrays](outputs.md) in a dictionary.

## Set the wind relative to the inflow

Pass three positional arguments to `rincewind.bubble` in the order shown.

| Argument | Definition | Example |
| --- | --- | --- |
| `sonic` | $S=R_{\mathrm{sonic}}/R_\star$ | 10 |
| `energy` | $\mathcal E=\dot E_{\mathrm{w}}/(\dot M_{\mathrm{cf}}v_{\mathrm{circ}}^2)$ | 30 |
| `speed` | $\mathcal V=v_{\mathrm{w}}/v_{\mathrm{circ}}$ | 8 |

The [steady inflow](../rincewind/inflow.py) fixes $\dot M_{\mathrm{cf}}$. At fixed power a faster wind carries less mass. In this example $\dot M_{\mathrm{w}}/\dot M_{\mathrm{cf}}=2\mathcal E/\mathcal V^2=60/64$.

```sh
.venv/bin/python -m rincewind.bubble 10 30 8 --n 256 --end 2.1 --frames 80 \
    --diffusivity 5e-5 --spitzer 2e-4 --saturation .3 --inflow-cells 1 \
    --field-cells 2 --cooling-cells 8 --parcels 1200 12 --out output/inflow.npz
```

This is the [transonic example](examples.md#a-wind-in-a-cooling-flow). The driver sets $R_\star=v_{\mathrm{circ}}=\Lambda(T_{\mathrm{vir}})=1$, with $T_{\mathrm{vir}}=v_{\mathrm{circ}}^2/2$. The grid extends from $0.05R_\star$ to $100R_\star$. Times are in units of $R_\star/v_{\mathrm{circ}}$.

* `--alpha` defaults to $-2/3$. The cooling law is $\Lambda=(T/T_{\mathrm{vir}})^\alpha$ above $10^{-1.5}T_{\mathrm{vir}}$.
* `--fp` sets the fraction $0\le f_p\le 1$ of the wind speed given directly to the injected gas. The kinetic fraction of the power is $f_p^2$. The default `0` supplies all the power as heat. Use `1` for purely kinetic injection.
* `--parcels 1200 12` follows the midpoints of 1,200 equal ambient mass intervals out to $12M_0$, where $M_0=\dot M_{\mathrm{cf}}R_\star/v_{\mathrm{circ}}$. The [GPU example](#before-a-long-gpu-run) gives the equivalent Python call. Parcel tracking is off by default.

The inflow radiates even without a wind. To measure the excess radiation, repeat the calculation with `energy=0` and the same positive `speed`, halo, transport and output times. In the following example the wind contact falls back while the source stays on.

```python
from rincewind.bubble import bubble, compare

settings = dict(sonic=4, speed=2, fp=1, alpha=0, n=192, end=6, frames=120)
wind = bubble(energy=10, **settings)
control = bubble(energy=0, **settings)
excess_radiation, ambient_momentum_change = compare(wind, control)
print(excess_radiation[-1], ambient_momentum_change[-1])
```

The second array measures how the wind changes the radial momentum of the ambient gas still on the grid. Gas crossing either boundary affects [that comparison](outputs.md#compare-with-a-wind-off-control).

## Set the rates in code units

The `rincewind.wind` command and Python's `simulate` use $T=P/\rho$ and $\gamma=5/3$. This example injects heat into a cooling flow with a sonic point inside the source.

```sh
.venv/bin/python -m rincewind.wind --sonic .1 --rin .05 --rsrc 1 --rout 100 --vc 1 \
    --amplitude 1 --cutoff .0158113883008419 --mdot 1 --pdot 0 --power 10 \
    --out output/flow.npz --history
```

```python
from rincewind.physics import Cooling
from rincewind.wind import simulate

curve = Cooling.power_law(1., 0., .0158113883008419)
run = simulate(mdot=1., pdot=0., power=10., sonic=.1, rin=.05, rsrc=1.,
               rout=100., vc=1., cooling=curve, history="output/flow-python.hst")
print(run["inflow"], run["contact"][-1])
```

| `wind` option | Default | Meaning |
| --- | --- | --- |
| `--mdot`, `--pdot`, `--power` | `.01`, `.14`, `1` | Total mass, outward momentum and energy injected per unit time between `rin` and `rsrc` |
| `--no-wind` | Off | Hold the grid fixed and set all three rates to zero. In Python pass `mdot=0., pdot=0., power=0.` |
| `--rin`, `--rsrc`, `--rout` | `.01`, `.04`, `3` | Inner face, source edge and outer face. Choose `rout` large enough to contain the forward shock |
| `--rho0`, `--p0` | `1`, `.0025` | Initial density and pressure of uniform gas at rest |
| `--sonic`, `--vc` | Unset, `1` | Sonic radius and circular speed for a cooling flow. The sonic point may lie below `rin` |
| `--amplitude`, `--exponent`, `--cutoff` | `3`, `0`, `.0025` | $\Lambda=A T^\alpha$ above $T_{\mathrm{cut}}$. In uniform gas, `--amplitude 0` or `cooling=None` turns cooling off |
| `--table` | Unset | A file of positive $T,\Lambda$ pairs in two whitespace-separated columns, in increasing $T$. The table overrides the power law and starts at the cutoff |

For a powered wind, choose $\dot M>0$, $L>0$ and $0\leq\dot p\leq\sqrt{2\dot M L}$. Gas can accumulate or cool inside the source, so the flux at `rsrc` can differ from the injection rate.

To read a table in Python use `Cooling(*np.loadtxt("cooling.dat", unpack=True))` with NumPy imported as `np`. The `parcel_edges` argument to `simulate` takes masses in code units.

### Boundary conditions

| Ambient gas | Inner face | Outer face |
| --- | --- | --- |
| Uniform gas, `wind` without `--sonic` | Reflecting | Transmissive |
| Cooling flow, `bubble` or `wind --sonic` | Gas may accrete. The sink cannot supply mass | Inflow enters with the steady mass flux and entropy at the interior pressure. Outflow leaves freely |

Gravity acts only in the cooling flow. The halo truncates at `rout`, so changing the outer radius also changes the steady inflow. Choose a positive sonic radius below `rout` and a cooling curve that admits a [steady solution](physics.md).

Gas can carry energy through an open [hydrodynamic boundary](../rincewind/radial.py). The [conductive heat flux](../rincewind/physics.py) vanishes at both ends of the grid.

## Shared options

For a list of all options, run `python -m rincewind.wind --help` or `python -m rincewind.bubble --help`. Mesh options use underscores in Python, as in `field_cells=2`. The [mesh and timestep rules](numerics.md) determine which spacings the run can achieve.

| Option | Default | What it controls |
| --- | --- | --- |
| `--n` | `256` | Total number of radial cells, at least 16 |
| `--end`, `--frames` | `1`, `50` | End time and number of equal output intervals. The initial state gives 51 snapshots at the defaults |
| `--cfl` | `.35` | Courant number, positive and at most 0.5 |
| `--fixed` | Off | Hold the powered wind's grid fixed. The exterior spacing starts uniform in static gas and logarithmic in an inflow. Omit `--field-cells` |
| `--omega`, `--flared`, `--fluted`, `--area-table` | Full sphere | Choose a [flow tube](geometry.md). In Python pass the model as `geometry` |
| `--clouds MDOT VELOCITY MASS TEMPERATURE` | Off | [Launch cold clouds](multiphase.md#command-line-and-checkpoints). In Python pass a `Clouds` model as `clouds`. Cloud runs disable subcycling and exclude `--parcels`, `--history` and `compare()`. Use the [cloud budgets](outputs.md#account-for-cold-clouds). |
| `--inflow-cells` | `0` | Target cells per inflow cooling length where the initial flow reaches the cutoff. Requires a cooling flow |
| `--field-cells` | `0` | Target cells per cold-edge Field length. A positive value activates thermal refinement and requires cooling and heat transport |
| `--cooling-cells` | `16` | Target cells per local cooling length behind the shock when thermal refinement is active |
| `--precursor-cells` | `0` | Experimental [shock refinement](numerics.md#resolve-the-conductive-precursor). Request an integer up to `n//32` cells per thermal length. Requires a powered wind, `--field-cells` and positive `--diffusivity` with no other conductivity |
| `--conductivity`, `--diffusivity` | Both `0` | Background conductivity $\kappa$ and mixing coefficient $D$, giving $\kappa+\rho D$ |
| `--turbulence` | Off | [Evolve turbulent heat transport](turbulence.md) between the two wind shocks. Replaces `--diffusivity`, excludes `--precursor-cells` and disables subcycling. |
| `--shell-cells` | `0` | [Target cells across the cold shell](turbulence.md#refine-the-shell-without-adding-conductivity) near the wind tracer. Requires a powered moving wind, cooling, `--turbulence` and no `--field-cells`. |
| `--spitzer`, `--saturation` | Both `0` | Coefficient of $T^{5/2}$ and flux limiter $\phi$. Bare `--saturation` sets $\phi=0.3$ and requires positive `--spitzer` |
| `--history` | Off | Write a step history beside the archive, with suffix `.hst` |
| `--face-budgets` | Off | Record the inner flux for winds and controls and the source-edge flux for powered winds. Use this for ionization histories. |
| `--moving-budgets` | Off | Record [mass and energy transfers](outputs.md#follow-moving-boundaries) through the hot wind, cold shell and tracer contact, plus the source and boundary fluxes. Requires a powered wind |
| `--overwrite` | Off | Allow replacement of the requested archive and history |

In Python, `history="output/flow.hst"` replaces any existing history at that path. Set `face_budgets=True` to record boundary and source fluxes. For a timestep check, reduce `thermal_limit` from `.05` or set `subcycle_enabled=False` to advance all cells together. The optional `progress(t, steps, seconds)` callback runs at each output, including the initial state.

For a temperature-dependent conductivity, pass a JAX-compatible function of temperature, velocity and radius to `simulate`. Here a hundredfold rise in temperature raises $\kappa$ by a factor of ten.

```python
import jax.numpy as jnp
from rincewind.wind import simulate

run = simulate(n=96, end=.1, conductivity=lambda T, v, r: 1e-5 * jnp.sqrt(T))
```

## Before a long GPU run

Install a [GPU build of JAX](https://docs.jax.dev/en/latest/installation.html) in the environment you will run. For a fresh Python 3.12 environment matching the Rusty CUDA 12 pilot, use the [pinned packages](../study/requirements-cu12.txt) and [setup instructions](../study/README.md#environment). Run this launch test **on the allocated compute node**.

```sh
.venv/bin/python - <<'PY'
import jax
import numpy as np
from rincewind.bubble import bubble

print(jax.devices())
if jax.default_backend() != "gpu" or not jax.config.jax_enable_x64:
    raise SystemExit("Expected a GPU with JAX double precision enabled")
run = bubble(10., 30., 8., alpha=0., n=2048, end=.01, frames=4,
             diffusivity=5e-5, inflow_cells=8, field_cells=8, cooling_cells=64,
             parcel_edges=np.linspace(0., 12., 1201))
assert run["q"].dtype == run["U"].dtype == np.float64
print(run["steps"][-1], run["seconds"], abs(run["residual"]).max(axis=0))
PY
.venv/bin/python -m unittest tests/test_checkpoint.py
```

The [restart test](../tests/test_checkpoint.py) kills a short run, continues it in another process and compares the numerical arrays with an uninterrupted run. Set `TMPDIR` to a writable directory on the production filesystem to test locking and recovery there. Check [validation](validation.md) before scaling up.

Time a representative wind through shell formation. The thin cooling layer can make the late evolution much more expensive than launch. Include compilation, checkpoint writes and final compression in the job's wall time. The [CPU and GPU timings](../study/CPU_SCALING.md) cover short intervals. The [pilot](../study/README.md) measures whole cases.

## Continuing a stopped run

The `bubble` command offers `--checkpoint DIR`. Give each run its own directory and a separate final archive on storage that survives the job. This example requests 20 output intervals and a 15-minute timer.

```sh
.venv/bin/python -m rincewind.bubble 10 30 8 --alpha .5 --n 96 \
    --diffusivity 1e-3 --field-cells 1 --cooling-cells 4 --parcels 100 1 \
    --end .28 --frames 20 --checkpoint output/restart --checkpoint-minutes 15 \
    --out output/short.npz
```

**After interruption, repeat the command.** The [driver](../rincewind/checkpoint.py) reads the completed outputs and continues from the latest saved state. By default it saves at each output. The optional timer checks elapsed wall time between batches of steps, so the interval between saves can exceed 15 minutes. A timed save replaces the state for the pending output.

**To extend the run**, keep $\Delta t_{\mathrm{out}}=t_{\mathrm{end}}/N_{\mathrm{frames}}$ fixed. Here both runs have $\Delta t_{\mathrm{out}}=0.014$. This command keeps the shorter archive.

```sh
.venv/bin/python -m rincewind.bubble 10 30 8 --alpha .5 --n 96 \
    --diffusivity 1e-3 --field-cells 1 --cooling-cells 4 --parcels 100 1 \
    --end .35 --frames 25 --checkpoint output/restart --out output/long.npz
```

* Keep the same package code, JAX version, physical and numerical options, and parcel edges. Repeat even the options you explicitly set to their defaults. You may change or omit the timer.
* In Python pass `checkpoint="output/restart"` and optionally `checkpoint_minutes=15` to `bubble`. The timer requires a directory and a nonnegative duration. Use numeric conductivity and omit custom perturbation functions so the driver can record the setup.
* **Omit `--history` with checkpoints.** Keep the final archive outside the checkpoint directory. Choose a fresh `--out` for each archive or use `--overwrite` to replace it.
* Only one job may write to the directory. After a node failure, Ceph may need a few minutes to release the lock. To inspect completed outputs while a job runs, reduce `--end` and `--frames` proportionally to a time already saved and choose a different `--out`.
* Keep `setup.txt` with the numbered files. The driver can recompute a missing or truncated last output. For an earlier gap it stops and names the file. With the writer stopped, move the damaged file and all later outputs to a backup directory before resuming.

At 65,536 cells and 1,600 parcels each checkpoint takes about 4 MB. With 240 output intervals, allow about 1 GB for checkpoints plus the final archive. The solver also holds snapshots in host memory. Fewer frames save memory while parcel events are still checked at each mesh synchronization.

> **Keep the output interval fixed when you restart.** If a single interval takes too long to repeat, set `--checkpoint-minutes` to save the work between outputs.

## Refining a checkpoint

Start a separate run from a completed, numbered `bubble` checkpoint. For example, split each of the 96 cells at $t=0.28$ in the run above into two cells and advance to $t=0.35$.

```sh
.venv/bin/python -m rincewind.refine output/restart/00020.npz \
    --n 192 --end .35 --frames 5 --checkpoint output/fine-restart \
    --checkpoint-minutes 15 --out output/fine.npz
```

```python
from rincewind.refine import refine

fine = refine("output/restart/00020.npz", n=192, end=.35, frames=5,
              checkpoint="output/fine-restart", checkpoint_minutes=15)
```

* Use a larger integer multiple of the original cell count. The new run inherits the wind, geometry, cooling, transport, cloud model, parcel labels and budget settings. The mesh targets `--field-cells`, `--cooling-cells`, `--inflow-cells`, `--precursor-cells` and `--shell-cells` scale by that multiple. Disabled targets stay off. Override individual targets to vary mesh size and local resolution separately.
* Keep the parent checkpoint and its `setup.txt`. For a run with parcels, also keep all earlier numbered files to recover the crossing history. A timer save partway to an output and the final analysis archive cannot seed refinement. If the package or JAX version changed, check that the physics and state layout are compatible before passing `--allow-code-change` (`allow_code_change=True` in Python). The new directory records both versions and hashes of the parent setup and checkpoint.
* `--end` is absolute. `--frames` counts intervals **after** the split. To resume, repeat the refinement command with the same parent. To extend, keep $(t_{\rm end}-t_{\rm split})/N_{\rm frames}$ fixed and choose a fresh archive name.

Each original face stays in place at the split. The [remap](../rincewind/refine.py) divides each cell into equal radial widths and partitions diffuse gas mass, momentum, tracer, turbulent scalars and accumulated radiation by cell volume. It conserves total energy including gravity and gives all children of each cell the same specific internal energy. The change in the sampling of the potential can shift the gas temperature. Allow the flow and shock finder to adjust before measuring a signal. **To test the origin of an oscillation, branch before its onset.** Refinement cannot recover structure already lost on the coarse grid.

### With clouds

To refine the [32-cell cloud example](multiphase.md#command-line-and-checkpoints) at $t=0.03$, run

```sh
.venv/bin/python -m rincewind.refine output/cloud-restart/00003.npz \
    --n 64 --end .05 --frames 2 --checkpoint output/cloud-fine-restart \
    --out output/cloud-fine.npz
```

Use built-in exchange and population laws and omit `cold_profile` when checkpointing. Cold injection (`cold_injected`), exchange, radiation and boundary losses remain cumulative. Subtract the first child snapshot to measure transfers since the split. The residuals already do this. To track diffuse wind injection across the split, multiply each grid's `source` by the time spent on that grid. Its energy rate includes the gravitational potential sampled in the source cells.

Clouds have fixed temperature. To preserve both their velocity and total energy, the children must have the same mass-weighted gravitational potential as the parent. In the logarithmic halo their cold masses are proportional to $V_j(y_j-1)/\ln y_j$, where $V_j$ is the child volume and $y_j=r_j/r_{\rm parent}$ is the ratio of volume centroids. These weights are positive and the factor tends to one at $y_j=1$. Since $\sum_j V_j(y_j-1)=0$, the change in potential energy sums to zero. The split preserves momentum, wind tracer and count for each cloud population. It can change the local mean cold density and hence the [volume fraction](multiphase.md).
