# Rincewind

Rincewind follows a galactic wind as it sweeps up the surrounding gas. Does the shocked gas cool into a thin shell? Does the wind escape the halo or stall and fall back? [Run the two examples](#installation-and-first-runs) to compare a wind in uniform gas with one in a gravitational cooling flow.

The code solves the one-dimensional equations of spherical hydrodynamics on a moving mesh in double-precision JAX. The mesh follows the contact between the shocked wind and the swept-up gas. The solver uses piecewise linear reconstruction, moving-face HLLC fluxes with an HLLE fallback, RK2 hydrodynamics, exact piecewise cooling, and SDIRK2 conduction. Both ambient models use adaptive two-level timesteps.

The [ApJL draft and figure scripts](paper/) compare three cooling laws and show how to estimate cooling at launch, cooling behind the forward shock, and the forces on the swept-up shell.

The [convergence study](CONVERGENCE.md) describes the resolution tests and pilot results. See the [study drivers](study/README.md) to reproduce the pilot and the [CPU and GPU timings](study/CPU_SCALING.md) to choose a run configuration.

Rincewind grew out of the [spherical wind solver in MMMHD](https://github.com/dfielding14/mmmhd/tree/wind-1d).

For a first reading, start with [the wind rates](rincewind/bubble.py) and [the initial state](rincewind/wind.py). One step in [advance.py](rincewind/advance.py) combines [mesh motion](rincewind/mesh.py), [radial fluxes and gravity](rincewind/radial.py), and [cooling and conduction](rincewind/physics.py).

## Formation of a radiative shell

A wind expanding into uniform gas drives a forward shock. At $t=0.05$ the peak density outside the source is $3.95\rho_0$. By $t=0.20$ the swept-up gas has radiated much of its thermal energy. The density reaches $428\rho_0$ in a thin shell surrounding the hot shocked wind.

![Density, temperature, pressure and radial velocity at six times. A close-up at the final time shows the cold shell between the hot wind and the forward shock.](examples/profiles.png)

Each color on the left marks a time labeled above the corresponding density peak. The right column shows the shell at $t=0.70$ relative to the radius $R_{\rm cd}$ where half the mass comes from the wind. The shaded cold shell spans 12 of the 128 cells and just 0.30% of the forward shock radius. The temperature bump between the shell and the dashed line traces gas cooling behind the forward shock.

[Reproduce the figure](#resolving-a-cold-interface) with the fast-cooling run and [plotting script](examples/profiles.py). All quantities are in code units.

## A wind in a cooling flow

The wind encounters a transonic cooling flow with $R_{\rm sonic}=10R_\star$. The initial inflow (dashed) has already cooled near the source. The wind first drives a shock through this cold gas and then into the hot halo.

![The expanding wind in a transonic inflow at six times, with a close-up of the contact and shocked gas.](examples/inflow_profiles.png)

At $t=2.1R_\star/v_{\rm circ}$ the wind contact is at $5.02R_\star$. The cold layer around it spans 25 of 256 cells. A broad region of hot swept-up gas separates it from the forward shock near $6.8R_\star$. The existence of cold gas near the contact alone tells us little about whether newly shocked gas cools. The amount of radiation in this example is particularly sensitive to resolution.

## Installation and first runs

Rincewind requires Python 3.11 or newer. To install it with `uv`, clone the repository and create a virtual environment. These examples launch winds in uniform gas and in a cooling flow selected by its sonic radius.

```sh
git clone https://github.com/dfielding14/rincewind.git
cd rincewind
uv venv --python 3.12
uv pip install -e .

.venv/bin/python -m rincewind.wind --conductivity 1e-5 --out output/uniform.npz
.venv/bin/python -m rincewind.wind --sonic .1 --rin .05 --rsrc 1 --rout 100 --vc 1 \
    --amplitude 1 --cutoff .0158113883008419 --mdot 1 --pdot 0 --power 10 --out output/flow.npz --history
```

Use consistent code units with $T=P/\rho$ and $\gamma=5/3$. The defaults are 256 shells, $0.01\le r\le 3$, $t_{\rm end}=1$ and 50 output intervals. Choose a domain large enough to contain the forward shock.

Both `rincewind.wind` and `rincewind.bubble` require `--out` and append `.npz` if omitted. Add `--history` to write a per-step `.hst` file beside the archive. The commands refuse to replace either requested file unless you pass `--overwrite`.

### Before a long GPU run

Install the [JAX build for the compute node](https://docs.jax.dev/en/latest/installation.html) in the same environment. Run this short launch test **on the allocated node** to check device selection, double precision, conduction and parcel tracking.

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
print(run["q"].dtype, run["steps"][-1], run["seconds"], abs(run["residual"]).max(axis=0))
PY
```

Then run `.venv/bin/python -m unittest tests/test_checkpoint.py` on the same node. It kills a wind, continues it in a new process and compares it with an uninterrupted run bit for bit. Set `TMPDIR` to a folder on Ceph to test the file system too.

Time a run through shell formation before estimating the cost of a survey. The launch test alone skips the expensive radiative phase. The solver holds snapshots in host memory and writes the archive when the run finishes. Use [`--checkpoint`](#continuing-a-stopped-run) for any run that could outlast its job. At high resolution, start with modest `frames`. Reducing the snapshot count preserves the checks for parcel events at every mesh synchronization.

## Dimensionless winds

[The dimensionless driver](rincewind/bubble.py) runs one case at a time. Its three positional arguments are

$$
S=\frac{R_{\rm sonic}}{R_\star},\qquad
\mathcal E=\frac{\dot E_{\rm w}}{\dot M_{\rm cf}v_{\rm circ}^2},\qquad
\mathcal V=\frac{v_{\rm w}}{v_{\rm circ}}.
$$

We set $R_\star=v_{\rm circ}=\Lambda(T_{\rm vir})=1$, $r_{\rm in}=0.05R_\star$, $r_t=100R_\star$ and $T_{\rm vir}=v_{\rm circ}^2/2$. The gas cools with $\Lambda=(T/T_{\rm vir})^\alpha$ down to $10^{-1.5}T_{\rm vir}$. The default slope is $-2/3$. Once the steady flow fixes $\dot M_{\rm cf}$, the wind supplies

$$
\dot M_{\rm w}=\frac{2\mathcal E}{\mathcal V^2}\dot M_{\rm cf},\qquad
\dot p_{\rm dir}=f_p\dot M_{\rm w}v_{\rm w},\qquad
\dot E_{\rm th}=(1-f_p^2)\dot E_{\rm w}.
$$

The default $f_p=0$ injects all the power as heat. Set `--fp 1` to inject all of it as kinetic energy. To reproduce the transonic figure, use

```sh
.venv/bin/python -m rincewind.bubble 10 30 8 --n 256 --end 2.1 --frames 80 \
    --diffusivity 5e-5 --spitzer 2e-4 --saturation .3 --inflow-cells 1 \
    --field-cells 2 --cooling-cells 8 --out output/inflow.npz
uv pip install matplotlib
.venv/bin/python examples/profiles.py --inflow
```

The driver saves one archive per invocation. Use a different `--out` for each run. For a wind-off control set $\mathcal E=0$, keeping the inflow, cooling, transport and output times the same. In Python, `bubble` accepts the numerical options of `simulate`, including `history` for a per-step file.

```python
from rincewind.bubble import bubble, compare

# A continuously driven wind that turns around and falls back.
settings = dict(sonic=4, speed=2, fp=1, alpha=0, end=6, frames=120, n=192)
wind = bubble(energy=10, **settings)
control = bubble(energy=0, **settings)
excess_radiation, ambient_momentum_change = compare(wind, control)
```

`compare` subtracts the control's cumulative radiation and the change in its radial momentum. The wind run counts only the ambient mass in each cell, $p_{\rm amb}=\sum_i (m_i-m_{\rm w,i})v_i$. This measures momentum still on the grid. Gravity, pressure forces and gas crossing the boundaries all contribute to its evolution. Excess radiation can exceed the injected energy if the wind changes how much gravitational energy the inflow releases.

### Continuing a stopped run

Add `--checkpoint DIR` to `rincewind.bubble` (`checkpoint` in Python) to save the full solver state at every output. If the job stops, repeat the same command. It reads the finished outputs and computes the rest, so an interruption costs only the current output interval. On the same CPU the result matches an uninterrupted run bit for bit. This has not been checked on a GPU.

* **Use one folder per run.** The driver refuses to continue with other options, other code or another JAX version, and names what changed. Only one job can write to a folder at a time. After a node crash, allow a few minutes for Ceph to free the folder. These runs cannot write a `--history`.
* **If outputs are hours apart,** add `--checkpoint-minutes 15` to save between them too. An interruption then costs about 15 minutes at most. You can change or drop this option when you repeat the command.
* **To extend a run,** raise `--end` and `--frames` in proportion, so the output interval stays the same. Pass `--overwrite` or a new `--out`.
* **To see a run in progress,** repeat its command with an `--end` it has already passed, `--frames` reduced in proportion and another `--out`.
* **If an output is missing or damaged,** the driver recomputes it if it was the last one. Otherwise it stops and names the file. Delete every later output to continue from there.

Each output takes about 4 MB for 65,536 cells and 1,600 parcels.

### Following the same gas with and without a wind

Use `--parcels 1200 12` to sample 1,200 equal ambient masses out to $12M_0$, where $M_0=\dot M_{\rm cf}R_\star/v_{\rm circ}$. Each label is the midpoint of a mass interval. [The tracker](rincewind/parcels.py) finds its radius by summing the ambient mass inward of each face and adding the ambient mass already accreted. Wind injection therefore leaves the labels unchanged. This relies on spherical shells retaining their order. Check entry times before matching gas supplied at the outer boundary.

To reproduce the three pairs, run this from the repository root. The plotting script needs Matplotlib, `dbfplot` and LaTeX.

```sh
.venv/bin/python - <<'PY'
from pathlib import Path
import numpy as np
from rincewind.bubble import bubble

folder = Path("output/parcels")
folder.mkdir(parents=True, exist_ok=True)
for tag, alpha in [("m23", -2/3), ("flat", 0.), ("p12", .5)]:
    for name, power in [("wind", 30.), ("control", 0.)]:
        run = bubble(10., power, 8., alpha=alpha, n=256, end=3., frames=240,
                     diffusivity=5e-5, inflow_cells=1, field_cells=1, cooling_cells=8,
                     parcel_edges=np.linspace(0., 12., 1201))
        np.savez_compressed(folder/f"{tag}-{name}.npz", **run)
PY
.venv/bin/python examples/parcel_plots.py
.venv/bin/python -m study.parcel_peaks output/parcels/*.npz
```

`bubble` takes mass edges in units of $M_0$. The archive and the lower-level `simulate` use code masses. [The plots](examples/parcel_plots.py) show matched temperatures, first cooling within $0.75R_\star/v_{\rm circ}$ of shock passage, and the masses that cool or delay accretion. The last comparison counts a parcel as delayed if it has accreted in the control and remains outside the wind source.

View the 256-cell examples for [parcel temperatures](examples/parcel_histories.png), [cooling versus $\chi_{\rm fs}$](examples/parcel_efficiency.png) and [the fate of swept gas](examples/parcel_fates.png). These are pilot calculations. Check for gaps in the shock passage times across adjacent mass labels and compare the jump speed with the motion of the front as resolution increases.

[Parcel peaks](study/parcel_peaks.py) selects initially cold parcels that crossed the shock and never entered the source. It reports their mass, the mass that reached $T_{\rm vir}=v_{\rm circ}^2/2$, and the mass-weighted means of $r_{\max}-r(0)$ and $u_{\max}=T_{\max}/(\gamma-1)$. The two maxima are measured independently over the run. The accreted mass includes all ambient gas that reached the sink, even outside the sampled parcel range.

* At every accepted mesh synchronization we check for shock passage and crossings of $1.5T_{\rm cut}$. A heating and cooling cycle within a single synchronization can be missed. `crossing_time`, `crossing_parcel` and `crossing_direction` give time, zero-based parcel index and sign ($+1$ heating, $-1$ cooling). `parcel_t_cold` includes gas already cold at entry. `parcel_t_post` records the first downward crossing after the shock. Missing times are NaN.
* [The shock finder](rincewind/shock.py) looks for persistent compression in ambient gas with a pressure jump and supersonic upstream flow in the shock frame. The gas behind may be colder than the inflow, since fast cooling or strong diffusion can remove the shock's heat at once. The finder infers speed from mass conservation. Use `shock_radius` for this front. The history file retains its density proxy. `parcel_shock_*` stores conditions at first passage. `T_pre` samples the inflow beyond the layer that conduction changes and `T_post` the gas just behind the jump. $J=t_{\rm cool,post}/t_{\rm cool,pre}$ and $\chi_{\rm fs}=t_{\rm cool,post}V_{\rm fs}/R_{\rm fs}$ use the predicted adiabatic jump for hot upstream gas. Only outward shocks have $\chi_{\rm fs}$.
* [The parcel cuts](rincewind/diagnostics.py) call a parcel hot before its shock if `parcel_shock_T_pre` exceeds $1.5T_{\rm cut}$ and it had not already been cold for $0.003R_\star/v_{\rm circ}$. The order of the two events is not enough, because gas can shock and cool in the same step.
* Snapshots give `parcel_r`, `parcel_T`, `parcel_rho` and cumulative specific radiation and entropy changes (`parcel_e_rad`, `parcel_dlnK_rad`, `parcel_dlnK_cond`). These integrals sample the cell containing the parcel at the end of each synchronization. They are estimates near steep gradients. Cooling through the temperature threshold can also result from expansion.

### Does the grid follow a stalled wind?

For $\alpha=0$, $\mathcal V=2$ and no heat transport, compare a 192-cell moving mesh with a 384-cell stationary one. The table gives the first maximum of the half-wind radius in units of $R_\star$. Both winds remain on throughout the calculation.

| $S$ | $\mathcal E$ | $f_p$ | $t_{\rm end}v_{\rm circ}/R_\star$ | Moving | Fixed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.1 | 4 | 0 | 10 | 1.16 | 1.15 |
| 4 | 10 | 1 | 6 | 1.70 | 1.65 |

In the first case the bubble retreats into the source and emerges again. In the second, the wind contact first returns to $R_\star$ at $t v_{\rm circ}/R_\star=5.56$ and $5.33$, respectively. At turnaround the net outward ram and pressure forces are smaller than the weight of the shell. The cold shell contains both wind and halo gas. Its mass centroid and the half-wind radius need not coincide.

## Check the installation

Run `.venv/bin/python examples/validate.py` to check heat fluxes and reproduce the uniform radiative shell from launch. Between $t=0.5$ and $0.7$ the mean contact and forward-shock powers are approximately 0.143 and 0.309 for unit injected power. The 2% tolerance checks reproducibility at 128 cells. The second check follows a continuously driven shell through turnaround and back into the source, requiring the moving face to remain within one cell of the exterior contact. Physical convergence needs a resolution study.

## Wind source

The source cells are fixed between `rin` and `rsrc` (default 0.04). By default we use $\lfloor N/4\rfloor$ logarithmically spaced cells with `--sonic` and $\max(2,\lfloor N/32\rfloor)$ uniform cells otherwise. They receive mass, outward radial momentum and gas energy at constant rates per unit volume. The integrated rates are `--mdot .01 --pdot .14 --power 1`. The injected material has

$$
v_{\rm inj}=\dot p/\dot M,\qquad
L_{\rm th}=L-\dot p^2/(2\dot M)\ge0.
$$

Set `--pdot 0` for purely thermal driving. Uniform gas has a reflecting inner edge. Cooling flows allow accretion through the inner edge. The flux crossing `rsrc` emerges from the solution and can differ from the source rates because of storage, pressure forces, gravity and cooling. A passive mass fraction marks injected gas. All gas in a shell shares one temperature and one cooling law.

## Ambient gas

* Without `--sonic` the gas starts at rest with `--rho0 1 --p0 .0025`, gravity is off and the outer edge is transmissive. The default ambient temperature is at the cooling cutoff. Hotter initial gas can cool.
* With `--sonic`, specify the sonic radius. The potential is a singular isothermal sphere with circular speed `--vc 1`, truncated at $r_t=$ `rout`. Inside, $\Phi=v_{\rm circ}^2[\ln(r/r_t)-1]$. Outside, $\Phi=-v_{\rm circ}^2 r_t/r$. The grid excludes $r=0$.

For the inflow, we solve the steady equations before switching on the wind and conduction,

$$
4\pi r^2\rho v=-\dot M_{\rm in},\qquad
v\frac{dv}{dr}=-\frac{1}{\rho}\frac{dP}{dr}-\frac{v_{\rm circ}^2}{r},\qquad
v\frac{d\ln(P/\rho^\gamma)}{dr}
=-(\gamma-1)\frac{\rho^2\Lambda(T)}{P}.
$$

During evolution the outer reservoir supplies the derived mass flux and the initial outer entropy. The interior supplies the pressure. Gas moving outward at the outer face can leave the grid.

### Sonic radius and wind-off controls

We integrate both ways from the regular accreting sonic point and shoot for $B(r_t)=0$, where $B=v_r^2/2+\gamma P/[(\gamma-1)\rho]+\Phi$. This finite-radius condition fixes the inflow rate, stored as `inflow`. The sonic point can lie below `rin` for a fully subsonic grid. When the supersonic gas reaches $T_{\rm cut}$, the continuation is isothermal, with compressional heating radiated at the cutoff. A regular solution need not exist for every cooling curve or sonic radius.

```sh
.venv/bin/python -m rincewind.wind --no-wind --sonic 1 --rin .05 --rsrc 1 --rout 100 \
    --vc 1 --amplitude 1 --cutoff .0158113883008419 --n 128 --end 10 --out output/control.npz
.venv/bin/python examples/steady.py --sonic 1 --n 128
.venv/bin/python examples/steady.py --sonic 1 --n 128 --alpha=-0.6666666666666666
```

`--no-wind` sets all three injection rates to zero. The grid stays fixed while gas flows through it. Its default spacing is logarithmic. Supersonic gas exits freely at the inner face. For subsonic accretion a Riemann solve against the steady inner state supplies the incoming acoustic characteristic. The sink cannot inject gas.

For a wind-off inflow we reconstruct perturbations about the steady profile and integrate its radial force from the momentum flux difference. For a single power law the steady shell luminosity is $L_i=\dot M_{\rm in}(B_{i+1/2}-B_{i-1/2})$. We transfer this part of the advected power from the hydro step to the cooling step. In hot cells $L_i$ sets the volume quadrature for $\rho^2\Lambda$, including the cell crossing the cutoff. For a nonzero slope we evaluate the net heating and cooling at the midpoint of each thermal half-step. In cold cells the available thermal energy limits the loss. The two steps conserve energy together. The reference profiles are never copied back over the evolving gas.

`examples/steady.py` checks both the unperturbed solution and a 1% isobaric density pulse centered at $20R_\star$. The example uses $\Lambda=(T/T_{\rm vir})^\alpha$ above $T_{\rm cut}=10^{-1.5}T_{\rm vir}$, with $T_{\rm vir}=v_{\rm circ}^2/2$ and $\alpha=0$ by default. The default duration is twice $t_{\rm adv}=\int_{r_{\rm in}}^{r_t}dr/|v_r|$. Use `--sonic` values 0.025, 0.1, 1, and 10 with $R_\star=v_{\rm circ}=1$. The first is subsonic throughout the grid. The second crosses inside the source region. The last two cool to the cutoff inside the grid. Long runs of the example save snapshots without a per-step history.

The roundoff balance applies to fixed-grid, nonconducting controls with a single power law. Preserving a steady profile does not guarantee that the grid resolves a displaced cooling layer. Powered winds and multisegment tables use the exact piecewise cooling update below.

## Mesh and contact

**Measured contact.** The outermost downward crossing of a wind mass fraction of one half defines $R_{\rm cd}$, interpolated between shell centroids. The saved `contact` is NaN without a crossing. A crossing inside $R_\star$ does not identify an external bubble.

The central moving face $c$ (index `n//2`) follows the gas at this crossing. To correct for numerical drift, it also moves toward the measured position over two local cell crossing times,

$$
w_c=v_{\rm cd}+\mathrm{clip}\left(\frac{R_{\rm cd}-c}{\tau},-a,a\right),
\qquad a=|v_{\rm cd}|+c_s,\qquad \tau=2\Delta r/a.
$$

This velocity can reverse sign. During launch and fallback we keep a buffer of $0.05\min(R_\star,r_t-R_\star)$ outside the source. Without an exterior crossing the face returns to this buffer. The other faces stretch on either side of $c$ and relax toward a quartic grading with equal spacing on both sides of the contact. Fluxes use the exact swept volumes. When [thermal refinement](#resolving-a-cold-interface) is active, a cooling layer can take priority over the material contact.

**Stationary reference.** Set `--fixed` on a powered wind and omit `--field-cells`. The exterior grid is logarithmic in a cooling flow and uniform in a static atmosphere. The source, boundary conditions and hydrodynamic update are the same as for a moving run. Check the actual widths near the contact and forward shock. A fixed grid with more total cells can still be much coarser at the interface.

**Ambient inflow.** Set `--inflow-cells` ($N_{\rm in}$) to concentrate faces where the initial inflow reaches $T_{\rm cut}$. This works with moving and stationary grids, even without conduction. Hot profiles that never reach the cutoff keep their usual mesh. At the cutoff radius $r_c$ we request

$$
\Delta r \simeq \frac{|v_r| T_{\rm cut}}{N_{\rm in}(\gamma-1)\rho\Lambda(T_{\rm cut}^+)}.
$$

We distribute extra faces across $0.94$–$1.22\,r_c$ with tapered edges to accommodate a displaced front. The band is anchored to the initial inflow. As the moving mesh overtakes it, the extra concentration fades. Once a cold shell forms, its two tracking faces and the postshock cooling region take priority. At most 60% of the available cells go to the band. If $r_c$ falls inside the fixed source, we instead borrow $\lfloor N/8\rfloor$ cells from the free wind to preserve the inner accretion resolution. The total cell count stays fixed, so check the achieved spacing in `edges`.

A cold radiative shock can have a velocity jump much larger than its sound speed. We bound the PLM velocity slope so each face satisfies $(v_f-v_i)^2/2\le P_i/[(\gamma-1)\rho_i]$. This changes the reconstruction without adding heat or clipping the conserved energy.

## Cooling and conduction

The radiative energy loss per volume is $\rho^2\Lambda(T)$. Use `--amplitude 3 --exponent 0 --cutoff .0025` for $\Lambda=A T^\alpha$ above the cutoff, or `--amplitude 0` to disable cooling in a uniform run. Alternatively, pass `--table file.dat` with two whitespace-separated columns of increasing positive temperatures and positive rates. Each interval is a power law. The final slope extends to higher temperatures. Cooling stops at the first temperature and never heats colder gas. Each isochoric cooling step integrates through all crossed intervals.

Three additive heat transport terms are available. Each defaults to zero. With $T=P/\rho$, the flux is

$$
q=-(\kappa+\rho D)\,\partial_r T+q_{\rm Sp},\qquad
q_{\rm cl}=-\kappa_0 T^{5/2}\partial_r T.
$$

* `--conductivity` supplies $\kappa$, either a constant or a function of $(T,v_r,r)$ in Python.
* `--diffusivity` supplies $D$ in length squared per time, in the [El-Badry et al. convention, equation 21](https://academic.oup.com/mnras/article-pdf/490/2/1961/30194823/stz2773.pdf#page=6) $\kappa_{\rm mix}=\rho\mathcal R D$ with $\mathcal R=1$ in code units. The temperature diffusivity at fixed density is $(\gamma-1)D$. To reproduce runs made with the earlier $\rho c_pD_{\rm old}$ definition, set $D=2.5D_{\rm old}$.
* `--spitzer` supplies $\kappa_0$ in code units, including any suppression factor. By default $q_{\rm Sp}=q_{\rm cl}$. The face flux uses the integral of $\kappa_0 T^{5/2}$ between the two cell temperatures.

Add `--saturation` for $\phi=0.3$, or `--saturation 0.1` to choose $\phi$. We use the [smooth saturated flux prescription](https://www.aanda.org/articles/aa/pdf/2007/05/aa5236-06.pdf#page=3) with the hotter cell supplying the isothermal sound speed $\sqrt T$ and density,

$$
q_{\rm Sp}=\frac{q_{\rm cl}}{1+|q_{\rm cl}|/q_{\rm sat}},\qquad
q_{\rm sat}=5\phi\rho T^{3/2}.
$$

We add the mixing and Spitzer fluxes. Only the Spitzer term is limited. In Python use `diffusivity=5e-5, spitzer=2e-4, saturation=.3` for the combined model. Omitting either coefficient disables its channel. Set `saturation=0` for classical transport.

A custom background conductivity can also be supplied directly.

```python
import jax.numpy as jnp
from rincewind.physics import Cooling
from rincewind.wind import simulate

curve = Cooling([.0025, .5, 1., 4.], [1., 3., 3., 1.])
run = simulate(mdot=.01, pdot=.14, power=1., cooling=curve,
               conductivity=lambda T, v, r: 1.e-5 * jnp.sqrt(T))
print(run["contact"][-1], run["radiated"][-1])
```

### One hydro timestep

The solver uses operator splitting. With $h=\Delta t/2$, the application order is

$$
C(h)\ \to\ D(h)\ \to\ H(\Delta t)\ \to\ D(h)\ \to\ C(h),
$$

where $C$ radiates, $D$ conducts and $H$ advances hydro, mesh motion, gravity and injection. Each thermal operation changes internal energy at fixed shell mass, volume and velocity.

**Gravity.** Each cell carries $E_{\rm gas}+M\Phi$. A mass flux through a face carries the potential energy at that face. Subtracting the change of $M\Phi$ at the moving centroid gives the power $W$ available to the gas. Gravity should do kinetic work $v_r F_g=W$. In a cold supersonic shell a small quadrature error can consume all the internal energy. Where a cell spans more than a local pressure scale height we limit the excess $v_rF_g-W$ to the thermal energy divided by $\Delta r/|v_r|$. This changes the momentum source only, preserves the conservative energy flux and adds no heat floor.

**Cooling.** Within an interval $\Lambda=A T^\alpha$, write $b=(\gamma-1)\rho A$. The exact solution of $dT/dt=-bT^\alpha$ satisfies

$$
T_1^{1-\alpha}=T_0^{1-\alpha}-(1-\alpha)b h
\quad(\alpha\ne1),\qquad
T_1=T_0 e^{-b h}\quad(\alpha=1).
$$

If a shell reaches a table break, the solver subtracts the time to the break and continues down the table. The energy removed is $m_i(T_0-T_1)/(\gamma-1)$. Time variation of density and heat exchange during cooling are sources of splitting error.

**Conduction.** For shell heat capacity $C_i=m_i/(\gamma-1)$, the heat equation is

$$
C_i \frac{dT_i}{dt}=\sum_{j=i\pm1}G_{ij}(T_j-T_i).
$$

For the background and mixing terms, the face conductance is the spherical area divided by the sum of the two half-shell resistances per unit area. A zero coefficient on either side insulates that channel. We add the Spitzer conductance at the face. Both ends of the domain are insulated. Each [SDIRK2](https://tmap8.inl.gov/docs/PRs/292/site/source/timeintegrators/LStableDirk2.html) stage solves a tridiagonal system for all shell temperatures, with diagonal weight $1-1/\sqrt{2}$. For callable or Spitzer conductivity, an implicit predictor supplies the midpoint temperature for both stages. The integrated Spitzer transfer is also capped conservatively if the stage-averaged gradient exceeds the predicted limit.

## Adaptive timesteps

The scheduler recomputes a limit for every moving shell at each synchronization. The wave limit is

$$
h_i=C_{\rm CFL}\frac{\Delta r_i}{c_i+\max(|v_i-w_{i-1/2}|,|v_i-w_{i+1/2}|)}.
$$

Each shell also retains a thermal limit from its last accepted step. If the largest fractional temperature change in any cooling or conduction half step was $f_i$, the next proposal is bounded by $0.045\,\Delta t_i/f_i$. We reject changes above 5%. The source speed $\sqrt{2L/\dot M}$ bounds the innermost step. Steps end at requested snapshot times.

The fine region follows cells whose combined limits are within a factor of two of the shortest. Once a compressed cold layer forms, it also covers the swept shell and wind contact. The compiled interior spans half the grid with redistribution and one third otherwise. Five overlap cells on each side separate the flux cuts from the collapsed predictor cell. The source and physical boundaries remain on the exterior grid.

* If the region fits and the exterior can advance at least three times longer, the exterior takes a step of at most 16 initial fine timesteps. The patch recomputes its own constraints during that interval.
* Otherwise the entire grid takes a single shared step. This includes small grids, widely separated short-step regions and retries after a failed synchronization.

The exterior predictor temporarily replaces the patch interior with one cell. It preserves the gas energy when evaluating the potential at the new centroid. Fine guard states interpolate between the old and predicted exterior states. Both levels follow the same face paths and use the physical truncation radius $r_t$. Only the physical outer face sees the inflow reservoir.

At synchronization, integrated fine fluxes replace the predictor fluxes at both cuts, including conductive heat, potential energy and wind mass. The fine solution replaces all overlapping cells. A failed synchronization discards the entire tentative update and its history rows.

## Output and conservation

The Python return value and the CLI's compressed NumPy archive have the same keys. Read a run with `a = numpy.load("output/flow.npz")`. The first axis of each history is time, including the initial state.

| Key | Meaning |
| --- | --- |
| `t`, `edges`, `contact` | Times, shell faces and measured contact radius |
| `sonic`, `inflow`, `fixed` | Sonic radius (NaN for uniform gas), derived accretion rate, and stationary-grid flag |
| `field_cells`, `cooling_cells` | Requested cells per cold-edge Field length and local cooling length through the postshock layer. Zero Field target disables the two shell trackers |
| `inflow_cells`, `inflow_cut` | Requested inflow resolution and initial cutoff radius (NaN if disabled or absent) |
| `diffusivity`, `spitzer`, `saturation` | El-Badry diffusivity, Spitzer normalization and saturation parameter |
| `q` | Density, radial velocity, pressure and wind mass fraction |
| `U` | Shell mass, radial momentum, gas plus potential energy and wind mass |
| `injection`, `source` | Three wind rates and four integrated source rates including injected potential energy |
| `cooling`, `conductivity` | Cooling knots and rates (empty if off), and a constant or the label `callable` for a user function |
| `outward`, `force`, `radiated` | Cumulative net outward boundary fluxes, geometry plus gravity impulse, and total radiated energy |
| `shell_radiated` | Cumulative energy radiated by each moving shell, summed over both source half steps |
| `cfl`, `thermal_peak` | CFL number and the largest accepted fractional temperature changes from cooling and conduction |
| `thermal_limit`, `subcycle_enabled` | Thermal rejection threshold and whether the solver may advance a fine region separately |
| `seconds`, `advance_seconds` | Total advance time and cumulative advance time at each output, including history writes and excluding setup and snapshot diagnostics |
| `inner_flux`, `launch_flux` | With `face_budgets=True`, cumulative fluxes toward increasing radius at the sink and powered source edge. Recover the outer boundary integral as `outward + inner_flux`. Only powered winds have `launch_flux` |
| `residual`, `steps`, `substeps`, `retries` | Four budget errors and cumulative counts of synchronizations, accepted fine steps and rejected trials |

The residual is $\sum_i[U_i(t)-U_i(0)]-t\,\mathrm{source}+\mathrm{outward}-(0,\mathrm{force},-\mathrm{radiated},0)$. Radiation includes the ambient cooling flow. It cannot by itself measure wind energy retention.

To find the radiating cells, use `numpy.diff(a["shell_radiated"], axis=0)`. Each difference belongs to a moving shell over that output interval. A snapshot can show gas at the cutoff after it radiated. The shell losses record that energy even though the instantaneous cooling rate has dropped to zero.

## Timestep history

On either command line, `--out output/flow --history` writes `output/flow.npz` and `output/flow.hst`. Without `--history`, any existing history file is left untouched. In Python, pass `history="output/flow.hst"` to `simulate` or `bubble`. The Python API opens that path for writing, replacing any previous history. Use `--frames` to set the number of snapshot intervals independently of the history.

```python
from rincewind.history import read_history

h = read_history("output/flow.hst")
s = h[h["level"] == 0]
luminosity = s["dE_rad"] / s["dt"]
energy_radiated = s["dE_rad"].sum()
```

**Use level 0 for whole-domain sums.** It contains one row per accepted global step or synchronization. Level 1 resolves each accepted substep inside the moving patch, excluding guard cells. Those losses already contribute to level 0. Adding both levels double counts the patch. Rejected trials and discarded predictors leave no records.

| Columns | Meaning over the recorded region |
| --- | --- |
| `t`, `dt`, `level` | End time, step duration and time level |
| `lo`, `hi` | Cell range `[lo, hi)` covered by this row |
| `dE_rad` | Energy radiated during this step, summed over both cooling half steps |
| `dE_cd`, `dE_fs` | Contact and forward-shock contributions. The remainder is background cooling |
| `E_th`, `E_kin`, `p_r` | End-of-step thermal energy, kinetic energy and radial momentum |
| `R_cd`, `R_fs` | Half-wind tracer radius and outer face of the last ambient-dominated cell with $\rho>1.1\rho_0$ |
| `M_cold` | Ambient mass in all swept, ambient-dominated cells with $\rho>4.1\rho_0$ and $T<1.2T_{\rm cut}$ |

For a cooling flow, $\rho_0$ is the initial steady profile evaluated at the current cell radius. The forward-shock radius is a compression proxy. The mesh, timestep scheduler and history use the same cold shell. Outside the wind source, locate the most compressed ambient-dominated cell with $\rho>4.1\rho_0$ and $T<1.5T_{\rm cut}$. Include contiguous cells satisfying the same density and temperature criteria even when most of their mass comes from the wind. This keeps the divider inside cold gas during shell formation.

The cooling split bisects that band in radius. The contact band extends inward from the temperature drop by half the distance from that drop to the shock. The shock band ends at the shock, excluding cooling in the upstream halo. Classification uses the end of each recorded step. Missing crossings and unresolved partitions are NaN. The total loss is always recorded.

Each file starts with one ASCII line of space-separated column names followed by little-endian float64 rows. The solver writes batches of about 4,096 rows and flushes at snapshots. Call `read_history` again to map newly completed rows during a run.

## Resolving a cold interface

Set `--field-cells` and `--cooling-cells` (`field_cells` and `cooling_cells` in Python) to follow both fronts with a fixed cell count. For example, the fast-cooling run uses

```sh
.venv/bin/python -m rincewind.wind --n 128 --conductivity 1e-5 --cfl .175 \
    --field-cells 1 --cooling-cells 4 --end .7 --frames 700 --out output/fast.npz
```

After the run, plot the six snapshots from `output/fast.npz` with the commands below. The script writes `output/profiles.png` and uses the published figure’s `dbfplot` style when available.

```sh
uv pip install matplotlib
.venv/bin/python examples/profiles.py
```

The central face initially follows the wind tracer. When the swept density peak exceeds $4.1\rho_0$ and its cooling time drops below the age, the mesh concentrates around that peak. Once a cold shell has hot gas on both sides, two faces independently follow its $1.5T_{\rm cut}$ crossings. The inner face follows the temperature drop from the bubble, which can move relative to the wind tracer. The second follows the temperature rise into the shocked ambient gas. The mesh keeps approximately $N/10$ cells between them with fine spacing at both ends. A limit on their closing speed protects the intervening cells during rapid collapse.

The inner spacing $h_F$ targets $\lambda_{F,\mathrm{edge}}/N_F$ using the hot-side pressure and the cooling rate just above the cutoff,

$$
\lambda_{F,\mathrm{edge}}=\frac{\sqrt{\kappa(T_{\rm cut})T_{\rm cut}^3/\Lambda(T_{\rm cut}^+)}}{P_{\rm hot}}.
$$

The Field estimate uses the combined conductivity at the cold edge, including the Spitzer limiter evaluated with the local gradient. At every synchronization, each cell between the outer cold edge $r_b$ and the shock gets its own cooling length. With upstream state $(\rho_1,v_1)$, the mesh estimates the local shock-frame speed from steady mass conservation,

$$
\ell_i=\frac{\rho_1|v_i-v_1|}{\max(\rho_i-\rho_1,0.1\rho_1)}
\frac{T_i}{(\gamma-1)\rho_i\Lambda(T_i)},\qquad
h_i=\max\left(h_F,\min\left[\frac{\ell_i}{N_c},\frac{2(R_{\rm fs}-r_b)}{N_{\rm layer}},h_F+\frac{2.5(r_i-r_b)}{N_c}\right]\right).
$$

The outer mesh relaxes toward equal increments of $\int dr/h_i$. Here $N_{\rm layer}$ is the cell budget between the cold edge and the shock. The width limit keeps a hot, slowly cooling shocked region sampled even when $\ell_i$ is very long. The spacing grows gradually away from the cold edge. The floor $h_F$ limits the timestep cost when the advective cooling length becomes very short. If the requested cell count exceeds the layer's share of the mesh, the solver scales the spacings up together and keeps a buffer ahead of the shock. Check the achieved $\ell_i/\Delta r_i$ and warm-layer width when assessing convergence. For a resolution sweep, scale both targets with the total cell count.

The wind source and outer boundary stay fixed. Both concentrations move through the ordinary swept-face fluxes with no restart or remap.
