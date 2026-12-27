[Rincewind](../README.md) · [Manual](README.md)

# Cold clouds in a time-dependent wind

Can a cloud gain speed even as it loses mass? Hot gas condensing onto a cloud brings momentum. Stripped gas leaves at the cloud's speed. Both processes can operate at once, so the net mass change alone tells you little about the acceleration.

Pass `clouds` to [`simulate`](../rincewind/wind.py) to evolve both phases on the same radial mesh. The local exchange laws follow [Fielding & Bryan (2022), §3](https://doi.org/10.3847/1538-4357/ac2f41). The hot phase uses the usual [gas equations](physics.md) and can itself cool. The cloud population has its own velocity and a fixed internal temperature. Omitting `clouds` gives the single-fluid calculation.

## Choose a model and an observation

- Keep the default rates below, try a [different exchange law](cloud-laws.md) or [supply a Python function](cloud-api.md). All use the same transfer of momentum, energy and tracer mass.
- [Launch several cloud sizes](cloud-sizes.md) and let each class accelerate separately.
- Follow [splits and mergers between bins](cloud-bins.md) with independent masses and velocities. Optionally evolve the [mixing area](cloud-area.md).
- With a single launch mass, allow [fragmentation and coagulation](population.md) to change the cloud number at fixed total mass.
- Predict [absorption profiles](absorption.md) or [emission as a function of radius and velocity](emission.md) from a saved frame. Compare [rates inferred from the blue wing](inference.md) with the actual cold mass flux through the grid.

Both phases use the same [flow tube](geometry.md) when you set `geometry`. Check which [projections](projections.md) the area law permits. You can also switch on [turbulent heat transport](turbulence.md). Its evolved gas variance is separate from `f_turb`, which sets the mixing speed at each cloud surface.

## Launch clouds

```python
from rincewind.clouds import Clouds
from rincewind.wind import simulate

model = Clouds(mdot=.002, velocity=.3, mass=1.e-7, temperature=.0025)
run = simulate(clouds=model, n=64, end=.01, frames=4)
print("Cold mass on the grid", run["cold_U"][-1, :, 0].sum())
print("Largest sampled cloud volume fraction", run["cloud_filling"].max())
print("Final combined budget errors", run["residual"][-1])
```

`Clouds.mdot` is the total cold mass supplied per unit time, independent of the hot wind rate `simulate(mdot=...)`. Each cloud starts with mass $m_0$ (`mass`), nonnegative radial speed `velocity` and $T_c=P/\rho_c$ (`temperature`, in speed squared). The number injected per unit time is $\dot M_c/m_0$. The source is uniform per unit volume from `launch_inner * rsrc` to `launch_outer * rsrc`, by default $R_\star$ to $4R_\star/3$. This region must lie inside the grid when injection is on. Each shell receives its share from its exact volume of overlap with the region at the midpoint of the step.

The grid starts without clouds. To seed it, pass `cold_profile=profile` to `simulate`. The function `profile(r)` receives shell centers and returns an array of shape `(n, 2)` with **shell-averaged** cold mass density and signed radial velocity. Initial clouds also have mass $m_0$. Set `mdot=0` in `Clouds` to evolve just this population. Initial and injected clouds have zero stellar wind mass fraction. Mass transferred later carries the donor's wind fraction.

## Command line and checkpoints

Both `python -m rincewind.wind` and `python -m rincewind.bubble` accept `--clouds MDOT VELOCITY MASS TEMPERATURE` in the same units as the Python interface. To change the condensation and shredding coefficients, add `--cloud-areas F_COOL F_MIX`. For example, `--cloud-areas 0 2` keeps shredding and drag while disabling condensation.

The `bubble` driver can [save and resume](running.md) the coupled state, including the cloud population, timestep limits and cumulative budgets.

```sh
python -m rincewind.bubble .1 50 5 --n 32 --clouds .001 .3 1e-5 .01 \
    --end .03 --frames 3 --checkpoint output/cloud-restart --out output/cloud-short.npz
python -m rincewind.bubble .1 50 5 --n 32 --clouds .001 .3 1e-5 .01 \
    --end .05 --frames 5 --checkpoint output/cloud-restart --out output/cloud-long.npz
```

Repeat an interrupted command to resume it. To extend a run, keep the output interval and all model parameters fixed and choose a new archive name, as in the second command. In Python, pass `checkpoint="output/cloud-restart"` to `bubble`. The optional `checkpoint_minutes` timer also saves between outputs. Omit `cold_profile` because callback functions cannot be recorded in the setup. Resume in place on the original grid, or [branch from a numbered checkpoint](running.md#refining-a-checkpoint) onto a finer grid.

These short runs end before the wind tracer defines a contact, so the command prints `nan` for its radius. The printed `radiated` is the diffuse gas loss. The archive also records `mix_radiated`.

## When do clouds grow?

A shell of volume $V$ holds cold mass $M$ and effective cloud count $N$, which may be fractional. It represents identical spheres of mass $m=M/N$ moving at one velocity $u$. Pressure balance with hot gas of density $\rho$, velocity $v$ and pressure $P$ gives

$$
T_h=P/\rho,\qquad \rho_c=P/T_c,\qquad \chi=\rho_c/\rho,\qquad
R_c=\left(\frac{3m}{4\pi\rho_c}\right)^{1/3}.
$$

The internal density $\rho_c$ sets the cloud radius. The ratio of the shell-averaged density $M/V$ to $\rho_c$ gives `cloud_filling`. **Check that this fraction stays much smaller than one.** The solver warns if a saved frame reaches 0.1 and reports the time and cell of the largest sampled fraction. This is an early warning chosen to help diagnose a breakdown of the approximation. A value above one is unphysical. The check does not change the evolution and can miss peaks between outputs. The gas solver assigns the full volume to the hot phase. Pressure balance is instantaneous. With [several launch masses](cloud-sizes.md), each class has its own mean size and velocity in the shell.

Let $w=v-u$ and $v_{\rm turb}=f_{\rm turb}|w|$. Evaluate the [cooling law](physics.md) at $T_m=\sqrt{T_hT_c}$ and $\rho_m=P/T_m$. Compare the mixing time to the cooling time in that layer (equation 29),

$$
t_{\rm cool,m}=\frac{P}{(\gamma-1)\rho_m^2\Lambda(T_m)},\qquad
\xi=\frac{R_c}{v_{\rm turb}\,t_{\rm cool,m}},\qquad
\alpha=\begin{cases}1/2 & \xi<1,\\1/4 & \xi\ge 1.\end{cases}
$$

Write the cloud crushing time as $t_{\rm cc}=\sqrt{\chi}R_c/|w|$. Equations 33 and 35 give the gross growth and shredding rates for the whole shell,

$$
G=\frac{3 f_{\rm turb}f_{\rm cool}M}{t_{\rm cc}}\xi^\alpha,\qquad
L=\frac{3 f_{\rm turb}f_{\rm mix}M}{t_{\rm cc}},\qquad
\dot M=G-L .
$$

The defaults `f_turb=.1`, `f_cool=2`, `f_mix=2` and `c_drag=.5` follow the journal article. With equal area factors, $\xi>1$ gives net growth and $\xi<1$ gives net shredding. The [preprint](https://arxiv.org/abs/2108.05355) uses $1/3$ for both area factors, reducing both gross rates by a factor of six at fixed gas and cloud properties.

For a cloud-crushing model with the same drag and shredding laws, set `f_cool=0`. To isolate drag, set `f_turb=0`. The hot gas retains its own cooling law in either case.

Growth, shredding and drag stop when $T_h\le T_c$ or $w=0$. With `cooling=None` or $T_m$ at or below the cooling cutoff, only growth stops. Both temperature comparisons treat a relative excess up to $10^{-10}$ as equality to allow for roundoff in pressure recovery. Gas cannot condense into new clouds in an empty shell. When $M/N$ falls to or below `destroy_fraction` (default $0.01$) times $m_0$, the remaining mass, momentum, energy and wind mass return to the gas and the count is set to zero.

## Where do momentum and energy go?

The signed drag force on the clouds (equation 21) points along $w$. During local exchange,

$$
F=\tfrac12 C_{\rm drag}\rho N\pi R_c^2 w|w|,\qquad
\frac{d(Mu)}{dt}=Gv-Lu+F,\qquad
M\frac{du}{dt}=Gw+F .
$$

The hot phase receives the opposite momentum change. Define specific enthalpy $h_i=\gamma T_i/(\gamma-1)$ and $B_i=h_i+v_i^2/2+\Phi$, where $v_h=v$ and $v_c=u$. The stored cloud energy is $E_c=MB_c$. Enthalpy includes the pressure work of transferring mass. Including the local potential energy of that mass, equations 25 and 26 give the exchange contribution to hot energy and the power radiated by the mixing layer,

$$
\dot E_h=-G B_h+L B_c-uF,\qquad
\dot E_{\rm mix}=G\left(h_h-h_c+\frac{w^2}{2}\right),\qquad
\dot E_h+\dot E_c=-\dot E_{\rm mix}.
$$

Drag dissipates relative kinetic energy into the hot gas. The mixing layer radiates the excess enthalpy and relative kinetic energy of the condensing gas. Even at $G=L$, the clouds can accelerate and the layer can radiate.

To recover the local mass-loading limit of [Nguyen & Thompson (2021), §2](https://arxiv.org/pdf/2108.07343#page=3), neglect growth and drag and let the stripped material have negligible speed and enthalpy. The gas gains mass at $L/V$ per unit volume with no added momentum or mechanical energy. Its bulk speed drops and the lost kinetic energy heats it. Nguyen & Thompson prescribe the loading profile. Here $L/V$ depends on the evolving cloud population.

## Transport and budget checks

The [JAX solver](../rincewind/multiphase.py) brackets a gas and cloud transport step with two half-steps of exchange. Each half-step evaluates the rates at a predicted midpoint. For either phase, let primes denote the end of the exchange. The donor velocity and wind fraction are averaged with weights $\sqrt M$ and $\sqrt{M'}$. For velocity this gives the exact kinetic energy change

$$
v_* = \frac{\sqrt M v + \sqrt{M'}v'}{\sqrt M + \sqrt{M'}},\qquad
\Delta K = v_*\Delta(Mv)-\frac{v_*^2}{2}\Delta M .
$$

The gas loses the cloud energy gain plus the mixing radiation computed with the difference of the two averaged velocities.

Gas, thermal and cloud timestep limits apply on a single grid, either fixed or moving, without subcycling. `step_fraction` (default $0.1$) caps a fractional change estimate for gross mass transfer, damping of relative velocity and hot internal energy per half-step. `exchange_peak` records the largest accepted estimate so far. For pure condensation the [temperature limit](cloud-events.md) prevents growth from cooling the donor below the cloud temperature when the law remains active down to that temperature. A failed check rolls back both phases and halves the step. Parcel tracking and step history are unavailable with clouds. [Face and moving budgets](outputs.md#account-for-cold-clouds) include transfer from the clouds to the diffuse gas. The separate cold budget covers the full domain.

[Cloud transport](../rincewind/cold_flow.py) is pressureless. First-order upwind fluxes use each donor's velocity relative to the moving face. Streams on both sides can cross a face in one step. Gravity kicks bracket two-stage Runge–Kutta transport (SSPRK2). Open boundaries supply no clouds. A closed inner wall reflects them.

`contact` locates the outermost downward crossing of a 50% stellar wind mass fraction in the gas. Strong mass loading can dilute this tracer until the crossing retreats or disappears (`NaN`), even as the swept shell expands. The moving mesh follows this tracer, so check its resolution near the shell. `rincewind.bubble.compare` rejects coupled runs and `study.analyze` skips them because their single-fluid diagnostics omit cloud momentum and mixing radiation.

The [usual outputs](outputs.md) `q` and `U` describe the gas. `cold_U` has shape `(frames+1, n, 5)` and columns $(M,Mu,E_c,MX_c,N)$, where $X_c$ is the stellar wind mass fraction in clouds. [`rates`](../rincewind/clouds.py) returns instantaneous shell rates `grow`, `loss`, `drag` and diagnostics `radius`, `chi`, `xi`, `tcc`, `tcool`. To inspect the last snapshot, reconstruct the cooling law from the saved table.

```python
from rincewind.clouds import rates
from rincewind.physics import Cooling

table = run["cooling"]
cooling = Cooling(*table.T) if len(table) else None
local = rates(run["q"][-1], run["cold_U"][-1], model, cooling)
print("Total rates of condensation and shredding", local.grow.sum(), local.loss.sum())
```

For multiple bins use `cold_classes` in place of `cold_U`. If the model follows [mixing area](cloud-area.md), also supply `surface=run["cloud_surface"][-1]`. See [local exchange](cloud-api.md) for additional inputs, including ambient turbulence and the cell volumes required to compute merger rates.

The following totals accumulate from the start of the run.

| Output | Meaning |
| --- | --- |
| `cold_injected`, `cold_outward` | Cloud source and net loss through both boundaries in the order of `cold_U`, including potential energy |
| `cold_force`, `drag_impulse` | Impulses on clouds from gravity and wall reflection, and from drag, respectively |
| `cloud_grown`, `cloud_shed`, `cloud_dissolved` | Mass condensed, stripped and returned at destruction, respectively |
| `cloud_destroyed` | Effective number removed by dissolution |
| `cloud_collision_loss`, `cloud_projection_loss` | Kinetic energy lost in physical mergers and numerical velocity averaging in [mass bins](cloud-bins.md). Both enter the energy balance. |
| `cloud_fragmented`, `cloud_coagulated` | Number gained through breakup and lost to mergers, respectively |
| `hot_exchange` | Net change to the gas from cloud interactions, in the order of `U` |
| `radiated`, `mix_radiated` | Energy radiated by the diffuse gas and by the mixing layer, respectively |
| `cold_merged` | Kinetic energy lost when cloud streams are averaged, including numerical diffusion |
| `cold_gravity_error` | Signed energy discrepancy between discrete gravitational work and the change in potential energy |

`hot_residual` and `cold_residual` check each phase in the order of `U` and `cold_U`, including cloud count in the latter. `residual` checks combined mass, radial momentum, energy and wind mass. Its energy balance adds both radiation terms, all three kinetic losses and `cold_gravity_error` to the change on the grid and the net boundary loss, then subtracts the energy injected into both phases. A small residual alone does not imply accurate cloud transport. Check the stream averaging loss and gravity error separately and repeat at higher resolution if they are appreciable.

## A resolution check in a cooling halo

The following moving-grid example uses the [dimensionless halo units](physics.md) of `bubble`. The cloud mass rate is in those units directly. It is independent of the accretion rate that sets the hot wind power.

```python
from rincewind.bubble import bubble
from rincewind.clouds import Clouds

model = Clouds(mdot=.001, velocity=.3, mass=1.e-5, temperature=.01)
for n in (32, 64, 128, 256):
    run = bubble(sonic=.1, energy=50., speed=5., clouds=model, n=n, end=.5, frames=4)
    print(n, *(run[k][-1] for k in ("contact", "mix_radiated", "cold_merged", "cold_gravity_error")))
```

| Cells | Gas contact radius | Mixing radiation | Stream averaging loss | Gravity error |
| ---: | ---: | ---: | ---: | ---: |
| 32  | 1.2731 | 0.005818 | 0.00003879 | −0.00004113 |
| 64  | 1.3163 | 0.006727 | 0.00004149 | −0.00002206 |
| 128 | 1.3332 | 0.007169 | 0.00003651 | −0.00001153 |
| 256 | 1.3399 | 0.007386 | 0.00003207 | −0.00000597 |

The change in mixing radiation approximately halves with each doubling of the cell count, consistent with first-order spatial convergence for this example. Stream averaging also includes mixing of newly injected clouds with existing clouds and need not vanish with refinement. A separate [one-shell test](../tests/test_multiphase.py) checks second-order convergence in time for smooth exchange. These checks do not establish convergence through cloud destruction or in a highly mass-loaded flow.
