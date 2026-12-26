[Rincewind](../README.md) · [Manual](README.md)

# Reading a wind calculation

A cold shell can contain gas that cooled in the inflow, gas that cooled behind the shock and wind ejecta. First check that the energy and momentum budgets close. Then follow the same ambient mass through a wind and a control to see which gas cooled earlier. A temperature drop alone can also come from expansion.

## Inspect a snapshot

Run the Python blocks in order from the repository root. Start with `output/fast.npz` from [the first run](getting-started.md). The compressed archive has the same keys as the dictionary returned by [`simulate`](../rincewind/wind.py) or [`bubble`](../rincewind/bubble.py). Here $N$ counts shells and $n_t$ counts snapshots, including the initial state.

| Array | Shape | Contents in code units |
| --- | --- | --- |
| `t`, `contact` | $(n_t,)$ | Time and outermost downward crossing of wind mass fraction $1/2$. A missing crossing gives NaN. |
| `edges` | $(n_t,N+1)$ | Radii of the shell faces at each output |
| `q` | $(n_t,N,4)$ | Density, radial velocity, pressure and wind mass fraction |
| `U` | $(n_t,N,4)$ | Shell mass, radial momentum, gas plus gravitational potential energy and wind mass |
| `shell_radiated` | $(n_t,N)$ | Cumulative radiated energy in each moving shell |
| `radiated` | $(n_t,)$ | Sum over all shells |
| `outward`, `residual` | $(n_t,4)$ | Net boundary flux integrals and budget errors in the order of `U` |
| `force` | $(n_t,)$ | Radial impulse from the change in cross-sectional area and from gravity |

```python
import numpy as np

with np.load("output/fast.npz") as a:
    t, x, U = a["t"], a["edges"], a["U"]
    rho, v, P, wind = a["q"][-1].T
    T = P / rho
    losses = np.diff(a["shell_radiated"], axis=0)
    radiated = a["radiated"]
    print(t[-1], a["contact"][-1], T.min(), T.max())
    i = losses[-1].argmax()
    print("Faces of the brightest shell in the last interval", x[-2:, i:i+2])
    np.testing.assert_allclose(losses.sum(axis=1), np.diff(radiated), atol=1e-12)
```

At the cutoff a shell can have zero instantaneous emissivity after radiating most of its heat. The difference between outputs retains that energy. Locate shell $i$ between faces $i$ and $i+1$ at **both** ends of the interval. Gas can cross moving faces, so a shell index follows a region of the mesh. A [parcel label](#follow-the-same-ambient-gas) follows ambient mass.

An archive from [checkpoint refinement](running.md#refining-a-checkpoint) contains only the finer profiles, beginning at the absolute time `t[0]` of the split. `parent_n` and `parent_sha256` identify the original resolution and checkpoint. Steps, radiative losses, boundary integrals and parcel events include the coarse history. Wall time and conservation residuals start at the split. The first shock sample is masked until the finder confirms a shock on the new grid. If a shell is already present at the first snapshot, use the parent run to date its formation.

## Close the budgets

Each component of `outward` is the time integral of the outer flux minus the inner flux. Accretion removes mass from the domain and contributes **positively** to `outward[:, 0]`. Write $E$ and $p_r$ for the sums of columns 2 and 1 of `U` over the grid and $\Delta$ for changes since the first snapshot. The [discrete balances](../rincewind/wind.py) give

$$
\begin{aligned}
\Delta E &= \Delta t\, S_E - \Delta E_{\mathrm{outward}} - \Delta E_{\mathrm{rad}}, \\
\Delta p_r &= \Delta t\, S_p - \Delta p_{\mathrm{outward}} + \Delta I_{\mathrm{geom+grav}}.
\end{aligned}
$$

`injection` gives the mass, direct radial momentum and mechanical energy supplied per unit time. `source` gives the four rates in the order of `U`. Its energy rate $S_E$ includes the potential energy of the injected mass. The pressure term in `force` lets a purely thermal wind with $S_p=0$ give the gas outward radial momentum.

```python
with np.load("output/fast.npz") as a:
    total = U.sum(axis=1)
    error = total - total[0] - (t-t[0])[:, None] * a["source"] + (a["outward"]-a["outward"][0])
    error[:, 1] -= a["force"]-a["force"][0]
    error[:, 2] += radiated-radiated[0]
    np.testing.assert_allclose(error, a["residual"], atol=1e-12)
    print("Maximum absolute errors", np.abs(error).max(axis=0))
    print("Radiated / injected", (radiated[-1]-radiated[0]) / ((t[-1]-t[0]) * a["injection"][2]))
```

By $t=0.7$ the wind has supplied $0.700$ energy units and the gas has radiated $0.291$, or about 42%. Compare each error with the terms in its balance. A small error relative to the energy of the halo can still be large compared with the energy supplied by a weak wind.

**How much power leaves the source?** With `face_budgets=True` in Python, `inner_flux` integrates flux toward increasing radius at the inner boundary. Recover the outer integral as `outward + inner_flux`. Powered winds also save `launch_flux` at `rsrc` with the same sign convention.

Use `np.diff(a["launch_flux"][:, 2]) / np.diff(a["t"])` on such an archive for the mean power crossing the source edge, including enthalpy, kinetic and potential energy, and conduction. [`source_balance`](../rincewind/diagnostics.py) checks mass, energy and wind mass inside that edge and returns the radiative losses there.

### Account for cold clouds

With [clouds](multiphase.md), `U` describes only the diffuse gas, even where it has cooled. Add the change in `hot_exchange` to the supply side of each diffuse-gas balance above. The cold phase has its own injection, boundary fluxes and signed exchange. `hot_residual` and `cold_residual` check the phases separately. `residual` now checks the combined mass, momentum, energy and wind mass.

| Array | Shape | Contents in code units |
| --- | --- | --- |
| `cold_U` | $(n_t,N,5)$ | Cold mass, momentum, energy including cloud enthalpy and potential, wind mass and effective cloud count |
| `hot_exchange` | $(n_t,4)$ | Cumulative signed changes to the diffuse gas from cloud exchange, in `U` order |
| `cold_exchange` | $(n_t,5)$ | Cumulative signed changes to the clouds, in `cold_U` order, including changes in count from destruction, fragmentation and coagulation |
| `mix_shell_radiated`, `mix_radiated` | $(n_t,N)$, $(n_t,)$ | Cumulative mixing radiation per moving cell and its sum over cells |
| `cold_merged`, `cold_gravity_error` | $(n_t,)$ | Kinetic energy lost by averaging cloud streams and the signed gravitational work error, both separate from radiation |
| `launch_hot_exchange` | $(n_t,4)$ | Diffuse-gas exchange inside the source edge, saved for powered winds with face budgets |

Positive exchange adds to a phase. Mass, momentum and wind mass exchange cancel between phases. The energy entries sum to `-mix_radiated`. The solver computes `cold_exchange` from that balance and the changes in count, then checks it against the cloud inventory. The total physical radiation in an interval is the change in `radiated + mix_radiated`. When balancing just the diffuse gas, `hot_exchange` already accounts for mixing radiation. `source_balance` includes `launch_hot_exchange` automatically.

With [turbulent transport](turbulence-models.md), condensing gas takes its share of the hot Mach variance and eddy length out of the diffuse phase. Shedding and dissolution return gas with both scalars set to zero. This dilutes the specific scalars of the remaining gas, even when growth and shedding balance. The scalars have no separate energy reservoir.

This short wind calculation gives the mean power emitted in each moving cell over each output interval.

```python
from rincewind.clouds import Clouds
from rincewind.wind import simulate

w = simulate(n=32, rho0=.01, end=.01, frames=2, clouds=Clouds(.002, .3, 1.e-7, .0025))
dt = np.diff(w["t"])
power = np.diff(w["shell_radiated"] + w["mix_shell_radiated"], axis=0) / dt[:, None]
print("Total power per interval", power.sum(axis=1))
```

Each row integrates over the trajectory of the cell during the interval. A fixed radial aperture can cut through moving cells. Use their edges at both outputs when estimating how much power falls inside it.

## Follow moving boundaries

For a powered wind, add `--moving-budgets` to either command or pass `moving_budgets=True` to `simulate` or `bubble`. This also enables the source and boundary integrals. Use `face_budgets=True` alone for the wind-off control. The [budget reader](../rincewind/budgets.py) returns **integrals over successive output intervals**. Divide by `dt` for rates.

This small cooling-flow example exercises the diagnostics at modest resolution.

```sh
.venv/bin/python -m rincewind.bubble 10 10 8 --n 192 --end 1.5 --frames 120 \
    --diffusivity 1e-3 --inflow-cells 1 --field-cells 1 --cooling-cells 8 \
    --precursor-cells 1 --parcels 256 16 --moving-budgets --out output/wind-with-budgets.npz
```

```python
import numpy as np
from rincewind.budgets import check_budgets, region_budget

with np.load("output/wind-with-budgets.npz") as a:
    print(check_budgets(a))
    shell = region_budget(a, "shell")
    hot = region_budget(a, "hot")
    ok = shell["persistent"]
    print("Ambient mass gain rate", (shell["ambient"] / shell["dt"])[ok])
    print("Conductive power into the inner shell face",
          (shell["inner"]["heat"] / shell["dt"])[ok])
```

The shell follows the contiguous cold, dense cells selected by the [mesh](../rincewind/mesh.py). The hot region extends inward from the shell through contiguous subsonic wind with wind fraction above $1/2$ and $T\ge1.5T_{\rm cut}$. The contact region extends from the source edge to the face at the outermost downward crossing of wind fraction $1/2$ outside the source. Its radius can differ from the interpolated `contact`. A missing region has zero width. The contact can persist without a cold shell.

Transfers are positive toward larger radii at **both** faces. For each region the changes satisfy

$$
\Delta M = M_{\rm inner}-M_{\rm outer},\qquad
\Delta E = E_{\rm inner}-E_{\rm outer}-E_{\rm rad}.
$$

Mass is split into wind and ambient gas. Energy includes thermal, kinetic and gravitational energy. Each face's energy integral includes conductive heat, pressure work, transported kinetic and potential energy, and a remainder called enthalpy that includes numerical diffusion. The work and kinetic split is approximate during HLLE fallback. Check `hlle_fraction` for its time fraction. `check_budgets` reports the maximum absolute discrepancy across snapshots for total mass, wind mass and energy, scaled by the wind mass or mechanical energy injected over the full run. It checks the regions and every source-to-face inventory against the independent launch integrals.

With clouds these regions still track **diffuse gas only**. `region_budget` returns an interval array `hot_exchange` in `U` order. Add column 0 to the right side of the mass equation and column 2 to the energy equation. `check_budgets` and the hot `retention_proxy` include these sources automatically. The turbulent heat flux, when enabled, contributes to the heat at each boundary.

At each accepted synchronization the solver integrates through the moving faces at the previous indices, using the fine fluxes on a subcycled patch. Radiation belongs to cells between those indices. It then locates the boundaries again and accounts for cells gained or lost at that instant. For an advancing outer face the added cells enter with a negative outward transfer and positive $P\,\Delta V$ work. The `sweep_*` entries isolate this change of index and are already included in each transfer. Check them before interpreting inward ambient transfer at the inner shell face as evaporation. Look for sustained exchange with a resolved front, outward heat supply and returning enthalpy.

Use `persistent` to exclude intervals with a missing region, formation, disappearance or disjoint replacement. For the hot region, `fed` also requires adjacent supersonic outward wind at every accepted synchronization in the interval. This is a proxy for a reverse shock. Where both checks pass, `retention_proxy` gives $(\Delta E_{\rm th}+W_{\rm outer})/(\dot E_{\rm w}\Delta t)$ from the flux balance. Elsewhere it is NaN. The [confinement criterion](../paper/wind.tex#L336-L398) compares this estimate of $f_b$ with $\dot M_{\rm sh} v_c^2/(2\dot E_{\rm w})$ using **all** shell mass. Apply it only near force balance at nearly fixed radius with a pressure-supported bubble of nearly uniform pressure and steady exterior stress. It predicts the change in force there. An inward net force can already be driving fallback.

The raw arrays use five faces in order of source edge, hot inner edge, shell inner edge, shell outer edge and tracer contact. The contact can lie on either side of a shell edge. All transfers, losses and counts are cumulative from launch.

| Array | Shape | Columns or meaning |
| --- | --- | --- |
| `moving_faces` | $(n_t,5)$ | Instantaneous face indices into `edges` |
| `moving_content` | $(n_t,5,6)$ | Instantaneous source-to-face mass, wind mass, total, thermal, kinetic and potential energy |
| `moving_ale` | $(n_t,5,8)$ | Moving mesh mass, wind mass, hydro energy including potential, work, kinetic and potential energy, HLLE duration, conducted heat |
| `moving_sweep` | $(n_t,5,6)$ | Transfers from index changes in the first six columns of the same order |
| `moving_radiated` | $(n_t,5)$ | Radiation between the source and each face |
| `moving_hot_exchange` | $(n_t,5,4)$ | With clouds, signed diffuse-gas exchange from the source edge to each face in `U` order. Both exchange half steps belong to the old face indices before the sweep. |
| `moving_resets` | $(n_t,3)$ | Interruptions for the hot region, shell and contact region |
| `moving_unfed` | $(n_t,)$ | Synchronizations without a hot region fed by supersonic wind |

## Read the timestep history

Add `--history` to the [first run](getting-started.md) to create `output/fast.hst` alongside the archive. When repeating a run, use a fresh output name or follow the [overwrite rules](running.md#shared-options). Omitting `--history` leaves any older history untouched. In Python, `history="output/fast.hst"` replaces that file. Checkpoint runs cannot write a history.

**Sum level 0 once.** Each accepted global step or synchronization includes the losses from the fine patch. Level 1 repeats the patch contribution in individual substeps, excluding guard cells. Adding the two levels counts the patch twice. The [integrator](numerics.md) discards rejected trials and predictor rows.

```python
from rincewind.history import read_history

h = read_history("output/fast.hst")
s = h[h["level"] == 0]
luminosity = s["dE_rad"] / s["dt"]
np.testing.assert_allclose(s["dE_rad"].sum(), radiated[-1], rtol=1e-10)
late = s[s["t"] > 0.5]
for key in ("dE_cd", "dE_fs"):
    print(key, late[key].sum() / late["dt"].sum())
```

Summing both levels here would give $0.581$ energy units, nearly twice the actual loss. The timesteps vary, so divide the sum of the losses by the sum of the durations. Between $t=0.5$ and $0.7$, the contact radiates about 14% of the injected power and the forward shock about 31%.

| History fields | Meaning over the recorded region |
| --- | --- |
| `t`, `dt`, `level`, `lo`, `hi` | End time, duration, time level and shell range `[lo, hi)` |
| `dE_rad`, `dE_cd`, `dE_fs` | Energy radiated over both cooling half steps, and the parts assigned to the contact and forward shock |
| `E_th`, `E_kin`, `p_r` | Thermal energy, kinetic energy and radial momentum at the end of the step |
| `R_cd`, `R_fs` | Half-wind radius and a compression proxy for the forward shock |
| `M_cold` | Ambient mass summed over all swept cells with $\rho>4.1\rho_0$ and $T<1.2T_{\mathrm{cut}}$ |

The [history writer](../rincewind/history.py) calls a cell swept when the wind fraction is below $1/2$ and $\rho>1.1\rho_0$ outside any active injection region. Here $\rho_0$ is the initial ambient density at the current radius. `R_fs` is the outer face of the last such cell. It is NaN if there are no swept cells or the last one reaches the outer edge of the recorded region. Compression can persist after a shock weakens. To measure a jump, enable parcel tracking with `rincewind.bubble --parcels` or pass `parcel_edges` to `simulate` in Python. This adds [`shock_radius`](#identify-the-forward-shock) and the other `shock_*` arrays to the archive.

The [shell finder](../rincewind/mesh.py) uses a wider temperature range than `M_cold`. It starts at the most compressed swept cell with $\rho>4.1\rho_0$ and $T<1.5T_{\mathrm{cut}}$ and includes contiguous cells passing those two cuts, even on the wind side.

The radiation split bisects this band in radius. The contact region extends inward from the inner cold edge by half its distance to the shock proxy. The shock region extends from the divider to the proxy. Losses elsewhere contribute to the total. The split uses the end-of-step state. Both parts are NaN unless the proxy is finite and the cold band starts beyond the first cell of the recorded region. Keep the total and flag these gaps. Even a single cold cell can give a finite split. Check its [resolution](validation.md) separately.

[`read_history`](../rincewind/history.py) maps complete little-endian float64 rows after one ASCII header. The writer flushes after batches of about 4,096 rows and at snapshots. Call `read_history` again to see new rows.

## Follow the same ambient gas

Use the [paired examples](examples.md) in `output/parcels`. The `bubble` option `--parcels 1200 12` places 1,200 labels at the midpoints of equal mass intervals from zero to $12M_0$, with $M_0=\dot M_{\mathrm{cf}} R_\star/v_{\mathrm{circ}}$. Python's `bubble` takes `parcel_edges` in units of $M_0$. The archive and `simulate` use code masses.

At each face the [tracker](../rincewind/parcels.py) adds the ambient mass already accreted to the enclosed ambient mass,

$$
m_{\mathrm{amb}}(r)=M_{\mathrm{amb,acc}}+\sum_{r_i<r}(m_i-m_{{\mathrm{w}},i}).
$$

Accretion transfers mass from the sum to the first term. Injecting wind changes both masses in the difference equally. This lets us follow a label as long as the spherical shells retain their order. Within a cell, enclosed mass varies linearly with $r^3$. Check `parcel_t_entry` in both runs before matching gas supplied at the outer boundary.

| Saved quantities | Sampling |
| --- | --- |
| `parcel_r`, `parcel_T`, `parcel_rho` | One value per output and label, NaN while absent |
| `parcel_e_rad`, `parcel_dlnK_rad`, `parcel_dlnK_cond` | Cumulative specific radiation and changes in $\ln K$ from radiation and conduction, with $K=P/\rho^\gamma$ |
| `parcel_r_max`, `parcel_T_max` | Independent maxima over all synchronizations |
| `parcel_t_entry`, `parcel_t_source`, `parcel_t_acc`, `parcel_t_exit` | First appearance, first entry inside the source, accretion and loss through the outer boundary |
| `parcel_t_shock`, `parcel_t_cold`, `parcel_t_post` | First shock passage, first time cold including entry, and first downward crossing strictly after passage |
| `crossing_time`, `crossing_parcel`, `crossing_direction` | All detected crossings of $1.5T_{\mathrm{cut}}$, with zero-based label index and sign $+1$ for heating or $-1$ for cooling |
| `ambient_accreted` | All ambient mass accreted through each output, including gas beyond the sampled labels |

Missing event times are NaN. The tracker checks each accepted synchronization. A complete heating and cooling cycle between checks can escape detection. The specific losses and entropy changes sample the cell containing the label at the end of each synchronization, which makes them uncertain near steep gradients. Check these changes before attributing a temperature drop to radiation.

## Identify the forward shock

Parcel tracking also saves `shock_*` at output times and `parcel_shock_*` at each label's first passage. The [shock finder](../rincewind/shock.py) looks for sharp velocity drops with pressure and density jumps in ambient gas. In the shock frame the upstream gas must be supersonic and the downstream gas subsonic. Rapid cooling can leave the downstream gas colder. The tracker requires the jump to persist across consecutive synchronizations and records NaN for missing detections.

A steep change in cell width can produce a second apparent velocity jump in the thermal precursor. Starting at the outermost candidate, the finder groups candidates where velocity and pressure both decrease continuously outward and takes the largest velocity drop across the sampling stencil. A plateau or reversal in either quantity separates the groups. Two physical shocks embedded in one continuous compression can still be mistaken for one.

Mass conservation across the jump fixes its speed. For local upstream and downstream states 1 and 2,

$$
\rho_1(V_{\mathrm{fs}}-v_1)=\rho_2(V_{\mathrm{fs}}-v_2)
\quad\Longrightarrow\quad
V_{\mathrm{fs}}=v_1+\frac{\rho_2(v_2-v_1)}{\rho_2-\rho_1}.
$$

Check `shock_speed` against the slope of `shock_radius` over consecutive detections. Look for gaps in `parcel_t_shock` between neighboring mass labels. During a single outward sweep, compare the integral of `shock_mdot` with the swept mass.

The reported `rho_pre`, `v_pre` and `T_pre` sample the inflow beyond the steep temperature gradient ahead of the front. This sample can lie farther upstream than the pair used to determine `shock_speed`. If the gradient never levels off, or the front would be subsonic in the gas beyond it, they describe the gas next to the jump. Both `mach` and `shock_mdot` use the reported upstream state. `T_post` samples the gas just behind the jump. The two [cooling estimates](physics.md#did-the-wind-hasten-cooling) use the **predicted adiabatic jump** before downstream losses,

$$
J=\frac{t_{\mathrm{cool,post}}}{t_{\mathrm{cool,pre}}},
\qquad
\chi_{\mathrm{fs}}=\frac{t_{\mathrm{cool,post}}V_{\mathrm{fs}}}{R_{\mathrm{fs}}}.
$$

$J<1$ means the jump shortens the cooling time. $\chi_{\mathrm{fs}}<1$ means cooling is faster than expansion. Both require $T_{\mathrm{pre}}>1.5T_{\mathrm{cut}}$. Only an outward shock has a defined `chi`.

The inflow has a steep gradient of its own where it cools. Just before the front leaves the cold gas, the sample already reports warmer gas up to 3% farther out. This affected at most $0.07M_0$ in the 256-cell examples. Use `parcel_t_cold`, as below, to tell whether a parcel had cooled.

For expanding $S=10$ winds, [`study.analyze`](../study/README.md) checks the upstream sample against the first saved inflow profile at the shock radius. Inspect the passages it records before interpreting the Mach number, mass flux, $J$ or $\chi_{\mathrm{fs}}$. Heat transport can move the cooling layer, so the initial profile is only a reference. It can be misleading for a stalling wind.

## Which hot parcels cooled?

Gas can shock and cool during the same step. Conduction can also change its temperature just ahead of the jump. The following time cuts use the units of `bubble`, where $R_\star=v_{\mathrm{circ}}=1$.

[`hot_inflow`](../rincewind/diagnostics.py) requires a recorded shock passage. It excludes a label if its first cold time precedes passage by **more than** $0.003R_\star/v_{\mathrm{circ}}$. A shocked label with no recorded cold time passes. The tolerance allows near-coincident events whose order is uncertain. Check how much mass lies in that interval before interpreting a small difference.

[`cooling_masks`](../rincewind/diagnostics.py) compares these hot arrivals at a common age of $0.75R_\star/v_{\mathrm{circ}}$ after passage. It requires finite `parcel_shock_chi`, coverage through that age and no source entry or outer exit by then. The numerator counts eligible labels whose **first** cold time is at or before that age, including cooling in the shock step. Using `parcel_t_post` would miss a crossing in that step.

```python
from rincewind.diagnostics import cooling_masks

with np.load("output/parcels/flat-wind.npz") as w:
    eligible, cooled = cooling_masks(w)
    dm = np.diff(w["parcel_edges"]) / w["inflow"]  # M0 for bubble
    mass = dm[eligible].sum()
    delay = w["parcel_t_cold"] - w["parcel_t_shock"]
    print("Eligible mass in M0", mass)
    print("Mass within 0.003 of passage", dm[eligible & (abs(delay) <= 0.003)].sum())
    print("Fraction cooled", dm[cooled].sum() / mass if mass else np.nan)
```

In this 256-shell example, $1.05M_0$ of the eligible $3.21M_0$ cooled, about 33%. Late arrivals drop out of both sums. Repeat at higher resolution and check the [validation tests](validation.md) before inferring a physical transition.

## Compare with a wind-off control

Set $\mathcal E=0$ with the same inflow, cooling law, transport and output times. [`compare`](../rincewind/bubble.py) subtracts the control's cumulative radiation and the change in its ambient radial momentum. For matched labels also verify the mass edges.

```python
from rincewind.bubble import compare

with np.load("output/parcels/flat-wind.npz") as w, np.load("output/parcels/flat-control.npz") as c:
    excess, dp = compare(w, c)
    np.testing.assert_array_equal(w["parcel_edges"], c["parcel_edges"])
    print("Excess radiation and ambient momentum change", excess[-1], dp[-1])
    swept = np.isfinite(w["parcel_t_shock"]) & np.isnan(w["parcel_t_source"])
    outside = w["parcel_r"][-1] >= w["rsrc"]
    delayed = swept & outside & (c["parcel_t_acc"] <= w["t"][-1])
    print("Delayed mass in M0", dm[delayed].sum())
```

The ambient momentum on the grid is $p_{\mathrm{amb}}=\sum_i(m_i-m_{{\mathrm{w}},i})v_i$. Subtracting each run's initial value removes small differences between the two starting meshes. Pressure, gravity and boundary fluxes all change this momentum. For matched refined runs, `dp` measures the change since the split. Use `excess - excess[0]` to measure radiation over the same interval.

The wind can change how much gravitational energy the inflow releases. The excess radiation can then exceed the injected mechanical energy. Measuring the power retained by the bubble requires the energy fluxes and pressure work at its moving boundaries.

The [parcel plots](../examples/parcel_plots.py) count delayed accretion when a swept parcel has accreted in the control and remains outside the wind source. At $t=3$ this amounts to about $2.5M_0$ in the same example. A parcel can cool and still have its accretion delayed.

[Parcel peaks](../study/parcel_peaks.py) selects initially cold parcels that crossed the shock and never entered the source. It reports their mass, the mass reheated to at least $T_{\mathrm{vir}}=v_{\mathrm{circ}}^2/2$, and the mass-weighted means of $r_{\max}-r(0)$ and $T_{\max}/(\gamma-1)$. The maxima can occur at different times.

## Run settings and performance

| Archive keys | Interpretation |
| --- | --- |
| `sonic`, `inflow`, `vc`, `rsrc`, `gamma`, `rho0`, `p0` | Sonic radius (NaN for uniform gas), steady inflow rate, circular speed, source radius, adiabatic index and uniform initial conditions |
| `energy`, `speed`, `fp`, `alpha` | Dimensionless wind power, wind speed, direct momentum fraction and cooling slope for `bubble` |
| `cooling`, `conductivity`, `diffusivity`, `spitzer`, `saturation` | Temperature and cooling-rate columns (empty when disabled), constant conductivity or the label `callable`, and heat transport coefficients |
| `fixed`, `field_cells`, `cooling_cells`, `inflow_cells`, `inflow_cut` | Fixed-grid flag, requested resolution of the Field and cooling lengths and the inflow, and initial cutoff radius (NaN if absent or disabled). Zero `field_cells` disables the two shell trackers. |
| `precursor_cells` | Requested cells per thermal precursor length. Zero or absent in older files means the separate shock refinement is off. |
| `cfl`, `thermal_limit`, `thermal_peak`, `subcycle_enabled` | CFL number, thermal rejection limit, peak accepted fractions for radiation and conduction, and whether fine steps are enabled |
| `steps`, `substeps`, `retries` | Cumulative counts of synchronizations, accepted fine steps and rejected trials |
| `seconds`, `advance_seconds` | Total advance time and cumulative seconds per output, including history writes and excluding setup and snapshot diagnostics |

The two entries of `thermal_peak` measure the largest fractions reached in any accepted thermal operation. The first is the energy radiated divided by the internal energy entering the cooling calculation. The second is $|\Delta T|/T$ from conduction alone. In a steady cooling flow advection can replace all the radiated energy while the temperature stays fixed.

> **A cold shell alone cannot tell us which gas the wind cooled.** Close the budgets, identify a persistent shock and compare the same ambient masses with and without the wind. Count only parcels followed to the chosen age and report where the shock or the ordering of events is uncertain.
