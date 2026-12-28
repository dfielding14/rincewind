[Manual](README.md) · [Analyze a saved wind](radiation.md) · [Cluster example](../examples/ionizing_cluster.py)

# Evolve a wind and its ionizing light

Start with a single spherical phase in `rincewind.radhydro`. Each shell carries moving gas and ion populations. The ions determine the opacity and emission. Absorbed light changes the populations, pressure and radial momentum. Does gas at $10^5$ K still contain the ions made in the much hotter injection region?

Use the [cloudy wind guide](radiating-clouds.md) to add cloud layers, dust, turbulent motions or transfer between phases. For an atmosphere already flowing toward the starburst, see [halo accretion](halo-accretion.md).

This solver uses **cgs units** and fixed shells by default. The [dimensionless bubble solver](running.md) has different initial conditions and mesh options. To calculate the ionization of a bubble without changing its trajectory, use the [archive reader](radiation.md).

For a wind whose cross section varies with height, see [ionizing light in a confined wind](radhydro-tube.md). You can also [launch from a disk](radhydro-tube.md#launch-from-a-disk) and include light from an identical opposite lobe.

For pressure-confined clouds, try [exchanging material through an ionized skin](cloud-skin.md).

## Start with hydrogen

For a new checkout with all the options in this guide use `git clone --branch physics/integrated https://github.com/dfielding14/rincewind.git`. If you already have the solver, keep your current checkout. Follow the [installation instructions](../README.md) in that directory.

Run `python examples/ionizing_cluster.py` from the repository root. A 50 pc star cluster injects mass, thermal energy and photons into gas initially at 8,000 K. At 0.5 Myr the peak speed is about 195 km/s and the peak temperature is $1.1\times10^6$ K. Try doubling the number of shells before interpreting the thin swept-up layer.

```python
from examples.ionizing_cluster import cluster, Myr, pc
from rincewind import radhydro

wind = cluster()
gas = wind.initial(nH=1., temperature=8000.)
gas = wind.advance(gas, .05*Myr)       # absolute time in seconds
wind.save(gas, "cluster.npz")
gas = wind.advance(wind.resume("cluster.npz"), .1*Myr)

profile = wind.profile(gas)
neutral = radhydro.columns(wind, gas, [50*pc])[0, 0]
light = radhydro.intensity(wind, gas, [0., 50*pc])
print(neutral, light["wind"].shape, wind.residuals(gas))
```

A call to `advance` allows 100,000 trials by default. Set `limit` to change that count. If it raises `radhydro.AdvanceError`, the exception’s `state` holds the last accepted step and can be saved.

Each call to `save` atomically replaces the named file. Use a separate path per wind. Restart requires identical source, geometry, plasma, options, solver code and JAX version. Changes to the shared solvers, radiation or grain code also invalidate a restart. Keep the same sequence of output times for exact step-by-step reproduction.

`hydrogen()` includes electron impact, photoionization and radiative recombination, with approximate Lyα, free–free and recombination emission. It assigns 40% of captures to the ground-state continuum. This demonstration has no metals. Use a tabulated plasma for quantitative spectra.

## Choose a physical experiment

| Mode | Reaction times | Light absorbed by the gas | Gas energy |
|---|---|---|---|
| `"nei"` (default) | Finite | Stars, background, optional wind light | Thermal, kinetic, gravitational and ionization energy |
| `"pie"` | Instantaneous ionization balance | Same sources | Records the cost of assigning equilibrium populations separately |
| `"cie"` | Instantaneous collisional balance | None | Per-ion losses or a supplied equilibrium cooling curve |

Set `self_light=False` in NEI or PIE to let wind photons escape without acting back on the flow. The emitting gas still loses their energy. When comparing the reaction times, hold the radiation sources, emission model and composition fixed between NEI and PIE. Check the change in stored ionization energy as well. NEI pays for this change from the gas energy. PIE records it separately. CIE also removes photoionization.

[The wind experiment of Sarkar, Sternberg & Gnat (2022)](https://doi.org/10.3847/1538-4357/ac9835) uses a 200 pc star-forming region, ten elements and evolving stellar inputs. Compare NEI, PIE and both with wind light. Their [public code and tables](https://gitlab.com/kartickchsarkar/pluto-neq-radiation) have ionization and recombination rates and stellar histories. The photoionized equilibrium routine in the [2021 release](https://gitlab.com/kartickchsarkar/pluto-neq-radiation/-/blob/d91d76b4a11453e2d781ff25670aef29c702631c/MINEq/comp_equil.c) treats an Auger absorption as a single ionization. To reproduce that choice, add `sigma2` to `sigma` before omitting `sigma2` in the PIE comparison. By default Rincewind uses the same branching in PIE and NEI.

See the [six winds and their oxygen columns](sarkar.md) for the numerical comparison and the two equilibrium cooling controls.

## Density, gravity and the source

Give `Wind` edges in cm and a source radius within the grid. Emission and injection are uniform per volume inside that radius, normalized to the specified totals. Put a cell face at the source edge. By default the gas reflects at the inner face and has zero-gradient outflow at the outer face. To supply fresh halo gas and accrete through the inner face, [set up a cooling flow](halo-accretion.md). Radiation crosses any empty central cavity. A function `potential(r)` supplies static gravitational potential energy per gram on both cells and faces. Choose the zero point to keep the magnitude of the potential small in cold, fast gas.

| Argument | Units and shape |
|---|---|
| `age` | Increasing source ages [s] |
| `mass`, `power` | Gas injection [g/s], thermal injection [erg/s]. Constant or one rate per age |
| `photons` | Stars [photons/s] in each group. Shape `(groups,)` or `(ages, groups)` |
| `background` | Incoming isotropic photon intensity [cm⁻² s⁻¹ sr⁻¹] in each group. Shape `(groups,)` or `(ages, groups)` |
| `injected` | Charge fractions of the ejecta, summing to one for each element. Defaults to the local charge distribution |
| `enrichment` | Multipliers of metal/H number ratios by atomic number for the hot source |
| `reservoir` | Gas profile function or `Reservoir(inner, outer, ions)`. Enables an inner sink and outer gas supply |
| `pressure_sink` | Set `True` to use the inner reservoir pressure at a [one-way outlet](halo-accretion.md#a-pressure-sink-at-the-inner-cutout). Default `False` |
| `screen` | Optional stationary absorption coefficient [cm⁻¹] with shape `(shells, groups)` |

All source histories share `age`. They are piecewise linear and constant beyond the first and last ages. Steps end at history knots and sample the stars and sky at the midpoint of each step. A scalar `photons` or `background` is repeated in **every** group.

For two groups, `age=[0., 1.e7]` and `background=[[0., 4.], [2., 0.]]` give `wind.background(5.e6)` equal to `[1., 2.]`. Use `wind.background(state.time)` for the incident sky seen by the snapshot rays. In a sphere the incoming rate per group is $\pi$ times this intensity times the outer surface area.

Initial hydrogen density $n_{\rm H}$ [cm⁻³], temperature [K] and radial velocity [cm/s] may each vary by shell. Supply `ions` to prescribe initial ionic fractions. Otherwise `wind.initial(..., time=t)` balances electron impact, recombination and the unattenuated background at age `t` and the chosen temperature. Stars, wind light and charge exchange enter on the first step.

The mass source normally injects **at rest**. `comoving=True` adds momentum $v\,dM$ and kinetic energy $v^2dM/2$ to the specified thermal power. This changes the wind solution and the total source power. `state.boost` holds the two additions. Both conventions charge the source for the potential and ionization energy of added mass.

### Change the composition of the hot ejecta

For a plasma containing oxygen and iron, `Wind(..., enrichment={8: 3., 26: .5})` triples O/H and halves Fe/H **by number** in the injected wind. These ratios include atoms seeded into grains. Hydrogen, helium and unlisted elements retain their ratios to one another. The atmosphere, reservoir and new clouds have the original plasma abundances. A cloud can acquire ejecta as it grows.

The mass injection rate stays fixed. Let $X_j$ be the plasma mass fraction of element $j$ and $r_j$ the input multiplier, one for unlisted elements. The ejecta mass fraction is

$$ X_{j,\mathrm{wind}} = X_j r_j / \sum_i X_i r_i. $$

In this example each gram contains slightly less hydrogen if the gain in oxygen mass exceeds the loss of iron. To prescribe mass fractions for selected metals, first multiply every unlisted fraction by the same factor so all fractions sum to one. Divide each selected metal’s mass enhancement by this common factor to obtain its input multiplier.

The solver transports ionic populations and grain masses. It reconstructs the total supply of each element at each face, subtracts the solids and distributes the rest over the ion stages. If this would remove more of a species than the cell holds, the flux uses the cell average. Reactions, radiation, temperature and the cooling trajectory of mixed material use the local composition. **Use the populations to infer abundances.** Stripping can return an enriched skin to the diffuse gas even though the wind tracer samples the whole cloud.

**Reading the output.** `fractions` gives ionic populations relative to the number of nuclei of that element in a reference gram. Values can exceed one. Use the same conversion for `wind.profile(state)` and `wind.phases(state)`.

~~~python
net = wind.inputs.plasma
q = wind.profile(state)
n = q["density"][..., None] * q["fractions"] * net.weight  # ions/cm³
ionized = n[..., 1] / q["nH"]                              # H II / all H
~~~

With a medium, `wind.phases(state)["elements"]` includes grains. Multiply it by `rincewind.radhydro.composition.mass_fractions(net)` to obtain grams of each element. Their sum should equal the mass in each shell and layer. When an ejecta multiplier differs from one, `state.element_out` gives cumulative signed exports in grams by boundary (inner, outer) and element, including clouds. Inflow is negative. `wind.residuals(state)["element_mass"]` compares remaining plus exported material with the initial supply and both mass sources.

Choose nonnegative multipliers for metals present in the plasma. He/H is fixed. Use per-ion emission in all three modes. A supplied `cie_curve` and the radiative sticking model for cloud collisions both assume fixed abundances and are incompatible with enriched ejecta. The [chemistry tests](../tests/test_radhydro_enrichment.py) compare an enriched flow with an independently prepared mixture. The [transport tests](../tests/test_radhydro_metal_transport.py) follow oxygen across a cloud surface.

## Follow the edge of the bubble

A cell that mixes dense swept gas with shocked wind can radiate away much of the wind's energy. In a bubble with a known initial interface, make that **one** surface move with the gas. In the cluster example, face 10 starts at the edge of the source.

```python
from examples.ionizing_cluster import cluster, Myr, pc

wind = cluster(material_face=10, focus=(60*pc, 95*pc, 12.), annuli=16)
gas = wind.advance(wind.initial(1., 8000.), .5*Myr)
print(gas.contact_radius/pc, wind.grid(gas).edge[10]/pc)
```

- Supply an interior edge index as `material_face`. Start the face at or outside the source. Shell 0 is between faces 0 and 1. Pressure and work cross the selected face. Its mass and ion fluxes are zero. If it retreats into the source, injection can add mass on both sides.
- By default the spacing outside the moving face contracts in proportion to the distance to the outer boundary. The optional `focus=(start, stop, factor)` gradually increases the ratio of last to first cell width on this side by `factor` as the face moves from `start` to `stop` [cm]. This concentrates cells just outside the selected face. Keep enough cells at the forward shock as well.
- For each state, use `wind.grid(state)` for cell edges and volumes. The grid in `wind.inputs` describes the initial conditions. With one material face, the pressure and velocity of the HLLC contact set the pressure work and change in enclosed volume at both stages of the gas update. For a strong expansion the solver can use the two-rarefaction pressure instead. A vacuum between the two sides is unsupported.
- The inner cells stretch as the bubble grows. Check how many still cover the source. For transport the solver splits the cell that straddles the source edge. This keeps stellar emission inside its true radius. For the gas, injected mass and heat still mix throughout that cell. Include the source radius in the sky grid, as the integer `annuli` option does.
- The solver samples the gravitational potential on the input grid and a 2,049-point radial grid. The gravity calculation accounts for the change in the potential at each cell's moving center.
- Choose instantaneous transport or [finite light travel time](#light-travel-time). A stationary screen requires fixed shells. Stop before the moving face reaches either boundary.

The chosen material surface always follows the same enclosed gas, apart from injection. It can separate from the first cold cell, a receding ionization front or the radius at which the wind fraction is 50%. Measuring the distance between these surfaces is useful. Compare both pressure and the number of cells that contribute most of the line flux when changing the grid.

### Let a layer compress with the gas

The swept gas can condense to much less than one cell width even if the wind boundary is at exactly the right radius. To follow this compression, give the first few ambient cells **their own moving surfaces**.

```python
import numpy as np
from examples.ionizing_cluster import cluster, Myr, pc

wind = cluster(material_face=11, material_cells=20, annuli=16)
start = wind.initial(1., 8000.)
end = wind.advance(start, .5*Myr)
layer = slice(11, 31)
np.testing.assert_allclose(end.U[layer, 0], start.U[layer, 0], rtol=1.e-12)
print("Narrowest swept cell [pc]", np.diff(wind.grid(end).edge)[layer].min()/pc)
```

Here face 11 starts at 55 pc. The next 20 cells keep their initial masses, as long as no mass is injected into them. They start 5 pc wide. By 0.5 Myr one is only about 0.042 pc wide. Face 31 moves with the gas. Leave at least one ordinary cell between it and the wall. `focus` now changes only the spacing **outside** face 31. `state.layer_edges` contains the positions of faces 12 through 31 and is saved in the checkpoint.

With `material_cells > 0` the solver [matches the pressure and speed on both sides](../rincewind/radhydro/riemann.py) of each material face, including the first one. It solves the shock or rarefaction relation for an ideal gas with $\gamma=5/3$. Use $P^{1/5}$ as the unknown. A rarefaction is linear in this variable, and the shock curve is convex. Starting above the root gives a fast Newton iteration. The original one-face solver remains the default.

Choose the layer by the **mass** the shock will sweep up. For initially stationary gas of uniform density $\rho_0$, let $R$ be the initial wind boundary and $R_s$ the largest shock radius of interest. The swept mass is about $4\pi\rho_0(R_s^3-R^3)/3$. An outer shock that leaves the marked mass can cool into an unresolved sheet. Gas that has already cooled into a single marked cell also stays in that cell. Subdivide the initial mass and rerun from launch to check the density, opacity and line flux. Very narrow cells can make the timestep short.

### Take short gas steps between radiation updates

For `material_cells > 0` and `medium=None`, try `material_substeps=8` if a thin layer has a sound crossing time much shorter than its cooling time. The default is 1. With a value of $N$, the solver multiplies the marked cells' wave crossing times by $N$ when scheduling the next radiation and chemistry update. The ordinary cells, injection, source ages, `max_step` and allowed thermal and charge changes still limit this interval. So does electron conduction, if enabled.

Within the interval, **all** cells advance together at the ordinary Courant limit. Each short step moves the faces, transports the ions, samples injection at its midpoint and records the boundary fluxes and pressure work. Shrinking cells can require more than $N$ steps. If $2N$ steps do not suffice, the solver discards the trial and halves the interval. `state.steps` counts accepted intervals and `advance(limit=...)` counts attempted intervals.

Radiation, chemistry and conduction respond to the gas at the end of the interval. During rapid compression or recombination, this delay can change the temperature or opacity even when the energy and photon budgets close. Compare the cold mass, temperature and ion columns at smaller $N$ or `max_step`.

### Test the cold mass before interpreting its spectrum

![At the wind boundary, one grid incorporates hot gas into the cold cell. A grid that follows fixed masses keeps most of this gas hot.](figures/shell-mass.png)

Restart two 320-cell simulations of a bubble inspired by J1416+1223 at 0.625 Myr. Height in this figure counts ambient mass outward from the wind boundary. In the left column the grid concentrates cells near the boundary. In the right column the first 120 swept cells keep their masses. By 1.125 Myr there are **3.28 and 0.627 million solar masses** below 30,000 K, respectively. A separate integration of the temperature and ion fractions of individual mass intervals predicts **0.627 million** using the measured pressure of the hot wind. In each run all this cold gas occupies a single cell.

![Pressure and light absorbed by two cooling layers in matched restarts with different numbers of cells](figures/shell-pressure.png)

Pressure provides a second check. For each fixed mass label $M$, infer the pressure gradient from the measured acceleration of the gas, the gravitational acceleration $-g$ and the radiation force per unit mass $a_{\rm rad}$.

$$
\frac{\partial P}{\partial M}
=-\frac{1}{4\pi r^2}\left(\left.\frac{\partial v}{\partial t}\right|_M+g-a_{\rm rad}\right).
$$

Start with the pressure at the wind boundary and integrate through the swept gas. Compare the resulting pressure with the thermal pressure in the same mass. The plot shows two matched restarts, one at 1.00 Myr and one at 1.375 Myr. At 1.10 Myr the inner cold gas needs nearly the full wind pressure. Following it with moving cells cuts the pressure shortfall from 88% to less than 1% on a 320-cell mesh. Behind the shock at 1.475 Myr, the gas needs only about one quarter of the wind pressure. With moving cells and subdivision of the cooling layer the shortfall here drops from 14% at 320 cells to 2.5% at 530.

Start following the gas **before it cools**. A later change of mesh can recover the pressure while retaining earlier errors in cold mass. Also check the width of the ionized layer. Even winds with nearly the same shell radius and Hα luminosity can differ greatly in their high-velocity emission. [Compare Hα and silicon in J1416](https://github.com/dfielding14/rincewind/blob/study/classy/study/classy/SHELL.md).

[Follow the same gas from its first shock](first-shock.md) to see how a shortage of cells at launch can produce a spurious pulse of fast Hα. The exercise also predicts when compression will make the time step very short.

## Atomic tables

`plasma(rates, emission)` accepts NumPy arrays. Order complete sets of ions by element and charge, H I, H II, He I, He II, He III and so on through the bare nucleus of each element.

| `rates` key | Shape | Meaning |
|---|---|---|
| `Z`, `abundance`, `atomic_weight` | elements | Atomic number, abundance by number relative to H, mass in proton masses. H comes first |
| `threshold` | ions | Energy [eV] to remove the next electron. Zero for a bare ion |
| `energy` | groups | Representative photon energy [eV], increasing |
| `logT` | temperatures | $\log_{10}(T/\mathrm K)$, increasing |
| `impact`, `recombination` | temperatures, ions | Rate coefficients [cm³/s] per electron and initial ion. Each reaction moves one stage |
| `sigma`, optional `sigma2` | ions, groups | **Disjoint** cross sections [cm²] ejecting one or two electrons per absorbed photon |
| `cx_ion`, `cx_rec` | temperatures, ions, 2 | Optional charge exchange [cm³/s] with H and He, in that order |
| `cx_heat_ion`, `cx_heat_rec` | ions, 2 | Optional heat [eV] per exchange. Remaining energy is radiated |
| `cx_emission_ion`, `cx_emission_rec` | ions, 2, groups | Optional [energy per exchange](thermal-capture.md) [erg] in each transported band. Radiation outside these bands escapes |

In charge exchange $X^q+B^+\rightarrow X^{q+1}+B^0$ (`cx_ion`), or $X^q+B^0\rightarrow X^{q-1}+B^+$ (`cx_rec`), both partners react. Count He–H only once, as He with H. Use zero rates across element boundaries. Omit charge exchange in `"cie"`. For dark equilibrium with charge exchange set `mode="pie", self_light=False` and omit incident light.

`emission[T, ion, group]` is power per $n_e n_{\rm ion}$ [erg cm³/s]. Append a bolometric entry, which includes all the groups and any energy radiated outside them. Assign recombination emission, including ionization potential released, to the **parent** ion. Do not include impact ionization as a photon loss. It stores ionization energy. Rates and emissivities interpolate linearly in `logT` and are held fixed outside the table. Check the temperatures spanned by the solution.

Neutral H and He can excite low-energy lines even when there are few free electrons. Supply optional `rates["cool_H0"]` and `rates["cool_He0"]` arrays of shape `(temperatures, ions)` in erg cm³/s. Each coefficient multiplies the neutral collider density and the density of its target ion. This light is assumed to escape outside the transported bands. Exclude it from `emission`. These low-density rates can overestimate losses when collisions suppress radiative decays. A supplied bolometric CIE curve replaces **all** per-ion losses, including neutral excitation.

Shielded gas can cool through the bottom of a table. A positive last loss coefficient held down to zero temperature can exhaust all the gas's thermal energy. Prefer extending the rates to the temperatures you need. Alternatively, set `temperature_floor=Tmin` in K and initialize at or above that temperature. At the end of each accepted step the solver supplies the minimum heat needed for the new particle count. This is an external energy source, off by default. Compare `state.floor_heat` with the injected energy and vary the floor before interpreting the pressure or spectrum of cold gas.

## Compare with equilibrium cooling

The default [solar loss curve](../rincewind/radhydro/solar.txt) comes from [Gnat & Sternberg (2007), Tables 2a and 4a](https://vizier.cfa.harvard.edu/viz-bin/VizieR-3?-source=J%2FApJS%2F168%2F213). We multiply their coefficient per $n_e n_{\rm H}$ by their equilibrium $n_e/n_{\rm H}$, normalizing each element's printed ion fractions to unity. For the same solar composition, form the control as follows.

```python
# Inputs are the same tables, radii and mechanical sources as the NEI run.
dark = {k: v for k, v in rates.items() if not k.startswith("cx_")}
solar = radhydro.plasma(dark, emission)
control = radhydro.Wind(edges, radius, solar, mass=mass, power=power,
                        age=age, mode="cie", cie_curve=radhydro.solar_cooling())
```

For an independent calculation, change only the last argument to `cie_curve=radhydro.solar_cooling("cloudy")`. We computed these [thermal loss coefficients](../rincewind/radhydro/solar-cloudy.txt) with [Cloudy C17.03](https://arxiv.org/abs/1705.10877) at hydrogen density 1 cm⁻³ in coronal equilibrium. They use the same temperatures as the first curve and continue to $10^9$ K. Both tables give the rate of loss of thermal energy. Do not use the total photon luminosity from recombinations as an extra cooling term.

A `cie_curve` is a pair of arrays, increasing $T$ [K] and $\Lambda$ [erg cm³/s]. It replaces all per-ion losses with $n_{\rm H}^2\Lambda$. Interpolation is linear in $\log T$. Cooling is zero below the first temperature and uses the last coefficient above the last temperature. The Gnat & Sternberg table spans $10^4$–$10^8$ K. Both bundled tables use the ten-element mixture in [Table 1](https://arxiv.org/abs/astro-ph/0608181) with He/H = 1/12 and Ne/H = 1.95 × 10⁻⁴ by number. Changing the input abundances does not rescale the tabulated losses. The plasma's own equilibrium electrons still determine its temperature. Both equilibrium modes record the change in ionization energy without charging it to the gas. Use the same potential, injection convention, initial atmosphere and numerical settings as in the illuminated run.

## How a step works

1. The [gas update](../rincewind/radhydro/gas.py) uses two Runge–Kutta stages, hydrostatic reconstruction and Rincewind's HLLC flux. It carries the ion fractions with the actual mass flux. In supersonic through-flow on fixed shells the gravity term uses the work implied by that flux of potential energy.
2. The [ion update](../rincewind/radhydro/charge.py) uses backward Euler at the post-transport temperature and electron density. A banded solve with nonnegative pivots handles jumps of one or two charges. Equilibrium instead solves the electron count and temperature at fixed gas pressure.
3. The [radiation update](../rincewind/radhydro/coupling.py) iterates the ion populations, opacity, wind spectrum, photon field and optional charge exchange together. It uses the same absorptions for the photo rates, radiative energy and force. NEI stores the energy used to remove bound electrons. Changing the free-electron number changes the particle count in the ideal-gas law.
4. A failed update retries with half the step. `change` (default 0.1) bounds the fractional thermal energy change and the change in electrons per nucleus. `field_tol` bounds the iteration error. These tests do not bound the error in a minority ion's fraction. Halve `cfl` and `change` and refine the spatial and photon grids to check the quantities of interest. The split reaction and energy update is first order in time.

The [spherical transport](../rincewind/radhydro/rays.py) sweeps parallel rays in both directions. Each ray stands for an annulus on the sky. Pass `annuli` as a set of impact parameter edges from zero to the last radius. The default places one boundary at each gas edge. An integer such as `annuli=24` selects a smaller grid with extra rays near tangency to the source. For a large wind use fewer annuli, concentrate them near the source, include the source edge and vary the number independently of the gas resolution. Shell volumes are preserved exactly. Averaging a path length *before* taking its exponential introduces angular error where the optical depth varies rapidly.

### When a shell becomes opaque

Neutral gas absorbs light that would otherwise ionize it. The resulting feedback can make iteration slow. For NEI with instantaneous transport, the solver estimates the response of neutral H and the next neutral species, usually He, to predict the next flux. The estimate uses the mean transmission $(1-e^{-\tau})/\tau$ of a radial beam. The full reaction network and angular transfer still have to meet `field_tol`. After an accepted step, the time increment adjusts by the square root of the ratio of the target to the measured change. This reduces repeated rejections near thermal balance.

**A converged radiation field can still give the wrong spectrum.** Check the optical depth of each cell where the lines form. With the input objects and state from a run, the following gives the radial optical depth of the gas in every group.

```python
import numpy as np

net = wind.inputs.plasma
grid = wind.grid(gas)
number = gas.ions * net.weight / grid.volume[:, None]
tau = (number @ net.sigma) * np.diff(grid.edge)[:, None]
```

In a cold shell, compare the thickness of the emitting ionized layer with the cell width. If most recombinations occur in one cell, refine the gas across that layer and check the line luminosities, even if the shock radius and the absorbed photon count are stable.

For a quick check, count the cells contributing to hydrogen recombinations on the cool side of the material surface in the cluster example. The effective count is one when a single cell supplies all the light. It is $N$ when $N$ cells contribute equally. Choose a separate region and weights for each observable.

```python
q = wind.profile(gas)
T = np.asarray(q["temperature"])
alpha = np.interp(np.log10(T), net.logT, net.alpha[:, 1])  # H II captures per electron
rate = np.asarray(grid.volume * q["ne"] * number[:, 1] * alpha)
shell = (q["radius"] > gas.contact_radius) & (T < 3e4) & (q["velocity"] > 0.)
w = rate[np.asarray(shell)]
if w.sum() > 0.:
    print("Effective cells", w.sum()**2 / (w @ w))
```

This weights all hydrogen recombinations. To check a line, include its emission coefficient and the fraction that reaches the observed aperture and velocity bin. Repeat the launch on a finer grid to check the history of the gas before the layer formed.

### Light travel time

By default the light adjusts within each gas step. Check that the light-crossing time is short compared with the variability of the sources. `light_travel=True` in NEI evolves an inward and an outward photon count on each segment. The initial field is the unattenuated background at the starting age. For a varying sky, checkpoints retain this initial spectrum so the photon budget accounts for the change in stored light. In a sphere the solver follows photons across an empty central cavity and uses storage proportional to shells × annuli × groups. For a fixed lobe see [light travel time through the tube](radhydro-tube.md#light-travel-time).

For length $\ell$, optical depth $\tau$, incident rate $I$ and rate of uniform emission $S$, define $p=\exp(-\tau)$ and $e=(1-p)/\tau$. The stationary outgoing rate is $pI+eS$. The time-dependent sweep relaxes the stored count toward the stationary inventory over $\ell/c$. It subtracts $(p/e)\,\Delta N/\Delta t$ from the outgoing rate and accounts for the rest of the inventory change in absorption. The code evaluates both rates as sums of nonnegative contributions. On a fixed grid with constant opacity the outgoing corrections sum to zero over a flash that starts and ends with empty rays.

When a gas face moves, the solver first redistributes the stored photons over the new ray segments. It assumes a uniform photon count per unit length along each old segment. Each new segment takes its share in proportion to the length it overlaps. Photon number is conserved separately in each direction, annulus and energy group. Photons in the central cavity stay there during this remap.

A single count cannot resolve a short pulse within a long chord. Some light can arrive early and some late. In coarse cells a bright ionization front can even run ahead of the causal limit. Shorter steps alone do not fix this. For sharp events reduce shell width and set `max_step` [s] near a cell light-crossing time. If an opaque layer moves, uniform redistribution can also leak light into its shadow. Resolve the absorption length and compare arrival times and transmission across grids.

For [periodic sources at fixed opacity](radhydro-tube.md#periodic-illumination-at-fixed-opacity), `echo.harmonic` gives the exact delay along the adopted mean chords of a sphere or lobe without time stepping.

This option delays photons **within the gas**. When comparing rapidly variable emission with one exposure, separately account for the travel time **from each emitting parcel to the observer**. With $z$ increasing toward us, gas at depth $z$ appears at age $t_{\rm center}+z/c$ when the center appears at age $t_{\rm center}$. A snapshot intensity uses the same age everywhere.

### Resolve a flash in fixed shells

In NEI, set `light_travel=True, light_grid=(step, cap)` to split each half-shell chord and the path across the cavity. Choose a positive target crossing time `step` [s] close to the actual time step. Starting at each beam's inlet, the solver uses pieces of length $c\,\text{step}$ and a possible shorter remainder. If this requires more than `cap` pieces, it uses `cap` equal lengths instead. The lengths stay fixed as the time step varies. Omit `light_grid` for a moving mesh.

**For a hollow sphere, supply impact parameters inside the hole.** The default annuli and an integer `annuli` put every ray crossing the cavity in one annulus. Its mean length hides the spread in arrival times. This [pulse test](../tests/test_spherical_delay.py) places four annuli inside the inner radius.

```python
import numpy as np
from rincewind.radhydro import Wind, hydrogen, rays

R = 1.e18                         # source radius in cm
t = R/rays.C
edges = np.linspace(.25*R, 2*R, 8)
annuli = np.r_[edges[0]*np.sin(np.linspace(0., np.pi/2, 5)), edges[1:]]
w = Wind(edges, R, hydrogen([14., 30.]), annuli=annuli,
         age=[0., .3*t, t], photons=[[0.], [1.e45], [0.]], self_light=False,
         light_travel=True, light_grid=(t/8, 8), max_step=t/8)
end = w.advance(w.initial(1., 1.e4, ions=[1., 0.]), t)
print(rays.inventory(end.stored), end.photons[3])   # in flight and escaped
```

The positive integer cap multiplies the memory for photon counts, including unused slots. Inward and outward counts have axes (shell, piece, annulus, group). Cavity counts have axes (piece, annulus, group). Checkpoints include all three arrays and require the same subdivision. In a standalone sweep call `p = rays.subdivide(p, step, cap)` before `rays.isotropic(p, sky)`.

All pieces share the shell opacity and emission per volume. For radial force they also share the **mean direction cosine of their half-chord**. Refine shells and annuli to resolve angular changes or a strongly absorbing front. As in a [fixed lobe](radhydro-tube.md#resolve-a-flash-on-the-same-gas-grid), unequal steps, shorter remainders, capped paths and scattering throughout a gas cell can send light early. Check the pulse shape while reducing both `step` and `max_step` and increasing the cap.

### Can the chemistry keep up?

In NEI the reaction step holds the post-hydro temperature and electron density fixed while it updates charges and iterates light. This is first order in time. `change` limits two quantities in the reaction step. One is the fractional change in thermal energy. The other is the absolute change in free electrons per nucleus. The latter can be small even as a rare metal ion changes rapidly. Halve `change` and `cfl` independently when testing a spectrum.

For a numerical check, we let optically thin solar gas cool from five million to ten thousand kelvin at fixed density, with no light or gas motion. Interpret the time integral of each ion's density as its column per unit flow speed. With the [wind atomic rates](sarkar.md) and `change=0.002`, the columns of all oxygen stages were within 0.7% of an independent stiff integration. Reaching 1% on O VI and O VII **below 30,000 K alone** took `change=0.0005`. These values describe this test. An illuminated shock, an abrupt burst of light or a different rate table needs its own check.

## Read the results

`wind.profile(state)` returns shell centers, density, radial velocity, pressure, temperature, wind mass fraction, electron and hydrogen number densities and `fractions[shell, ion]`. `flux` is the **scalar** photon flux per group from the last source step, averaged over the cell. Divide by $4\pi$ for the angle-averaged intensity. It includes photons traveling in both directions.

`radhydro.columns(wind, state, impact)` integrates each ionic number density along background sightlines. `radhydro.intensity(wind, state, impact)` returns the emergent spectrum by origin in photons cm⁻² s⁻¹ sr⁻¹. These rays integrate through the instantaneous snapshot, including emission even if its feedback was switched off. The band-integrated spectrum cannot separate lines blended in one group.

Use `wind.residuals(state)` to check mass, radial momentum, wind mass, energy and per-group photon conservation. Divide by the relevant initial or injected quantities to obtain fractional errors. Access the terms of the budgets as follows.

| Field | Entries in order |
|---|---|
| `U` per shell | Mass, radial momentum, gas energy including gravity, mass from the wind |
| `ions` per shell | Shell mass times each element's ionic fractions. Multiply by `plasma.weight` for ion counts |
| `initial`, `source`, `out` | Totals with the same entries as `U` and a fifth entry for ionization energy. The momentum source includes pressure geometry and gravity |
| `boundary` | With a reservoir or `Disk`, signed exports through the inner and outer face, in the same order as `out`. Otherwise `None` |
| `energy` | Radiation emitted, radiation absorbed by wind gas, radial impulse, kinetic work of that impulse, ionization energy assigned in equilibrium |
| `floor_heat` | Heat supplied by the optional temperature floor [erg], recorded separately from the stars and photons |
| `photons` per group | Incident plus stellar, wind photons transported, absorbed in wind gas, escaping |
| `shielded` per group | Photons absorbed in the passive screen. Their energy and momentum leave the modeled gas and light |
| `stored` | Inward and outward photon counts, plus cavity counts in a sphere. `None` for instantaneous transfer |

A closed energy budget checks consistent transfers. It cannot establish that a particular cooling, line emission or ionization model is accurate.

### Check where the energy in a flash came from

![Mechanical power compared with radiation, floor heating and changes in energy stored in a shell](figures/shell-flash.png)

For two saved states in the same NEI wind, calculate the mean power radiated minus absorbed over the time interval. Count any heat from the floor separately.

~~~python
dt = end.time - start.time  # seconds
emitted, absorbed = (end.energy - start.energy)[:2]
floor = end.floor_heat - start.floor_heat
print("Net radiative power [erg/s]", (emitted-absorbed)/dt)
print("Heat to maintain the floor [erg/s]", floor/dt)
~~~

In another bubble the loss peaks at 48 times the mechanical power. As the gas compresses, its radial velocity dispersion drops and it releases stored kinetic energy. Later, keeping the gas above 1,000 K costs more power than the wind supplies. Over 1,000 years the net radiation is 12.0 times the mechanical energy added in that interval, including 4.15 supplied by the floor. When we extend the atom and ion tables down to 10 K, the gas loses 7.88 times the mechanical input, with zero floor heat. A small floor correction to the *lifetime* energy can hide a large artificial energy supply during an exposure.

## Scope

The default ideal gas has one temperature and fixed element abundances. Photons emitted isotropically remain in their energy group and deposit momentum on absorption. [Grain scattering](dust-scattering.md) is optional. Ionizing secondary electrons and resonant line transfer are omitted from the gas step. A fixed screen has no dynamics or re-emission. The [confined wind](radhydro-tube.md) adds variable area and approximate angular transport in one lobe.
