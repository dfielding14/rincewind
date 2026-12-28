[Rincewind](../README.md) · [Source](../rincewind/dust) · [Tests](../tests/test_dust.py)

# Dust in diffuse gas and clouds

[Charge-dependent carbon uptake and neutralization](grain-charge.md) · [Grain collisions in clouds](grain-collisions.md)

A grain's exposure to hot gas sets how much of its radius is lost. Small grains can disappear while most of the solid mass survives. The surviving grains have a different absorption spectrum, radiation force and cooling rate per gram. Rincewind follows these changes separately in each phase and returns sputtered atoms to its ion network.

## Start with a metal budget

Supply a [plasma network](radhydro.md) whose abundances include the material available to both gas and grains. The default mixture puts 30% of carbon in graphite and 90% of available MgFeSiO₄ formula units in silicate. The least abundant constituent relative to this formula limits the silicate mass. Hydrogen and helium stay in the gas. A material is absent if the network lacks any of its constituents. A pure hydrogen network cannot seed either material.

These are illustrative depletions motivated by [local Galactic sight lines](https://arxiv.org/abs/0905.3173). The two materials cannot reproduce all the measured depletions. Neither their composition nor the initial dust abundance is measured for a particular M82 phase. Set `depletion=(carbon, silicate)` in `mixture` and scale both by `fraction` in `seed`. Adopt zero for dust-free ejecta. If abundances already refer to depleted gas, restore the total abundances before seeding.

```python
from rincewind import dust

model = dust.mixture(net, sizes=8, mixing=True)
# ions contains each charge fraction times the phase mass in g.
gas, grains = dust.seed(model, net, ions)
gas, grains, released = dust.react(model, net, gas, grains, dt, nH, T, cold=0.)
total = gas @ net.members + dust.solid(model, net, grains)
```

Use seconds, H nuclei per cm³ and K. The last axis indexes ions, elements or grain cohorts. Other axes can represent shells and cloud populations. The initial radii sample an [MRN size law](https://articles.adsabs.harvard.edu/pdf/1977ApJ...217..425M) with $dn/da\propto a^{-3.5}$ from 5 to 250 nm. The default uses four quadrature nodes per material. Pass a vector of radii in cm for equal seed mass at specified sizes.

**Choose how grain histories mix.** The default follows one radius per seed size. This is accurate for isolated grains sharing a common exposure. Use `mixing=True` when injection, phase exchange or advection continually blends fresh and eroded grains. It resolves the distribution of current radii within each material. Try 8 and 16 sizes per material. [Check the error near complete destruction](dust-evolution.md#mixing-fresh-and-eroded-grains).

**For continuous opacity across bin edges**, add [`track_area=True`](grain-area.md) to `mixing=True`. This option carries projected area independently. With integer `sizes` it integrates the MRN distribution in each bin and adds an empty interval below 5 nm for eroded grains.

Each cohort carries solid mass and grain count, and optionally projected area. Advect these with their phase and apply the **same donor fractions** to ions and grains whenever gas changes phase. The hydro mass includes solids. Each column of `total` counts nuclei in units of the network's nuclei per gram. For reference abundances each equals the phase mass. Derive the gas pressure, cooling, absorption and electron inventory from the **remaining gas**. Renormalizing the gas alone to the phase mass would create nuclei.

Sputtering releases neutral atoms. Growth removes gas ions in proportion to their populations and requires $T\le300$ K, seeds and a nonzero shielded fraction `cold`. In a transient network, transfer the removed ionization energy `released` [erg] to the escaping IR ledger. The model neglects solid binding energies and the work of sputtering.

## How much dust leaves the wind?

For a `Wind` with dust, `wind.transfers(state)` includes the following cumulative masses in g. Each is a 2 × 2 array. Rows are diffuse gas and all clouds. Columns are graphite and silicate. An absent material has a zero column.

| Key | Mass counted |
| --- | --- |
| `dust_initial` | Grains present at initialization |
| `dust_injected` | Grains seeded by diffuse and cloud sources |
| `dust_inflow`, `dust_outflow` | Inward and outward solid mass crossing either grid boundary |
| `dust_inner_inflow`, `dust_inner_outflow` | Contributions from the inner boundary |
| `dust_outer_inflow`, `dust_outer_outflow` | Contributions from the outer boundary |
| `dust_received` | Grains entering each phase from the other, including the return of dissolved clouds |
| `dust_accreted`, `dust_eroded` | Gas deposited on grains and solids returned to gas |

The two entries in each column of `dust_received` measure shedding into diffuse gas and capture by clouds. These are gross transfers using the donors at each exchange step, including the surface concentrations for layered exchange. A grain can cross repeatedly. Inflow and outflow use the numerical flux relative to each boundary. **Use `dust_outer_outflow` for export to larger radii** and `dust_inner_outflow` for loss into an open central sink. Growth and erosion sum over sizes within each material and local reaction, so redistribution among size bins does not count as a source. All entries persist across checkpoints.

```python
t = wind.transfers(state)
supplied = t["dust_initial"] + t["dust_injected"] + t["dust_inflow"]
remaining = supplied + t["dust_accreted"] - t["dust_eroded"]
on_grid = remaining + t["dust_received"] - t["dust_received"][::-1] - t["dust_outflow"]
error = wind.residuals(state)["dust_mass"]
```

`error` compares the current inventory to `on_grid` in g. Sum over phases to cancel exchange. With substantial growth or repeated boundary crossings, these budgets alone do not identify the surviving fraction of the original grains.

## Light and heat

`dust.opacities(model, grains)` returns absorption, scattering and transport scattering areas [cm²] per group. In a dilute phase, divide absorption by the shell volume to obtain the absorbing coefficient [cm⁻¹]. In unresolved clouds, compute shielding with the **combined** optical depth of gas and dust. Use the same internal radiation field for both.

```python
area = dust.opacities(model, grains)
# flux and radial are local scalar and signed radial photon fluxes per group.
absorbed = area.absorption * flux * net.photon
force = (area.absorption * radial) @ (net.photon / 2.99792458e10)
work = force * midpoint_velocity
heat, ir = dust.exchange(model, grains, absorbed, flux, ne, nH, T, work)
```

The phase receives `force` [dyn] and total power `heat + work` [erg/s]. Infrared light carries away the rest. Use the velocity halfway through the **total** impulse on that phase. In the optically thin limit, adding `area.transport` to `area.absorption` in the force gives the additional pressure from scattering. Elastic scattering deposits no photoelectron heat. A calculation including scattering must account separately for scattered photons and their work.

## Where comoving grains are plausible

For linear drag by direct impacts on H and He with $n_{\rm He}/n_{\rm H}=0.1$, the stopping time of a sphere is approximately $\rho_s a/[1.2 n_{\rm H}m_{\rm H}(8 kT/\pi m_{\rm H})^{1/2}]$. A 0.1 μm silicate has a stopping time of 4 kyr in a bright $10^4$ K filament at $n_{\rm H}=100$ cm⁻³, comparable to densities [observed in M82](https://arxiv.org/abs/2310.00094). At $4.9\times10^6$ K and $n_{\rm H}=0.027$ cm⁻³, roughly the [soft X-ray component near 1 kpc](https://arxiv.org/abs/2006.08623) for unit filling factor, the stopping time is 0.7 Myr. A 1000 km/s flow crosses 1 kpc in 0.98 Myr.

Large grains in rapidly accelerating hot gas can slip relative to the gas. The wind solver omits magnetic forces and separate grain velocities. [Mixing around clouds](https://arxiv.org/pdf/2403.03711#page=22) can accelerate material gradually. The relative velocity of a cloud and the diffuse wind can greatly exceed the local grain–gas slip.

### Test a prescribed slip

The [drift diagnostics](../rincewind/dust/drift.py) let you estimate stopping and erosion times without changing the wind. For example, consider a 100 nm test grain of each material newly exposed to conditions typical of the hot gas in one southern M82 model at 1 kpc.

~~~python
from rincewind.dust import drift

n, T, w = .0639, 4.66e6, 897.e5  # cm^-3, K, cm/s
a = 1.e-5                         # cm
ts = drift.stopping_time(a, model.density, n, T, w, nHe=n/12., ne=7*n/6.)
rate = drift.sputtering(model, n, T, w, nHe=n/12.)
lifetime_at_fixed_speed = a/rate
~~~

The initial stopping times are 67 and 115 kyr for graphite and silicate. Following the change of both speed and radius until the slip falls to one tenth gives 280 and 362 kyr. The integrated slip distances are 87 and 123 pc. The grains lose 32% and 87% of their mass, including thermal erosion. For the same elapsed times, thermal erosion alone accounts for 25% and 70%. The [slowing test](../tests/test_dust_drift.py) does this integration at constant gas density and temperature. A magnetic field can reduce the displacement without immediately dissipating the relative kinetic energy.

* [Direct drag](https://adsabs.harvard.edu/pdf/1979ApJ...231...77D#page=2) assumes compact spheres and complete momentum deposition. All arguments to `stopping_time` broadcast together. Use `dust.surface(model, grains)[0]` for the radius appropriate to the initial acceleration of a mixed cohort at common speed. Ignore empty cohorts.
* The erosion diagnostic uses the [Nozawa et al. (2006) yields](https://arxiv.org/pdf/astro-ph/0605193#page=12) of C and MgSiO₃ as proxies. It integrates H and He impacts over a shifted Maxwellian, subtracts the stationary impact rate and adds the signed difference to the [default thermal rate](dust-evolution.md). The sum is clipped at zero. Adding a separate cold-beam rate to a thermal rate would double count projectiles. Gas properties index phases. A speed array ends in a cohort axis. Use `slip[..., None]` for a common slip within each phase.
* Impact yields are bulk-material estimates. Transmission through small grains, Coulomb and magnetic forces, collisions between grains and impacts by heavier ions are absent from the drift correction. The thermal rate assumes the composition of its underlying fit. Choose the slip and its duration independently of that rate.

## Rates, controls and checks

- [Sputtering, accretion and conserved elemental budgets](dust-evolution.md)
- [Thermal sputtering during cloud capture and repeated return](grain-passage.md)
- [Default optical properties](dust-optics.md) and [published grain tables](dust-tables.md)
- [Scattering, radiation pressure and tests for M82](dust-scattering.md)
- [Photoelectric heating and collisional cooling](dust-thermal.md)
- [Infrared colors, energy balance and escape limits](dust-infrared.md)
- [Temperature fluctuations and infrared emission from small grains](small-grains.md)
