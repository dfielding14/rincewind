[Manual](README.md) · [Coupled winds](radhydro.md) · [Trace oxygen](radiation-oxygen.md) · [Light passing through clouds](radiation-clouds.md)

# Can cooling gas ionize the wind?

A wind can change the charge of gas it has yet to reach. Hot gas emits photons above the 54.42 eV ionization threshold of He II, where the stellar spectrum may already be faint. Gas can also stay ionized long after the light fades or the gas cools. Compare calculations with each light source turned off to isolate the effect of radiation. Compare with ionization equilibrium at the measured local rates to test for a lag.

[`rincewind.radiation`](../rincewind/radiation/) follows H and He on a saved **spherical, single-phase** wind. The radiation field responds to evolving ion fractions. Density, velocity, temperature and bolometric cooling come from the hydro archive. **Photoheating is measured but never applied to the gas.** The [oxygen calculation](radiation-oxygen.md) uses this field to evolve O I through O IX. For a [wind with clouds](radiation-clouds.md), choose fixed H/He fractions or solve for stationary hydrogen ionization, including shielding inside each cloud.

## Illuminate the shell from the first calculation

Start with [`output/fast.npz`](getting-started.md). To reproduce the numbers below, use the 128-cell, 700-interval wind with uniform initial density. Retain every tenth profile and all the energy lost between profiles.

```python
import numpy as np
import rincewind.radiation as rad

with np.load("output/fast.npz") as archive:
    data = {k: archive[k][::10] for k in ("t", "edges", "U", "q", "shell_radiated")}
    data.update({k: archive[k] for k in ("rsrc", "sonic", "source")})

# Assign 1 kpc per length unit, 10,000 K at the cooling cutoff,
# and 0.01 H nuclei per cubic centimeter at code density 1.
kpc = 3.08567758e21
speed = np.sqrt(1.e4 * rad.K_B / (.0025 * .61 * rad.M_H))
mass = .01 * 1.4 * rad.M_H * kpc**3
units = rad.Units(length=kpc, speed=speed, mass=mass, mu=.61, helium=.1)

bins = rad.groups(4)
stars = rad.blackbody(bins, temperature=40000., photons=4.e50)
both = rad.evolve(data, units, bins, stars, remap_order=2, save_flux=True)
stars_only = rad.evolve(data, units, bins, stars, remap_order=2, cooling=None)
print(rad.check_budgets(both))
```

At the final time of 2.94 Myr the gas between 0.65 and 1 kpc is still undisturbed by the shock. Weight the ion fraction by the radial column of gas in that band. The helium abundance is uniform, so weighting by hydrogen gives the same result.

```python
def upstream(r):
    width = np.diff(np.clip(r["edges"][-1], .65*kpc, kpc))
    weights = r["nH"][-1] * width
    x = r["fractions"][-1, :, 4]                    # He III / all He
    gamma = r["photo_rate"][-1].sum(axis=0)          # add both sources
    eq = rad.equilibrium(r["temperature"][-1], nH=r["nH"][-1],
                         photo=gamma, helium=units.helium)
    return np.average(x, weights=weights), np.average(eq[:, 4], weights=weights)

print("He III with both sources, evolved and local equilibrium", upstream(both))
print("He III with stars alone, evolved and local equilibrium", upstream(stars_only))
```

With both sources, **3.31%** of the helium is doubly ionized. Starlight alone gives **0.33%**. Cooling light alone gives **0.36%**. The two sources work together. The stars supply He II by ionizing neutral helium and the wind supplies most of the photons above the He II edge.

The equilibrium fraction at the final rates with both sources is only **1.80%**. To understand why, follow `photo_rate[:, 1, :, 2]` and `fractions[:, :, 4]` in that band. The He II photoionization rate from the cooling gas peaks at 0.46 Myr. The He III fraction peaks later, at 0.97 Myr. The gas is still recombining at the last snapshot. Its He III recombination time $1/(n_e\alpha)$ is then about 1.3 Myr.

Doubling the number of groups gives 3.30% and doubling the angular order gives 3.31%. The photon and energy discrepancies are below $3\times10^{-15}$ and the ion discrepancy is below $2\times10^{-9}$. In this static band, the change in He III fraction differs from the integrated reactions by 0.015 percentage points. With constant fractions in each donor cell (`remap_order=1`), the discrepancy rises to 0.23 points. Gas redistribution by the moving grid matters even when the global balances close.

**Check the heating.** In the same band, the integrated photoelectron heat is about 2.2 times the initial thermal energy. The gas remains at $10^4$ K because the temperature is prescribed. These numbers illustrate the effects of source hardness and recombination lag under that constraint. A thermal prediction would require feedback on the gas and its cooling.

```python
# Radii in code units coincide with kpc in this example.
face = data["edges"]
volume = 4*np.pi/3 * np.diff(face**3)
in_band = 4*np.pi/3 * np.diff(np.clip(face, .65, 1.)**3)
thermal = (data["q"][0, :, 2] @ in_band[0]) * units.energy / (5/3 - 1)
# Share each cell's heat by volume at the end of the interval.
heat = np.sum(both["heat"].sum(axis=1) * in_band[1:] / volume[1:])
print("Photoheat / initial thermal energy in the band", heat/thermal)
```

## Choose the physical scales and spectra

`rad.evolve` also accepts an open archive or the dictionary returned by `simulate` or `bubble`. A cooling flow needs `inner_flux` to account for accretion. Enable `face_budgets=True` in Python or `--face-budgets` on the command line for both the wind and its control. In a powered wind, `--moving-budgets` also saves these fluxes. An archive with a cloud population or a nonspherical flow tube cannot use the single-phase ion advection.

**Units.** If a code length, speed and mass correspond to $L$, $v$ and $M$ in cgs, one time unit is $L/v$ and one energy unit is $Mv^2$. Use scales appropriate to your cooling law. With helium abundance $y=n_{\rm He}/n_{\rm H}$,

$$
T = \frac{P_{\rm code}}{\rho_{\rm code}}\frac{\mu m_p v^2}{k_B},\qquad
n_{\rm H} = \frac{\rho_{\rm code} M}{L^3 m_p (1+4y)}.
$$

Use the original hydro value of $\mu$. It remains constant here even as the electron density changes. A *fully neutral* parcel with no incident photons and no mixing has no electrons to start impact ionization. Specify an initial electron seed when appropriate.

**Stars.** Supply the photon rates entering the wind in each energy group, in photons/s. A vector `(G,)` is constant in time. An array `(Nt-1,G)` gives one spectrum per output interval. The example blackbody is normalized to the number of photons **inside the group edges**. For a stellar population model with luminosity density $L_\nu$, integrate $L_\nu/(h\nu)$ over each group, including any attenuation between the stars and the wind. Mechanical power and stellar luminosity are independent inputs.

Try `temperature=50000.` at the same photon rate. Starlight alone then gives about 3.4% He III in the example. A harder stellar spectrum can therefore mimic the effect of wind emission. [Sarkar's Starburst99 input spectra](https://gitlab.com/kartickchsarkar/pluto-neq-radiation/-/tree/ec10baf5a45fb6df84774818e576e8d02070ff05/Src/Cooling/MINEq/input_tables/sfr_spec) give a way to test a more realistic population.

By default a point source at the origin illuminates the grid. Set `distributed=True` to spread stellar emission uniformly in volume over cells inside `rsrc`, following the hydro mass injection. The excised central region is transparent.

**Cooling gas.** Each moving cell receives a bolometric luminosity $\Delta E_{\rm rad}/\Delta t$ from successive `shell_radiated` values. This includes all cooling gas, even a radiating ambient halo. The archive does not contain its spectrum. The default `free_free` assigns a thermal bremsstrahlung shape at the arithmetic mean of the cell's endpoint temperatures. With constant Gaunt factor, the power fraction in $[E_a,E_b]$ is $e^{-E_a/k_BT}-e^{-E_b/k_BT}$. This is a simple continuum experiment. It misses both the lines and the recombination continua of a cooling plasma.

For a plasma model that supplies continuum and line power per temperature, integrate the power in each group and divide by the **total over all energies**, including non-ionizing radiation.

```python
def use_plasma_table(T_kelvin, power_per_group, total_power):
    fractions = power_per_group / total_power[:, None]
    template = rad.Tabulated(bins, T_kelvin, fractions)
    return rad.evolve(data, units, bins, stars, cooling=template, remap_order=2)
```

The table interpolates power fractions linearly in $\log T$. Cover the temperatures of emitting cells or explicitly choose `extend=True` to hold the endpoint spectra fixed. A custom `cooling(bins, temperature, luminosity)` receives Kelvin and erg/s per cell and returns `(N,G)` photon rates. Its power may never exceed the archived loss. Set `cooling=None` to exclude self-radiation. Set `stars=stars*0` to exclude starlight.

**Groups.** [`groups(m)`](../rincewind/radiation/spectra.py) puts $m$ log-spaced groups in each of 13.60–24.59 and 24.59–54.42 eV and $4m$ between 54.42 eV and 1 keV. Supply your own positive edges to cover a different band. Split at each important absorption threshold. Each photon has energy $E_g=\sqrt{E_{g,\mathrm{lo}} E_{g,\mathrm{hi}}}$ throughout transport. The blackbody preserves the group-integrated photon **count**. The cooling templates preserve the group-integrated **power**. Refine the energy grid for better cross sections, heating rates and photon counts.

## Follow a photon

[Transport](../rincewind/radiation/transfer.py) is steady with pure absorption. Starlight from a point travels radially. To represent isotropic volume emission, trace parallel chords across the sphere and integrate over their projected area. Each chord goes inward to its tangent and back out, transmitting across any empty central cavity. Spherical symmetry makes every orientation equivalent. The calculation has no incident light at the outer boundary.

Consider one segment of length $s$ and optical depth $\tau=\kappa s$. An entering photon survives with probability $e^{-\tau}$. A photon born uniformly on the segment survives with mean probability $A=(1-e^{-\tau})/\tau$. Their mean distances in the gas are $sA$ and $s(1-A)/\tau$, respectively. Both are finite in transparent gas.

The segment distances weighted by photon rates sum to `field.path` in photon cm/s. Dividing by cell volume gives the **scalar** photon flux $F_g$ in photons cm$^{-2}$ s$^{-1}$. Inward and outward light both contribute to the local photoionization rate. Multiplying `field.path` by the absorption coefficient $\kappa_g$ gives absorbed photons/s. For each group and source, absorbed plus escaped equals emitted.

At fixed ion fractions you can use the transport directly. Here `shell_photons` has shape `(N,G)`. For distributed stars replace `stars` with a second array of that shape.

```python
def transfer_at_final_time(shell_photons):
    kappa = rad.opacity(both["nH"][-1], both["fractions"][-1],
                        both["energy"], helium=units.helium)
    field = rad.transport(both["edges"][-1], kappa, stars, shell_photons)
    return field.escaped, field.path * kappa
```

`rays=2` places two quadrature nodes in each annulus between projected faces, with extra subdivisions near thin layers. Angular work grows roughly as $N^2 G$ per transport solve. Double the order to test accuracy. `rays=0` costs $O(N G)$ and places half the photons from distributed sources on each radial direction. This can severely overestimate central illumination. For example, a transparent source between $2R$ and $3R$ sends about 4% of its photons into an opaque core of radius $R$. Two radial streams send 50%.

## Follow an atom

Column order is H I, H II, He I, He II, He III. The H fractions sum to 1 and so do the He fractions. Initially the gas is in collisional ionization equilibrium. The injected wind is fully stripped. Gas supplied at the outer boundary has the composition of the initial outer cell. Override `initial`, `wind` and `reservoir` with vectors of five fractions. `initial` can also vary by shell.

1. [Advect the populations](../rincewind/radiation/remap.py). Gas can cross a moving grid face. Mix the newly injected wind into the source cells by mass. Remove the innermost accreted mass. Fill the cells of the new grid by overlapping intervals of *enclosed total mass*, letting any outer excess leave and supplying any deficit from the reservoir. This uses the ordering of gas in a single spherical fluid. The default `remap_order=2` reconstructs a limited linear profile in mass that conserves each species and avoids new extrema. Order 1 takes constant fractions within each old cell.
2. [Advance the reactions](../rincewind/radiation/ionization.py). For each lower stage $j$ in H I, He I, He II, the photoionization rate is $\Gamma_j=\sum_g F_g\sigma_{jg}$. The total forward rate per ion is $\Gamma_j+n_e C_j$ and the reverse rate per ion is $n_e\alpha_j$. Charge neutrality gives $n_e=n_{\rm H}[x_{\rm HII}+y(x_{\rm HeII}+2x_{\rm HeIII})]$. The same ion densities set the opacity $\kappa_g=\sum_j n_j\sigma_{jg}$.
3. Solve both networks by backward Euler at the new temperature and density. Iterate the radiation field, populations and electron density until the fractions and reaction counts agree. Halve a failed reaction step and retry. An exhausted retry limit raises an error. A successful solve can still be too coarse to resolve a transient.

Use `substeps=2` or more to repeat advection and reactions between outputs. Faces, masses and temperatures vary linearly with time. Luminosities and emitted spectra are constant within an output interval. Reactions and their coupling to advection remain first order in time. Increasing `substeps` cannot restore unrecorded shocks, flux reversals or the temperature at which a gas parcel emitted its light. Save more hydro profiles and compare separately. For a stationary grid with prescribed gas and photon rates, use [`rad.step`](../rincewind/radiation/ionization.py) directly.

## Read the budgets

The result of [`evolve`](../rincewind/radiation/profiles.py) is a dictionary. Let $I=N_t-1$ be the number of intervals, $S=2$ the number of sources (stars first, then cooling gas), $N$ the number of shells and $G$ the number of groups. Counts and energy losses are **per interval**. Sum them over time for a cumulative budget.

| Key | Shape | Meaning |
| --- | --- | --- |
| `t`, `edges`, `energy` | $(N_t,)$, $(N_t,N+1)$, $(G,)$ | Seconds, cm and group energies in eV |
| `temperature`, `nH`, `ne` | $(N_t,N)$ | Kelvin and number densities in cm⁻³ |
| `fractions`, `wind_fraction` | $(N_t,N,5)$, $(N_t,N)$ | Ion fractions and advected wind tracer |
| `emitted`, `absorbed`, `escaped` | $(I,S,G)$ | Photon counts supplied to, absorbed in and leaving the grid |
| `flux` | $(I,S,N,G)$ | Mean scalar photon flux, saved with `save_flux=True` |
| `photo_rate` | $(I,S,N,3)$ | Mean rates per absorber, s⁻¹ |
| `photoionized` | $(I,S,N,3)$ | Primary ionizations by photons |
| `collisional`, `recombined` | $(I,N,3)$ | Forward and reverse event counts, ordered by lower stage |
| `advected` | $(I,N,5)$ | Signed change in ion counts from remapping and sources |
| `heat`, `ionization_energy` | $(I,S,N)$ | Photoelectron excess and ionization threshold energy in erg |
| `bolometric`, `unmodeled` | $(I,N)$ | Cooling energy and the part outside the supplied spectrum in erg |
| `steps`, `iterations` | $(I,)$ | Accepted reaction steps and iterations on those steps |

`rad.check_budgets` returns four maximum relative discrepancies.

- `photons` checks emitted = absorbed + escaped for each source and energy group.
- `absorbed_energy` checks absorbed = ionization energy + heat for each source. Every absorbed photon of energy $E$ costs the threshold $E_j$ and leaves $E-E_j$ for the electron. The threshold sum counts every photoionization, including repeated ones after recombination.
- `cooling_energy` checks bolometric loss = modeled wind emission + unmodeled energy. Only the modeled groups contribute to `escaped`.
- `ions` checks the change in each ion count against advection plus reactions, normalized by the larger endpoint count of that element in the cell. Large numbers of nearly canceling reactions can limit this check to floating-point precision.

Compare `wind_fraction` with the hydro tracer `q[..., 3]`. In the linear reconstruction all fractions in a cell share a slope limiter. A local extremum in one ion can flatten the others, including the tracer. Each remap can spread a sharp front. Measure the discrepancy in the region of interest and compare grid sizes and reconstruction orders.

## When is this approximation useful?

[Sarkar, Sternberg & Gnat (2022)](https://doi.org/10.3847/1538-4357/ac9835) treated both recombination lag and hard radiation from a starburst wind. Their [coupled calculation](https://arxiv.org/pdf/2203.15814#page=3) includes ion-dependent cooling and emissivity, heating, radiation force, a stellar population and incident extragalactic light. Here the gas history and emission are prescribed. Check the following before interpreting the results.

- The light crossing time should be short compared with variations of the sources and absorbing gas. The steady field responds everywhere at once. All cells cover $4\pi$. The calculation omits scattering, dust, line transfer, Doppler shifts and metal opacity.
- The model puts all primary photoelectron excess into heat. Secondary ionizations can matter in weakly ionized gas. Compare heat with both the thermal energy and cooling losses of the gas that absorbs it. Large deposition calls for a coupled thermal calculation.
- Recombination includes capture to the ground state (case A). There is no separate source of photons from the evolving ion populations. Trapping of recombination photons can change the charge balance in opaque gas. A plasma spectrum tabulated in equilibrium cannot in general supply the correct diffuse emissivity out of equilibrium.
- Use more hydro cells, closer outputs, shorter reaction steps, finer groups and higher angular order independently. A closed energy or photon budget alone gives no estimate of the accuracy of the spatial distribution of absorption.

## Atomic data and tests

The [reaction model](../rincewind/radiation/atoms.py) assumes ground-state H and He, low density and Maxwellian electrons. Temperature fits are extrapolated unchanged outside the following ranges.

- [Verner et al. (1996)](https://www.pa.uky.edu/~verner/photo.html) supply resonance-smoothed bound-free cross sections. The code rejects group centers above 50 keV.
- [Voronov (1997)](https://www.pa.uky.edu/~verner/col.html) gives electron impact rates from $k_B T = 1$, 1 and 3 eV for H I, He I and He II to 20 keV. The rates are exponentially small at low temperatures.
- [Verner & Ferland (1996)](https://arxiv.org/pdf/astro-ph/9509083) give radiative recombination rates from 3 to $10^9$ K. [Badnell (2006)](https://amdpp.phys.strath.ac.uk/tamoc/DATA/DR/) gives the additional dielectronic contribution for He II recombining to He I from 10 to $10^7$ K.

Run the radiation tests from the repository root.

```sh
python -m unittest discover -s tests -p 'test_radiation*.py'
```

The [reaction tests](../tests/test_radiation_ionization.py) include expansion of a Strömgren sphere. For static, initially neutral pure hydrogen, the radius inferred from ionized volume agrees within 1% with $R_S(1-e^{-t/t_{\rm rec}})^{1/3}$ through one recombination time. The [transfer tests](../tests/test_radiation_transfer.py) check illumination across a cavity and analytic escape probabilities. The [archive tests](../tests/test_radiation_profiles.py) exercise a computed wind and a moving grid with boundary exchange.
