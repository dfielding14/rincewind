[Dust](dust.md) · [Solver](../rincewind/radhydro/scattered.py) · [Tests](../tests/test_dust_scattering.py)

# Radiation pressure and scattered light

**Forces and images have different accuracy requirements.** Small deflections do little to accelerate the gas but can move a photon out of a star cluster's image. The approximation here targets absorbed power and the force on each flow component.

## Enable scattering in a wind

Absorption alone is the default. To redistribute scattered light and include its force in NEI or PIE, supply a plasma with refractory elements and a source spectrum in photons/s. Include nonionizing groups to capture optical and UV pressure. For example,

```python
from rincewind import dust
from rincewind.radhydro import Medium, Wind

model = Medium(dust=dust.mixture(net, sizes=8, mixing=True),
               ambient_dust=1., scattering=True)
wind = Wind(edges, radius, net, medium=model, photons=stars)
```

Here only ambient gas starts with grains. Supply clouds or set `wind_dust` to seed other material. Tighten `field_tol` to check convergence. In an example with 48 shells, 24 annuli, 12 groups and three layers per cloud, a fixed-population field calculation on one CPU core took 3–5 ms with scattering and 1–2 ms without, excluding compilation. Albedo, opacity and the previous field all affect the cost.

- `state.photons` counts true absorptions only. `state.energy[1]` includes both absorbed energy and scattering work. `wind.transfers(state)` reports `scattering_work`, `escaped_light` and `shielded_light` in erg. `wind.residuals(state)["light_energy"]` checks their balance with external and intrinsic photon sources and light still in flight.
- With `light_travel=True`, the last axis of each ray inventory doubles in size. Its first half counts photons. Multiply the second half by `net.photon` to get erg in flight. Both halves move through the same optical depths and survive a checkpoint. This works in a [sphere](radhydro.md#light-travel-time) and a [fixed lobe](radhydro-tube.md#light-travel-time). Check the arrival curve of a short pulse before using its peak intensity.
- `intensity` adds a `scattered` contribution to the instantaneous snapshot. It represents only light redistributed isotropically. The `stars`, `wind` and `background` terms include the exactly forward fraction. See the image errors below before interpreting these as observed intensities.

[Coupled tests](../tests/test_radhydro_scattering.py) check moving spherical shells, an open lobe, a stationary screen, the implicit thermal solver and the analytical recoil of an optically thick cloud.

## What is redistributed?

For each photon group, let $A$ be the total absorption area of ions and grains, $C_s$ the grain scattering area and $g$ the mean cosine of the deflection. Use the [transport scattering area](dust-optics.md) $S=(1-g)C_s$ of the current grain distribution. For $0\le g\le1$, this treats fraction $g$ of scattered photons as traveling exactly forward. The rest scatter isotropically. Attenuate rays with $A+S$ and return the $S$ part to the radiation field. This preserves the first angular moment of a single scattering, as in [Rab et al. (2018), §2.3.1](https://arxiv.org/pdf/1711.07249#page=5). It does not retain higher moments of the phase function. For negative $g$, the reduced isotropic opacity still matches momentum loss in a thin beam but has no interpretation as a forward fraction.

Use the same extinction for the external field, the light born inside each cloud and the escaped cloud emission. A scattered photon can meet other clouds or be absorbed in the cloud where it scattered. Concentric layers average over the illuminated and rear faces. An isotropic source within a layer adds to the scalar field and gives zero net vector flux within its own cloud.

For a homogeneous stationary sphere let $\eta$ be its unscattered escape probability at total reduced extinction. The effective area for removing incident photons is $C=\eta(A+S)$. Repeated isotropic scattering with uniform redistribution throughout the sphere divides this into

$$
C_{\rm abs}=C\,\frac{A}{A+\eta S},\qquad
C_{\rm redist}=C\,\frac{\eta S}{A+\eta S}.
$$

The momentum area for a beam is $C$. This is the [escape probability approximation of Városi & Dwek (1999)](https://arxiv.org/pdf/astro-ph/9905029#page=12) with reduced scattering. More layers resolve the radial distribution of absorption and scattered emission. They cannot resolve a shadow behind a particular cloud.

## Motion and energy

The scalar fluxes $J_N$ and $J_E$ count photons and energy per unit area and time, respectively. Let $H_E$ be the signed radial energy flux. In each group the absorbed power is $A J_E$ and the force is $(A+S) H_E/c$. Return isotropic emission with rates

$$
Q_N=S J_N,\qquad Q_E=S J_E-u\,S H_E/c .
$$

Use the phase velocity $u$ halfway through the **total** impulse, shared by all the layers of one cloud. The scattering work is signed. An inflow opposing the light can add energy to the scattered photons. Scattering alone does not heat the gas or power infrared emission. Pay for gas ionization and grain heating out of true absorption alone.

Transport photon number and energy divided by the nominal group energy as two parallel arrays. Sources start with one nominal energy per photon. Scattering changes the mean energy inside each group. Charge rates still use counts and tabulated cross sections. This captures leading [mechanical work in streaming radiation](https://arxiv.org/abs/1404.4652). It omits radiation drag, aberration and transfer across group edges. Use it for $|u|/c\ll1$, $|u|\tau_{\rm tr}/c\ll1$ and shifts small compared with the widths of spectral features and the distance to ionization thresholds. Here $\tau_{\rm tr}$ is the transport optical depth. A more complete [mixed-frame treatment](https://arxiv.org/abs/2407.18304) is needed in other regimes.

## Molecular clouds

Set `scattering=True` in a [molecular wind](molecular-wind.md) with dust, cloud streams, implicit NEI and instantaneous transfer. Each Lyman–Werner (LW) band has 33 subgroups with different H₂ cross sections. Stars, background and newly emitted light start with the prescribed subgroup weights. Dust has the same continuum cross sections throughout a band. A photon keeps its subgroup through repeated scatterings in a cloud and in the surrounding wind. This preserves the depletion of light in saturated lines. Applying the original weights to scattered light would refill them.

Count absorbed photons to obtain LW pumping and ionization rates. Use the transported energy to calculate molecular and grain heating, fluorescence and recoil. Scattering work is charged once, when light scatters. Work at subsequent LW absorption reduces the escaping fluorescence, keeping the gas heat at 0.4 eV per breakup. The [tests](../tests/test_molecular_scattering.py) solve for all scattering sources simultaneously in each subgroup, including light born in moving clouds. This independent matrix solution uses the same wind rays and synthetic grain opacities. The tests also check heat and radiation budgets in a flared lobe with two cloud layers.

For aligned lines along successive sightlines, request `intensity(..., transmission=True, subgroups=True)`. This returns the scattered intensity in photons/cm²/s/sr per subgroup along with the direct transmission of each subgroup. Apply transmission before summing to the original bands. The default band transmission assumes unfiltered incident light. **All phases share the same line positions and width.** Grain motion changes the energy budget but cannot shift photons into or out of a line. Relative velocities comparable to the assumed 2 km/s Doppler width can therefore make the shielding inaccurate.

## Solve local scattering before transporting light between clouds

For several concentric layers let $W_{ij}$ be the mean scalar flux in layer $i$ from a unit isotropic source in layer $j$, propagated at extinction $A+S$. Write $P$ for the intrinsic group photon emission rate in each layer, $\eta$ for the unscattered exposure to external light and $S$ for the diagonal matrix of scattering areas. Solve two small linear systems with the same matrix,

$$
(I-WS)b=\eta,\qquad (I-WS)y=WP .
$$

The scalar number flux inside a layer is $b J_N^{\rm ext}+y$. Its radial energy flux is $\eta H_E^{\rm ext}$. Since all layers move together, the scalar energy flux is

$$
J_E=b J_E^{\rm ext} + h\nu y
    - (u/c)(b-\eta)H_E^{\rm ext} .
$$

Here $h\nu$ is the nominal group energy. These expressions follow by summing the repeated local emissions $Q_N$ and $Q_E$ above. The photons leaving a layer after redistribution are $\eta S y$ from internal sources and $\eta S b J_N^{\rm ext}$ from the external field. Include the internal contribution in the primary sweep. Use $\eta S b$ as the scattering area in the global iteration. **The force still uses the entire $\eta(A+S)$.** No angular sweep through the individual clouds is needed during global iteration.

For nearly opaque, nearly conservative layers the diagonal entries $1-W_{ii}S_i$ can lose accuracy. The invariant uniform field at unit albedo gives $\eta_i+\sum_j W_{ij}(A_j+S_j)=1$. Compute the diagonal from the positive sum $\eta_i+W_{ii}A_i+\sum_{j\ne i}W_{ij}(A_j+S_j)$. Scale each row by its diagonal before solving. The layer solution is instantaneous even when light travel is enabled between shells. Check that the residence time of light inside a cloud is short compared with the variability being modeled.


## Iteration and budgets

`radhydro.scattered.redistribute` takes the scattering area, the primary light and a function that transports trial isotropic sources. Both sweeps return scalar and radial fluxes followed by any other linear light quantities, with the group axis last. Primary light includes ordinary sources and the initial photon inventory. Each secondary sweep starts empty. A previous scalar field can seed the source shape.

For photon number, write $J=J_0+\lambda J_1$, where $J_1$ is the response to trial source $Q$. Use a separate multiplier for every group,

$$
\lambda=\frac{\sum S J_0}{\sum(Q-S J_1)} .
$$

The sums cover shells and phases. Apply the same multiplier to all secondary fluxes, escape rates and new inventories. The denominator counts the trial photons that are absorbed, escape or remain in flight. This enforces the integrated number balance without changing the primary light. Replace $S J_i$ by $S(J_i-uH_i/c)$ for the energy channels. Update the velocity using the total impulse. Check the resulting global balance to $10^{-12}$ of the primary scattered power.

A first trial in opaque material can give a huge multiplier. For moving phases, limit trial multipliers to two and continue until the global balance holds. Estimate the next trial from the profile of the combined scattering rate, using a [two-point secant step](https://doi.org/10.1093/imanum/8.1.141) to accelerate diffusion. Extrapolation changes only the next trial. Clip it to be nonnegative.

Stop when the sum of absolute source errors per group, divided by the primary scattered rate, is below tolerance. Check the returned error even if the iteration limit is reached. The default limit is 256. Very opaque, nearly conservative scattering can require even more iterations. An exactly balanced global budget gives no guarantee on weakly illuminated layers. Tighten the tolerance and refine the spatial grid there.

The [tests](../tests/test_dust_scattering.py) compare steady and finite-time solutions with a dense matrix solve, preserve a uniform isotropic radiation bath and propagate a moving pulse. A stationary sphere with constant scattering coefficient $\chi_s$, zero absorption and luminosity $L$ emitted uniformly inside $R_\star$ has integrated radial force $\chi_s L (R-3 R_\star/4)/c$. At unit radial depth and $R_\star=R/4$, 64 shells and annuli recover the force and the work at $u/c=\pm0.003$ within 0.2%.

## How much does this matter in M82?

Consider the illustrative reddened spectrum along M82's minor axis in [Coker, Thompson & Martini (2013), Fig. 7](https://arxiv.org/pdf/1305.0834). Keep this spectrum fixed, interpret the luminosity as isotropic equivalent and distribute 30% of C and 90% of Fe in fresh 5–250 nm graphite and silicate. With C/H and Fe/H of $2.70\times10^{-4}$ and $3.16\times10^{-5}$ and $1.4m_p$ per H nucleus, the calculated 0.124–13.6 eV thin acceleration at 1 kpc increases from $3.65\times10^{-10}$ to $5.59\times10^{-10}$ cm/s² with scattering. **Omitting scattering misses 35% of the force.** The 1–6 eV band supplies 41% of the total. Assigning one mean photon energy to each of the three intervals 0.124–1, 1–6 and 6–13.6 eV misses 17% of the force. Four logarithmic groups per interval reduce this error to 2%. Ionizing escape remains uncertain. The published M82 force estimate already includes scattering.

An independent calculation followed 300,000 photon histories with the unpolarized Mie phase functions. Taking [warm structure columns inferred by Lopez et al. (2025)](https://arxiv.org/abs/2502.06934) as the diameter columns of uniform spheres, the one-layer model recovered the force and absorbed power within 0.2% at both $2.4\times10^{20}$ and $1.2\times10^{21}$ cm⁻². At $10^{22}$ cm⁻² the integrated errors were −0.61% and +1.31%, respectively. These checks assume a fixed parallel beam, fresh grains and no gas absorption.

**For narrow shadows and UV images, use the physical extinction $A+C_s$ and an angular phase function.** In a separate 153 nm test at unit diameter extinction depth, a disk ten cloud radii downstream received 53% of the unobscured beam with Mie scattering and 62% with reduced scattering. For a 250 pc source disk viewed at 1 kpc, these values became 92.5% and 93.7%. In a spherical wind at unit radial depth the reduced model underestimated UV luminosity outside the stellar image by 46% while reproducing the force within 0.2%. [Draine (2003)](https://arxiv.org/abs/astro-ph/0304060) discusses the wavelength dependence of the phase function.
