[Halo accretion](halo-accretion.md) · [Evolving the ions](radhydro.md) · [Code](../study/halo_uvb.py)

# Illuminate a cooling flow from outside

A cloud can receive more hydrogen-ionizing light and *less* helium-ionizing light when you change the background model. At redshift zero, changing from HM12 to FG20 increases the H I photoionization rate by 62% and decreases the He II rate by 48% on the 56-group grid. Use the whole spectrum for each model and redshift.

## Prepare the spectra

Use the frequencies and optically thin rates from [Faucher-Giguère (2020)](https://doi.org/10.1093/mnras/staa302) and the galaxies-plus-quasars background from [Haardt & Madau (2012)](https://doi.org/10.1088/0004-637X/746/2/125). The author releases are [FG20, October 27, 2020](https://galaxies.northwestern.edu/uvb-fg20/) and [CUBA v6.3, November 2011](https://www.ucolick.org/~pmadau/CUBA/DOWNLOADS.html). The reader checks the SHA-256 of each input. Run from the repository root.

```sh
mkdir -p uvb
curl -fL https://galaxies.northwestern.edu/files/2020/10/fg20_102720_rescaled.zip -o uvb/fg20_102720_rescaled.zip
curl -fL https://www.ucolick.org/~pmadau/CUBA/Media/UVB.out -o uvb/UVB.out
curl -fL https://www.ucolick.org/~pmadau/CUBA/Media/photorates.out -o uvb/photorates.out
RINCEWIND_UVB=uvb PYTHONPATH=. python tests/test_halo_uvb.py
```

## Set the boundary intensity

In the [ten-element halo example](halo-accretion.md#solar-gas), `tables["edges"]` are **photon** energies in eV. `edges` are **shell** radii in cm. Start with just the background. The defaults leave the stellar and mechanical sources off.

```python
from study.halo_uvb import background

sky = background(tables["edges"], redshift=1., model="FG20", directory="uvb")
w = radhydro.Wind(edges, R, net, potential=phi, reservoir=flow,
                  background=sky, self_light=False, mode="nei")
start = w.initial_flow(flow)
```

This switches the light on in gas initially in collisional ionization equilibrium. A callable reservoir such as `flow` continues supplying gas with collisional ion fractions. To represent long exposure upstream, supply the incoming fractions explicitly with `radhydro.Reservoir(inner, outer, ions)`. Choose and record the initial fractions separately. For instance, `w.initial(nH, temperature, velocity)` balances the unattenuated sky at the specified temperatures. Neither choice by itself makes the hydrodynamic profile steady with radiation. For a control with the halo's own photons, set `self_light=True` while leaving the incident sky and gas supply unchanged.

The intensity entering the outer sphere in group $g$ is

$$
 I_g=\frac{1}{h}\int_{E_g}^{E_{g+1}} J_\nu(E)\,d\ln E
 \quad [\mathrm{photons\, cm^{-2}\, s^{-1}\, sr^{-1}}].
$$

Give `background` the **per-steradian** vector. For radius $R_{\rm out}$ the incoming photon rate is $4\pi R_{\rm out}^2\,\pi I_g$. In transparent gas the absorption rate per ion is $4\pi\sum_g I_g\sigma_g$. The ray solver supplies these angular factors and accounts for absorption inside the sphere. Setting the redshift changes only the incident spectrum. It leaves the mass, age and size of the halo to the caller.

## Check the accuracy

With the [separate atomic archive](sarkar.md#specify-the-wind), save background vectors and compare rates offline.

```sh
python -m study.halo_uvb allpaper.npz uvb --redshift 0 1 2 3
```

The three NPZ files in `uvb` each contain `model`, `edges`, `energy`, `redshift` and `background[redshift_index, group]`. The CSV compares the published thin rates, numerical integrals up to 50 keV and over the bands alone, and the rates at the representative group energies. The continuous integrals use [Verner et al. (1996)](https://www.pa.uky.edu/~verner/photo.html). Each row gives ionizations per second and excess photoelectron energy in erg per second per target ion. The group approximation for H and He heating is $4\pi\sum_g I_g \sigma_g (E_g^{\rm rep}-E_{\rm ion})$ with energies in erg.

| $z$ | FG20 H I | HM12 H I | FG20 He II | HM12 He II |
|---|---:|---:|---:|---:|
| 0 | 3.593e−14 | 2.213e−14 | 2.795e−16 | 5.422e−16 |
| 1 | 6.786e−13 | 3.939e−13 | 5.861e−15 | 7.675e−15 |
| 2 | 1.131e−12 | 9.151e−13 | 8.313e−15 | 1.241e−14 |
| 3 | 9.109e−13 | 8.052e−13 | 2.820e−15 | 3.483e−15 |

These are optically thin rates in s⁻¹ on the 56-group grid. The fixed `allpaper.npz` background reproduces the grouped HM12 rates at $z=0$ to within 0.52% for H and He ionization and heating. At $z=0,1,2$, both models' grouped rates agree with their published rates to within 3.36% for ionization and 2.12% for heating. This comparison includes partial cancellation of errors. Comparing to the *in-band* continuous integrals isolates the effect of grouping.

| Groups | Maximum ionization error at $z=0,1,2$ | Maximum heating error at $z=0,1,2$ |
|---|---:|---:|
| 56 (`allpaper.npz`) | 3.27% | 3.95% |
| 192 (`pluto_fine.npz`) | 0.62% | 0.86% |

Including $z=3$ raises the 56-group errors to 4.16% and 5.91%. The lost 2.5–50 keV tail contributes less than 0.022% to H and He heating for these two models. **These bounds apply only to unattenuated H and He.** Metal edges can fall deep within a group. For example, the O V single-ionization rate is 10–14% high in the FG20 calculation at the four redshifts. Check the spectrum and opacity for the ions you plan to measure.

The [flow driver](../study/halo_flow.py) accepts the saved NPZ directly. For a short check, start a halo at $z=0$ with incoming ions and the initial gas in balance with the sky.

```sh
python -m study.halo_flow allpaper.npz trial uvb --sky uvb/fg20.npz --initial sky --cells 64 --clocks 0 .01
```

Use a new output directory for each run. Change `--sky-redshift` alone to vary the incident spectrum at fixed halo parameters. Change `--redshift` to vary the halo and incident redshift together.

## Let the background evolve

Here the gas starts in a halo at $z=1$. In one crossing time of the halo, $R_{200c}/V_{200c}\simeq810$ Myr, the cosmic redshift falls to about 0.82. Prepare several epochs through the end of the experiment.

```sh
python -m study.halo_uvb allpaper.npz uvb --models FG20 --out evolving \
    --redshift 1 .975 .95 .925 .9 .875 .85 .825 .8
python -m study.halo_flow allpaper.npz trial-fade both --mass 1e11 \
    --metallicity 1 --sonic .03 --redshift 1 --initial sky \
    --sky evolving/fg20.npz --evolve-sky --clocks 0 1 10 33.33333
```

Repeat in a new directory without `--evolve-sky` for a control at constant intensity. With `--initial sky` the initial charges balance the attenuated external light. The initial density, velocity and pressure come from a dark cooling flow. They can readjust even in the control. The potential, gas supply condition and incoming charge fractions stay fixed throughout. This experiment isolates the spectrum's history within the halo.

The driver reads the starting spectrum and all spectra at lower redshift. It converts each redshift to a [cosmic age](halo-scales.md), measures elapsed seconds from the start, and stops if the requested evolution would outlast the archive. `Wind` interpolates the photon intensity in each band linearly in **elapsed time**. Halve the redshift spacing to check accuracy. The checkpoint identifies the entire forcing history. In a saved profile, `redshift` labels the fixed halo, `sky_redshift` labels the evolving sky and `background` is the spectrum at the output time.

The initial snapshot `0.npz` also keeps the input spectra, elapsed seconds and redshifts as `sky_spectra`, `sky_ages` and `sky_redshifts`. Supply the same spectra and redshifts to `build` when resuming from the checkpoint.

## What happens between samples?

- Interpolate $J_\nu$ linearly in redshift. Between frequencies use power laws, or linear intensity in $\ln E$ if an endpoint vanishes. Integrate each segment analytically. Keep both sides of repeated wavelengths in HM12. Count only the overlap with the published spectrum. FG20 starts at 1.36 eV, partway through the first group.
- FG20 brackets the H I and He II edges with distinct samples. Extend the nearest value on each side to the respective edge. This keeps the large nonionizing UV intensity below the H I edge.
- The first two samples above the He II edge are at 4.01 and 4.51 Ry. Power laws between the sparse samples above this edge give a continuous He II ionization rate 21% below the published value at $z=2$ and 33% below at $z=3$. We hold $J_\nu$ at the lower-frequency sample in each interval from 4 to 10 Ry. The resulting continuous He II rates agree within 0.52% for ionization and 2.90% for heating at all four redshifts. **This is our reconstruction choice.** The match to He II helped select it. Use `model="FG20-smooth"` to repeat the calculation with power laws there. Above 10 Ry both variants use power laws.
- The FG20 files used are `fg20_spec_nu.dat` and `fg20_treecool_thin.dat`. The archive also includes effective reionization rates and rescaled heating for the intergalactic medium. Those adjustments have no corresponding incident spectrum here. A homogeneous exterior is an approximation near He II reionization, particularly at $z=3$. Local sources and intervening columns outside the sphere need separate treatment.
