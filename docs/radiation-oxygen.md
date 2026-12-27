# Oxygen along a wind trajectory

The optional [oxygen module](../rincewind/radiation/oxygen.py) follows nine
fractions from neutral O I to bare O IX. Hydrogen and helium set the electron
density and attenuate the radiation. Oxygen is a trace species. Its rates do
not change the photon budget, temperature, electron density or gas motion.

## Measure columns in a spherical wind

Start with the snapshots `data` and the physical `units` from the
[H/He guide](radiation.md). Resolve the oxygen edges **before** computing
the radiation field. Here the stellar spectrum and abundance are examples.

```python
import numpy as np
from rincewind import radiation as rad
from rincewind.radiation import oxygen

# Extend beyond 1 keV to include harder photons that ionize O VII and O VIII.
bins = np.unique(np.r_[rad.groups(4), oxygen.EDGES, np.geomspace(1.e3, 1.e4, 13)])
stars = rad.blackbody(bins, 4.e4, 4.e50)  # K, photons/s
gas = rad.evolve(data, units, bins, stars, remap_order=2, save_flux=True)
x = oxygen.evolve(data, gas)  # [time, shell, charge]

# One-sided radial columns through the entire grid at the last snapshot.
O_H = 4.9e-4
dN = O_H * gas["nH"][-1] * np.diff(gas["edges"][-1])
N = dN @ x[-1]
print("O VI, O VII, O VIII [cm^-2]", N[5:8])
print("CIE [cm^-2]", (dN @ oxygen.equilibrium(gas["temperature"][-1]))[5:8])
```

Repeat with `cooling=None`, then also set `stars` to zero to separate
delayed recombination from photoionization. Recompute H/He in each run
to include the change in electron density and opacity. The default gas
spectrum approximates the archived bolometric loss with a free-free
continuum. Lines and recombination continua can change the hard photon
rates substantially. Use a tabulated spectrum to test this.

For a local equilibrium comparison including radiation, hold the last
interval's mean field and the final electron density fixed. Also check how
much bound-free absorption the passive approximation omits.

```python
sigma = oxygen.cross_sections(gas["energy"])               # [8, group], cm^2
sigma_K = oxygen.cross_sections(gas["energy"], inner=True)
field = gas["flux"][-1].sum(axis=0)                       # add both sources
fixed = oxygen.equilibrium(gas["temperature"][-1], ne=gas["ne"][-1],
                           photo=field @ sigma.T, inner=field @ sigma_K.T)
tau = N[:8] @ (sigma + sigma_K)                           # radial depth per group
```

The equilibrium comparison requires positive electron densities. Large
oxygen optical depths at relevant energies invalidate the trace approximation.
Check other sightlines separately. Columns alone do not give line luminosities.

For the 128-cell, 700-interval wind of the H/He guide, keeping every
tenth profile gives these radial columns at 2.94 Myr in cm⁻².

| Oxygen calculation | O VI | O VII | O VIII |
|---|---:|---:|---:|
| Evolved | $1.91\times10^{11}$ | $6.61\times10^{11}$ | $4.90\times10^{11}$ |
| Local equilibrium with both sources | $2.65\times10^{11}$ | $6.02\times10^{12}$ | $5.05\times10^{12}$ |
| Collisional equilibrium | $2.63\times10^{11}$ | $6.03\times10^{12}$ | $5.03\times10^{12}$ |

Here the O VII and O VIII columns depend more on the ionization history
than on the equilibrium response to the present light. The peak oxygen
optical depth is 0.18 near 60 eV and 0.042 above the O V edge. Use the
table to check the example. Keeping every fifth profile lowers the
evolved O VI column by 13% and changes O VII and O VIII by less than 1%.
The assumed composition of the injected material also matters.

## How the fractions evolve

Let $J_q$ count the net rate per oxygen nucleus at which charge crosses
the boundary between $q$ and $q+1$. Then

$$
J_q=(n_e C_q+\Gamma_q+D_q)x_q +D_{q-1}x_{q-1}
      - n_e A_{q+1}x_{q+1}, \qquad
\dot x_q = J_{q-1}-J_q ,
$$

with $J_{-1}=J_8=0$ and no contribution from charge $-1$. Here $C$ and
$A$ are impact and recombination coefficients in cm³/s. A photon can remove
one electron (rate $\Gamma$) or two (rate $D$), in s⁻¹. A jump by two stages
can cross the boundary from either $q$ or $q-1$.

`oxygen.step(T, ne, x, dt, photo=field @ sigma.T, inner=field @ sigma_K.T)`
advances one or more parcels
at fixed conditions in K, cm⁻³ and seconds. It returns a two-dimensional
array even for one parcel. Backward Euler gives a banded system.
The elimination uses nonnegative terms and conserves the sum of the fractions.

`oxygen.evolve` uses the H/He mass remap and assumes a uniform oxygen
abundance. Initially the gas is in collisional ionization equilibrium (CIE).
Injected wind is fully stripped. Inflow has the initial composition of the
outermost shell. Override `initial`, `wind` or `reservoir` with nine
fractions, or supply `initial` per shell. Each substep uses the interval's
mean flux and interpolates temperature and electron density. Accuracy is
first order in time. Check the output cadence and spatial resolution
independently of `substeps`. Rapid cooling or mixing between snapshots
can erase the thermal history on which high ion fractions depend.

## Atomic data and limits

The [rate table](../rincewind/radiation/oxygen_rates.txt) uses
[CHIANTI 11.0.2 oxygen data](https://sohoftp.nascom.nasa.gov/solarsoft/packages/chianti/dbase/o/)
for low-density gas with ground-state ions and Maxwellian electrons.
The [builder](../study/build_oxygen_rates.py) checks the input digest and
integrates the direct ionization cross sections. The rates include
excitation–autoionization and radiative and dielectronic recombination.
To regenerate the table, run

```sh
python study/build_oxygen_rates.py oxygen_rates.txt
```

The module interpolates cubic splines of log rate against log temperature
over $10^3$–$10^{8.5}$ K. Recombination fits extend beyond their reference
grids above $10^7 q^2$ K for initial charge $q$. The nonrelativistic
treatment needs caution above $10^8$ K. Charge exchange with hydrogen
and helium is omitted. Avoid interpreting low stages in partially neutral
gas, or hot ions mixed into it, without accounting for this process.

Follow [CHIANTI's citation guidance](https://www.chiantidatabase.org/referencing.html)
including [Dere et al. (1997)](https://doi.org/10.1051/aas:1997368)
and [Dufresne et al. (2024)](https://doi.org/10.3847/1538-4357/ad6765).
The ionization data come from [Dere (2007)](https://doi.org/10.1051/0004-6361:20066728)
and the [O V revision](https://doi.org/10.3847/1538-4365/acec79)
using [Fogle et al. (2008)](https://doi.org/10.1086/525256).
The recombination data come from [Badnell (2006)](https://doi.org/10.1086/508465)
and the [dielectronic recombination project](https://amdpp.phys.strath.ac.uk/tamoc/DATA/DR/pub.html).

[Verner et al. (1996)](https://www.pa.uky.edu/~verner/dima/photo/photo.dat)
give the outer-shell fits. At each K edge switch to the Verner & Yakovlev
(1995) subshell fits as in [PHFIT2](https://www.pa.uky.edu/~verner/dima/photo/phfit2.f).
The modeled group centers must be at or below 50 keV. Photons above 113.9 eV
can create O VI from O V. Above 138.1 eV they can also destroy O VI.
Producing O VIII from O VII requires 739.3 eV and stripping O VIII requires
871.4 eV. These are the fitted edges.

K ionization of O VI leaves bound O VII and is included in `photo`.
K absorption by O I–V is counted separately in `inner`. The solver
splits it into $\Gamma$ and $D$ using [Kaastra & Mewe (1993), Table 2](https://articles.adsabs.harvard.edu/pdf/1993A%26AS...97..443K#page=8).
As in [Cloudy C17.03](https://data.nublado.org/cloudy_releases/c17/),
the probability of ejecting a second electron by Auger decay is
0.9906, 0.9891, 0.9871, 0.9904 and 1 for O I–V, respectively.
These are approximate yields. For example, [Gorczyca et al. (2006)](https://doi.org/10.1086/501003)
find a small single-electron yield for O V. The model also omits
resonances and events ejecting three or more electrons.

## Checks

The [tests](../tests/test_radiation_oxygen.py) compare the time evolution
to a matrix exponential, check the stiff limit and propagate photons
between the O V and O VI edges through H/He. The peak CIE fractions of
O VI, O VII and O VIII agree to within 0.01 with
[Bryans et al. (2009), Table 2](https://doi.org/10.1088/0004-637X/691/2/1540)
on the published 0.1-dex grid. This compilation shares atomic inputs
with CHIANTI. The same peaks differ by up to 0.042 from
[Gnat & Sternberg (2007), Table 2a](https://doi.org/10.1086/509786).
The absolute relaxation times are also checked against
[Smith & Hughes (2010), Fig. 1](https://arxiv.org/pdf/1006.0254#page=3).
For a wind study that couples a larger ion network to heating, cooling
and radiation, see [Sarkar et al. (2022)](https://arxiv.org/abs/2203.15814).
