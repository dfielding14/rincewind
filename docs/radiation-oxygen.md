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
from rincewind import radiation as rt
from rincewind.radiation import oxygen

# Extend beyond 1 keV to include harder photons that ionize O VII and O VIII.
bins = np.unique(np.r_[rt.groups(8), oxygen.EDGES, np.geomspace(1.e3, 1.e4, 25)])
stars = rt.blackbody(bins, 4.e4, 1.e54)  # K, photons/s
gas = rt.evolve(data, units, bins, stars, cooling=rt.free_free,
                rays=2, substeps=2, save_flux=True)
x = oxygen.evolve(data, gas, substeps=2)  # [time, shell, charge]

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
inner = oxygen.cross_sections(gas["energy"], inner=True)
gamma = gas["flux"][-1].sum(axis=0) @ sigma.T              # [shell, 8], s^-1
fixed = oxygen.equilibrium(gas["temperature"][-1], ne=gas["ne"][-1], photo=gamma)
tau = N[:8] @ (sigma + inner)                              # radial depth per group
```

The equilibrium comparison requires positive electron densities. Large
oxygen optical depths at relevant energies invalidate the trace approximation.
Check other sightlines separately. Columns alone do not give line luminosities.

## How the fractions evolve

For charge $q=0,\ldots,7$ the net transition rate per oxygen nucleus is

$$
J_q=(n_e C_q + \Gamma_q)x_q - n_e A_{q+1}x_{q+1}, \qquad
\dot x_q = J_{q-1}-J_q ,
$$

with $J_{-1}=J_8=0$. Here $C$ and $A$ are impact and recombination
coefficients in cm³/s. The scalar photon flux integrated over each group
times its cross section gives that group's contribution to $\Gamma$.
`oxygen.step(T, ne, x, dt, photo=gamma)` advances one or more parcels
at fixed conditions in K, cm⁻³ and seconds. It returns a two-dimensional
array even for one parcel. Backward Euler gives a tridiagonal system.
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

K ionization of O VI leaves bound O VII and is included. K absorption
by O I–V can eject additional electrons through Auger decay. This model
omits those events. Multiply the scalar flux by `inner.T` to estimate
their rates. Compare the resulting exposure over a flow time with the
fractions of interest. The omission can matter in a hard radiation field
even when the total oxygen optical depth is small.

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
