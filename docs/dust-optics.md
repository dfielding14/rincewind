[Dust](dust.md) · [Sphere calculation](../rincewind/dust/optics.py) · [Tests](../tests/test_dust_optics.py) · [Alternative sphere tables](dust-tables.md)

# Grain absorption and scattering

Grains absorb energy and redirect light. For a beam, the cross section
for removing photons from the incident direction is
$C_{\rm ext}=C_{\rm abs}+C_{\rm sca}$. The cross section for transferring
momentum along the beam in a single interaction is
$C_{\rm pr}=C_{\rm abs}+C_{\rm tr}$, where
$C_{\rm tr}=(1-\langle\cos\theta\rangle)C_{\rm sca}$.
For elastic scattering, only $C_{\rm abs}$ removes radiant energy in
the grain frame. At 1 keV a 0.1 μm grain can scatter strongly while
transferring on average less than $10^{-4}$ of the incident longitudinal
momentum per scattered photon.

The default in `mixture(net)` samples each energy in `net.photon`
directly. No within-group spectrum is assumed. Use narrow groups near
absorption edges, or supply pre-averaged opacities if the spectrum is
known. Cross sections alone do not implement angular redistribution or
multiple scattering. The [infrared emission model](dust-infrared.md)
has its own opacity law.

## Tables and evolving populations

```python
import numpy as np
from rincewind.dust.optics import default_optics
from rincewind.radiation.atoms import EV

photon = EV * np.array([0.128, 5.7, 20., 1000.])  # erg
table = default_optics(photon, size=[1.e-6, 1.e-5])  # radii in cm
kappa_pr = table.absorption + table.transport  # cm²/g of solid
```

An `Optics(size, absorption, scattering, transport)` table has shape
`(radius, material, group)` for each mass opacity. Index 0 is graphite
and index 1 is astronomical silicate with the composition MgFeSiO₄.
The solid densities are 2.2 and 3.8 g/cm³, respectively, following
[Draine (2003), §§2.1–2.2](https://arxiv.org/pdf/astro-ph/0308251).
For a spherical grain of radius $a$, density $\rho$ and efficiency $Q$,
$\kappa=3Q/(4\rho a)$. Changing `density` rescales this mass
normalization and leaves the refractive index unchanged. Use consistent
densities for the table and the grain population.

`cohort_opacities(model, state, groups=None)` returns areas in cm² with
shape `(..., cohort, group)`. Optionally pass a vector of group indices.
`opacities(model, state)` sums over cohorts. For cohort mass $M$
and count $N$, the lookup uses $a=[3M/(4\pi\rho N)]^{1/3}$ and returns
$M\kappa(a)$. With [mixed size bins](dust-evolution.md#mixing-fresh-and-eroded-grains),
use the area-weighted radius $\langle a^3\rangle/\langle a^2\rangle$.
Empty cohorts contribute zero. The JAX lookup interpolates
each mass opacity linearly in $\ln a$. Using common weights preserves
nonnegativity and the bound $0\le C_{\rm tr}\le 2 C_{\rm sca}$.

The default grid has 81 logarithmically spaced radii from 0.0003 to
1 μm. Custom grids may span 0.0001–10 μm. Above the last knot the
lookup holds the mass opacities fixed. Below the first knot absorption
per gram stays fixed and both scattering opacities scale as $a^3$.
These powers approximate Rayleigh scattering at fixed refractive index
when $2\pi a/\lambda\ll1$. The asymmetry stays at its first-knot value.
Cover the expected sizes with the table, especially for X-rays and
growing grains. Bulk optical constants become unreliable for
molecular-sized grains. Polycyclic aromatic hydrocarbons, porosity and
grain alignment are omitted.

## Optical constants and sphere calculation

Setup evaluates Mie theory for homogeneous spheres using an original
compact fit to [Draine's 2003 dielectric functions](https://www.astro.princeton.edu/~draine/dust/dust.diel.html)
at 20 K. The fitted energy range is $10^{-4}$–$10^4$ eV.
The code contains regression coefficients and runs without downloading
data. [Draine & Lee (1984)](https://ui.adsabs.harvard.edu/abs/1984ApJ...285...89D/abstract)
and [Laor & Draine (1993)](https://ui.adsabs.harvard.edu/abs/1993ApJ...402..441L/abstract)
describe the underlying materials. [Draine (2003)](https://arxiv.org/abs/astro-ph/0308251)
updates the X-ray response and absorption edges.

For complex index $n+ik$ and energy $E$ in eV, the fit is piecewise
linear in $\ln E$ for $\mathrm{asinh}[(n-1)(1+(E/20)^2)]$ and $\ln k$.
The first transform resolves the weak refractive contrast at high energy.
Knots and coefficients minimize squared residuals on a logarithmic
energy grid, with additional weight on the native X-ray samples.
This compression smooths some fine structure and does not enforce the
Kramers–Kronig relations.

Below 44 eV the graphite calculation treats the two optical axes
separately and averages their **efficiencies** with weights $1/3$ parallel
and $2/3$ perpendicular to the crystal axis. To retain the infrared
size dependence, the fit separates out the free-carrier contribution
$-\Omega_p^2/[E(E+i\Gamma)]$ to the dielectric function, with
$\Gamma=\Gamma_0+b/a$, and one vibrational oscillator per axis.
The two published graphite radii constrain the damping. At and above
44 eV the axes use a common fitted index. The silicate index is
independent of radius.

The [Mie series](https://miepython.readthedocs.io/en/latest/07_algorithm.html)
uses $x=2\pi a/\lambda$ and multipoles through
$L=\lfloor x+4x^{1/3}+2\rfloor$. To resolve forward scattering, the
calculation adds nonnegative terms. Writing $a_l,b_l$ for the electric
and magnetic coefficients and setting both to zero at $L+1$ gives

$$
Q_{\rm tr}=\frac{2}{x^2}\sum_{l=1}^{L}
\left[
\frac{l(l+2)}{l+1}\left(|a_{l+1}-a_l|^2+|b_{l+1}-b_l|^2\right)
+\frac{2l+1}{l(l+1)}|a_l-b_l|^2
\right].
$$

Expanding the squares recovers the usual first angular moment subtracted
from total scattering. The setup cost grows with $x$. The evolution
uses only the resulting table.

## Accuracy checks

The offline tests check the Rayleigh limit,
[Wiscombe's sphere benchmarks in Prahl §§205–206](https://scattport.org/images/scattering-code/prahl-mie.pdf#page=62),
and [historical sphere tables](dust-tables.md). For 0.01 μm grains at
1 and 2 keV the absorption per gram agrees within 3% with the
photoabsorption-dominated NIST elemental attenuation coefficients for
[carbon](https://physics.nist.gov/PhysRefData/XrayMassCoef/ElemTab/z06.html)
and the mass-weighted values for
[oxygen](https://physics.nist.gov/PhysRefData/XrayMassCoef/ElemTab/z08.html),
[magnesium](https://physics.nist.gov/PhysRefData/XrayMassCoef/ElemTab/z12.html),
[silicon](https://physics.nist.gov/PhysRefData/XrayMassCoef/ElemTab/z14.html)
and [iron](https://physics.nist.gov/PhysRefData/XrayMassCoef/ElemTab/z26.html).

The optional test compares the default fit and radius interpolation with
the same Mie solver using the original indices directly. The table shows
the 95th percentile of the absolute fractional error in $C_{\rm pr}$.
One sample uses 601 equally spaced log energies from 0.001 to 1000 eV.
The other uses the published energy knots within the fit range, which
concentrate near sharp features.

| Material | Radius (μm) | Log energies | Published knots |
|---|---:|---:|---:|
| Graphite | 0.01 | 2.2% | 3.6% |
| Graphite | 0.10 | 1.0% | 1.5% |
| Silicate | 0.01 | 3.4% | 8.1% |
| Silicate | 0.10 | 2.6% | 7.3% |

The largest pressure error in these samples is 19% near the Fe K edge.
This comparison measures compression and interpolation errors at two
radii. It excludes the uncertainty in the materials and the error from
sampling a broad photon group at one energy. The graphite pressure
opacity averaged over a 30 K blackbody and the initial MRN size
distribution ($dn/da\propto a^{-3.5}$) is about one third lower than in the
[historical sphere tables](dust-tables.md).

To repeat the test, put the five optical-constant files from
[Princeton](https://www.astro.princeton.edu/~draine/dust/dust.diel.html)
in a directory and set `RINCEWIND_DRAINE_INDEX` to its path.
The SHA-256 hashes identify the numerical inputs.

```text
31072857d3fe8acf08bf58d02dd2ea12b0fd9480ee284450ad68c7ea416afb6b  callindex.out_silD03
87c609d3ddda2bc0bc5f2343f9b56bbd517fc5833e0754e6a628c8a5c6235a0b  callindex.out_CpaD03_0.01
518670c9a850f3a3b5c3d011d3809088a6f6c1aaf0f3ebc8316574f1d55005a5  callindex.out_CpaD03_0.10
663d2939905710d61706d75f52e28ca819fcc5ecde1be2d2971b23c127a351d9  callindex.out_CpeD03_0.01
7cf5e0dae097e8d8b385606176825501c3f5094dbba2a6a7fb68fda0ca792013  callindex.out_CpeD03_0.10
```

```sh
RINCEWIND_DRAINE_INDEX=dust-data python -m unittest discover -s tests -p test_dust_optics.py
```
