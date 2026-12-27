[Dust](dust.md) · [Loader](../rincewind/dust/draine.py) · [Tests](../tests/test_dust_draine.py)

# Size-dependent graphite and silicate optics

Obtain [Gra_81.gz](https://www.astro.princeton.edu/~draine/dust/diel/Gra_81.gz)
and [suvSil_81.gz](https://www.astro.princeton.edu/~draine/dust/diel/suvSil_81.gz)
from [B. T. Draine's optical properties archive](https://www.astro.princeton.edu/~draine/dust/dust.diel.html).
Keep both compressed files in the same directory. The loader works offline.

```python
import numpy as np
from rincewind.dust.draine import optics_table
from rincewind.radiation.atoms import EV

photon = np.array([0.0124, 10., 20., 500.]) * EV  # erg per photon
table = optics_table("dust-data", photon)
pressure = table.absorption + table.transport       # cm²/g of solid
```

For a plasma network `net`, pass
`optics=optics_table("dust-data", net.photon)` to `mixture(net, ...)`
to match the solver's group energies and ordering. Each opacity has
shape `(radius, material, group)`. Material 0 is graphite
and material 1 is astronomical silicate with the UV feature smoothed.
The default solid densities are 2.2 and 3.8 g/cm³. If you change these
in your grain model, pass the same pair via `density`.

## Interpolation and limitations

The files have 81 grain radii from 0.001 to 10 μm and 241 wavelengths
from 1000 to 0.001 μm (about 0.00124 eV to 1.24 keV). By default the
loader keeps all radii. Pass an increasing `size` array in cm to resample.
The loader rejects requests beyond either grid. It interpolates the
logarithms of the two efficiencies and the value of $1-g$ bilinearly
in log radius and log photon energy. Here $g=\langle\cos\theta\rangle$.
For a compact sphere of radius $a$ and solid density $\rho$, each
mass opacity is $3Q/(4\rho a)$. Transport scattering includes the
factor $1-g$. Some X-ray entries round $g$ to one, giving zero
transport scattering despite appreciable total scattering.

Group energies sample the spectrum at discrete points. Wide groups can
miss spectral features. The evolving grain model interpolates the returned
opacities in log radius and uses approximate size scalings outside that
grid. Retaining the native grid avoids an extra radius interpolation.

The pressure opacity in the example includes scattering in the
single-scattering limit. An absorption-only transfer calculation
uses the absorption opacity for both heating and force. Loading
this table does not change the [infrared emission law](dust-infrared.md).

The graphite file dates to 1993 and assumes randomly oriented spheres
with the 1/3–2/3 approximation at 25 K. The smoothed silicate file dates
to 1999. These files omit the later X-ray edge refinements of
[Draine (2003)](https://ui.adsabs.harvard.edu/abs/2003ApJ...598.1026D/abstract).
They also omit PAH bands. Cite
[Draine & Lee (1984)](https://ui.adsabs.harvard.edu/abs/1984ApJ...285...89D/abstract),
[Laor & Draine (1993)](https://ui.adsabs.harvard.edu/abs/1993ApJ...402..441L/abstract)
and [Weingartner & Draine (2001)](https://ui.adsabs.harvard.edu/abs/2001ApJ...548..296W/abstract)
when using these data.

## Verification

These are the SHA-256 hashes of the two compressed inputs.

```text
da056be01a700e2f85ed526624ec32eca38965f1133d357e1c0aee3ac638c9d0  Gra_81.gz
fbd1d6f1aad4c945f0ef3437cf0da39a99f1b00f105652a4e687bc03c2bf67c8  suvSil_81.gz
```

```sh
(cd dust-data && sha256sum Gra_81.gz suvSil_81.gz)
RINCEWIND_DRAINE=dust-data python -m unittest discover -s tests -p test_dust_draine.py
```

Without the environment variable, only the synthetic tests run. They
exercise both interpolation axes, the mass normalization, backward and
forward scattering, material order, and the bounds.

The optional tests check individual entries and integrate absorption
over blackbody spectra at 100 K and 39,810 K for 0.1 μm grains.
Both materials agree to within 0.2% with the independent averages in
[planck_Gra.gz](https://www.astro.princeton.edu/~draine/dust/diel/planck_Gra.gz)
and [planck_suvSil.gz](https://www.astro.princeton.edu/~draine/dust/diel/planck_suvSil.gz).
The tests include the four reference values, so these two files are optional.
Their SHA-256 hashes are

```text
ba4848c1a4c4c77403b8bb1022121cdd22147a31f1640f75e560a0ad5ac8cbe6  planck_Gra.gz
d2fb7ee45f80d84297851b4c5d2946a4cde3cea791e0c58fb34063abbdea847e  planck_suvSil.gz
```

The graphite pressure averages disagree. At 39,810 K and 0.1 μm,
integrating $Q_{\rm abs}+(1-g)Q_{\rm sca}$ gives 1.462. The separate
Planck table reports 2.588, near the integrated extinction efficiency
of 2.540. Rincewind uses the wavelength-dependent angular correction.

## Why size resolution matters

Uniform erosion removes small grains first. Consider a
[Mathis, Rumpl & Nordsieck (1977)](https://adsabs.harvard.edu/pdf/1977ApJ...217..425M)
size law $dn/da_0\propto a_0^{-3.5}$, adopting 5–250 nm for both
materials. Removing a thickness of 20 nm leaves **38.3% of the solid mass**.
For the 13.6–100 eV part of a 40,000 K blackbody, the fractions of the
initial pressure cross section left are **13.4% for graphite and 15.2%
for silicate**. The corresponding absorption fractions are 12.8% and
15.0%. Holding opacity per gram fixed at its initial value would
overestimate the ionizing force by factors of 2.85 and 2.52 at fixed
incident flux. The optional erosion test reproduces these fractions.

For each material, the reference area per initial mass at thickness
$0\le d<a_{\max}$ is

$$
\frac{A(d)}{M(0)}=
\frac{\int_{\max(a_{\min},d)}^{a_{\max}} a_0^{1/2}
  (1-d/a_0)^3\,\bar\kappa(a_0-d)\,d\ln a_0}
{2(\sqrt{a_{\max}}-\sqrt{a_{\min}})} .
$$

Here $\bar\kappa$ is the energy-flux-weighted absorption or pressure
opacity per gram of surviving solid. Use the model's linear interpolation
of mass opacity in log radius on the native Princeton grid. Split the
integral at the original radii $a_i+d$ corresponding to opacity knots
$a_i$. Doubling the Gauss–Legendre order within each interval from
8 to 16 changes either area by less than $10^{-12} A(0)$.

The table gives maximum absolute area errors over thicknesses of 0–200 nm
in steps of 0.5 nm, both materials, and four incident spectra. These are
a 30 K blackbody (0.00124–0.124 eV), a 40,000 K blackbody in two bands
(1–13.6 and 13.6–100 eV), and thermal bremsstrahlung at $kT=0.4$ keV
(0.3–1 keV). Doubling from 128 to 256 log energy bins per band changes
the mean absorption and pressure opacities by less than 0.04%.

| Sizes per material | Absorption error / $A(0)$ | Pressure error / $A(0)$ | Absorption error / $A(d)$ | Pressure error / $A(d)$ |
|---:|---:|---:|---:|---:|
| 4 | 2.16% | 2.54% | 28.3% | 31.0% |
| 8 | 0.394% | 0.431% | 6.13% | 6.60% |
| 16 | 0.0605% | 0.0472% | 1.37% | 1.65% |

The last two columns include only cases with at least 1% of the mass
left. The largest surviving grains are poorly sampled near complete
destruction. Increase `sizes` and check convergence for the actual
irradiating spectrum. This test prescribes erosion depth and excludes
changes in the radiation field, growth, and mixing.

## Comparison with the built-in Mie model

Sampling the [built-in model](dust-optics.md) at the same radii and
energies gives these ratios of initial pressure area to the Princeton
result after integration over the size distribution.

| Material | 30 K infrared | 1–13.6 eV | 13.6–100 eV | 0.3–1 keV |
|---|---:|---:|---:|---:|
| Graphite | 0.665 | 1.004 | 0.993 | 0.913 |
| Silicate | 0.989 | 0.999 | 1.030 | 0.977 |

The ionizing pressure fractions after 20 nm of erosion are 13.51%
and 15.13% with the built-in model. The largest difference in initial
opacity is in the infrared for graphite. These comparisons include
changes in the underlying dielectric functions as well as fit and
interpolation errors. In the X-ray band, splitting the integral at
every fitted refractive-index knot changes the 256-bin absorption and
pressure means by less than 0.13%. Individual groups near absorption
edges can disagree much more strongly.
