# Can the wind power the Hα wings in J1416+1223?

Under the nominal observing conditions, a spherical wind must emit **at least
$4.46\times10^{41}$ erg/s in Hα** if the rest of the light comes from centered
Gaussian components with velocity dispersions up to 72 km/s. This bound
allows an arbitrary mixture of such components. For comparison, the central
seven of 21 slit rows contain 72.1% of the light at 150–300 km/s from line
center. Any wind model should explain how so much light comes from such a
small projected region.

Use [balmer.py](balmer.py) to fit the optical spectrum and [balmer_bound.py](balmer_bound.py)
to calculate the limit. Both need only NumPy and SciPy. Run from the checkout.

```sh
python -m study.classy.balmer_bound
python -m unittest study.classy.test_balmer
```

## Fit once, after adding the emitting phases

```python
from study.classy.balmer import Balmer

ha = Balmer([0.27, 0.5, 1.0])          # boundaries of two spherical shells, kpc
cool = ha.predict([180, 300], [3e41, 2e41], 40.)
warm = ha.predict([230, 420], [1e41, 1e41], 60.)
wind = cool + warm
print(ha.loglike(wind))
print(ha.flux, ha.nuisance(wind)["total"])
```

The numbers are illustrative. For each phase supply radial speeds in km/s,
**total** Hα luminosities in erg/s per shell and one-dimensional Gaussian
dispersions in km/s including thermal motion. The code adds instrumental
broadening. Each bin contains the sum of both signs of velocity, in units
of $10^{-16}$ erg cm⁻² s⁻¹. Call `predict(..., filtered=False)` for Hα alone
in these bins. The default applies the same spectral subtractions to the
model and data, including any wind light in the remote windows.

The full likelihood uses ten disjoint bins and fits the core and wings
together. There is no separate datum for the integrated broad line, the
luminosity bound or the size. For a fit to the COS spectra, add the optical
log likelihood once. Hydrogen columns reconstructed from those same UV
spectra do not provide an independent likelihood.

## What the spectrograph measured

The [VLT/X-shooter exposures](https://archive.eso.org/hdr?DpId=XSHOO.2016-03-13T05:02:35.146)
come from ESO programme 096.B-0192(A), PI R. Overzier, on 13 March 2016.
[Loaiza-Agudelo et al.](https://arxiv.org/pdf/1912.03239) identify the galaxy
as HST03. [Xu et al.](https://doi.org/10.3847/1538-4357/adc302) analyzed the
same optical observations. Their published two-Gaussian decomposition and
the slit table here share photons.

The slit runs north–south. Sum rows 36–56 (zero-based, inclusive) of the
rectified VIS image, a **0.9″ × 3.36″** aperture. Record rows 43–49 separately.
Convert counts using the ratio of calibrated flux to reduced counts in
the corresponding 1D product. The [table](data/balmer_j1416.csv) has the
topocentric air wavelength in Å followed by the flux density and propagated
error of each extraction, in $10^{-16}$ erg cm⁻² s⁻¹ Å⁻¹. Pixel widths are
0.2 Å. The sum over 21 rows agrees with the pipeline flux within 1% over
the central ±370 km/s. Neither extraction includes a correction for dust
or for light that missed the slit.

To rebuild the table, obtain the ESO archive
[1D](https://dataportal.eso.org/dataPortal/file/ADP.2017-05-12T11:59:45.615)
and [2D](https://dataportal.eso.org/dataPortal/file/ADP.2017-05-12T11:59:45.616)
products. This step also requires Astropy.

```sh
python -m study.classy.balmer_data vis1d.fits vis2d.fits --out check.csv
cmp check.csv study/classy/data/balmer_j1416.csv
```

| File | SHA-256 |
|---|---|
| 1D | c9a57ded4aaafffc23e8a385ab2c7c28e5fec99045378b3f1096b129227b71eb |
| 2D | 362732bb24a682bb254c62cbedd7bf6e67e14a9dce52e551397a1034926b504d |
| CSV | a8d39717115b062fecac34311f94cd7c4dca39ce6dd49c0b9d9cd53172ffc0ed |

### Remove [N II] without prescribing its line shape

Use $v=c\ln(\lambda/\lambda_0)$. The fitted narrow Hα centroid is
$\lambda_0=6562.801(1+0.1231556)\exp(-5.9/c)$ Å with $c$ in km/s.
Fit a straight continuum through the mean fluxes at 2200–2550 km/s
on either side. Write $F(I)$ for the continuum-subtracted integral in
an interval $I$, with fractional weights for the edge pixels. Use

$$
F(I)-F(I+\Delta)/q-qF(I-\Delta),\qquad
\Delta=c\ln(6583.45/6548.05),\quad q=2.96 .
$$

Light from [N II] 6548 in $I$ has a stronger copy at $I+\Delta$.
Light from 6583 has a weaker copy at $I-\Delta$. This cancellation
assumes equal profiles and the optically thin flux ratio. It neglects
[N II] far from either centroid, including in the continuum windows.
Telluric residuals and a curved continuum can survive the subtraction.

| Offset from Hα center (km/s) | 0–35 | 35–70 | 70–110 | 110–150 | 150–190 | 190–240 | 240–300 | 300–370 | 370–450 | 450–540 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Paired flux | 90.88 | 66.61 | 42.18 | 22.42 | 14.02 | 10.73 | 7.89 | 5.59 | 3.54 | 2.07 |

The narrow component remains in these numbers. At 150–300 km/s the
flux is **32.64 ± 0.16** with independent pixel errors or **±1.31**
with the adopted spectral covariance before absolute calibration.
The blue and red sums are **19.57 and 13.07**. A symmetric wind with
negligible light in the remote windows predicts equal sides. Passing
the folded test leaves the asymmetry unexplained. Set `central=True`
to predict the central rows and compare the wing fraction. These checks
share photons with the fit.

## Predict the measurement

A point in a shell at radius $r$ and polar angle $\theta$ has speed
$|u\cos\theta|$ along the line of sight and projected radius
$r\sin\theta$. Losing light beyond the slit edges changes the spectrum
even when the surface brightness is circular. The model averages over
azimuth and assumes constant emissivity within each shell. It uses
$D_L=573.818$ Mpc, or 2.207 kpc per arcsec for $z=0.1228$.

The default point spread function is a circular Moffat with FWHM
0.992″ and $\beta=2.88$, from a star in the [acquisition image](https://dataportal.eso.org/dataPortal/file/XSHOO.2016-03-13T05:01:35.228).
We center the source across the slit and offset it by 0.054″ along it
as measured from the trace. We subtract half of each image displaced
by ±4″ to represent the nodded exposures. Change `seeing`, `beta`,
`dx` or `nod` to test this approximation. The acquisition width
samples one instant before a 51-minute observation. Changing the seeing
from 0.83″ to 1.12″ changes the predicted central fraction for a shell
at 0.27 kpc from 79% to 69%, integrated over the line.

To integrate quickly, divide $|\cos\theta|$ into intervals of nearly
constant throughput. Each interval contributes the difference of two
uniform distributions of projected velocity. Convolve them with the
local Gaussian and a Gaussian instrumental profile of dispersion
$c/(8935\sqrt{8\ln 2})=14.25$ km/s. The method neglects differential
wavelength shifts across the slit and the small effect of redistributing
flux within the edge pixels. Use `fast=False, n_angle=100` for a finer
angular integral without velocity interpolation.

### Noise, line core and calibration

For wind prediction $p$, the mean in the likelihood is
$k p + A g(s)$. Here $g$ gives the fractions of a centered Gaussian
in the bins. Its observed dispersion $s$ is uniform over 36–72 km/s.
Its observed flux $A$ has a half-normal prior with scale 300.
The common calibration multiplier $k$ has a Gaussian prior centered
at 1 with dispersion 0.10, truncated at four dispersions. Slow wind
light and the core compete for the same photons. Set
`widths=(36., 90.)` to allow a broader systemic component.
A common dust screen of `attenuation` magnitudes is optional.
Absolute calibration, dust and emission measure are strongly degenerate.

The extraction propagates pixel variances through the complete linear
filter, including shared continuum and edge pixels. We double the
propagated noise scale to allow for unknown correlations in the
rectified image. The covariance also includes three allowances for
systematics.

* A common offset of 5% of the local continuum relative to the remote
  baseline.
* A zero-mean uncertainty in stellar absorption with rms rest equivalent
  width 1 Å and Gaussian dispersion 500 km/s.
* An independent 4% of the measured paired flux in each bin to allow for
  deviations from the assumed line shapes.

These scales and the calibration prior are modeling choices. The spectrum
does not measure them. Repeat a fit with different `shape_error`,
`continuum_error` and `calibration_error`. Inspect `blue`, `red`,
`noise` and `cov` when assessing the result.

`loglike` integrates over the positive flux analytically and uses
Gauss–Legendre quadrature over width and calibration. Increase
`prior_steps` to check convergence, especially when reducing the noise
scales. `sample_nuisance(wind, rng)` gives a conditional draw for
each posterior wind. For least squares, `residuals` profiles the
three parameters and appends the two prior penalties. Its squared
norm and the marginalized log likelihood are different statistics.

## A luminosity floor independent of the velocity law

Let $F_{a,b}$ be the paired flux between $a$ and $b$ km/s. Form

$$
C=4.75 F_{150,190}+F_{190,540}-0.71246 F_{70,110}.
$$

The last coefficient makes $C=0$ for a centered 72 km/s Gaussian.
Narrower Gaussians give $C\le0$, since the ratio of the Gaussian
densities at any larger and smaller absolute speeds increases with
dispersion. Contributions of these cores in the remote windows are
negligible. Any nonnegative mixture of such cores thus leaves the wind
at least the measured $C=66.36$ to explain.

Here is why **one unit of wind flux contributes at most one unit to
the contrast, before slit losses**. With an infinite aperture the paired
speed density of a spherical shell is uniform from 0 to its radial speed.
Convolution with any symmetric, unimodal, angle-independent broadening
leaves a density decreasing with absolute speed. Every such density
is a mixture of uniforms starting at 0. Discard the negative pieces of
the contrast filter to get an upper bound. For a uniform interval
ending at 190 km/s, the positive response from the first wing bin is
$4.75(190-150)/190=1$. The additional unit weights keep the response at
1 up to 540 km/s. The code checks the mean positive response including
the remote windows at every filter boundary. Between boundaries the
mean is monotonic or constant. It never exceeds 1.

Every ray transmits at most the fraction $T_{\max}$ from a centered
point source through an infinitely long 0.9″ slit. This is 0.586
for the nominal PSF. Nodded throughput remains nonnegative inside
the modeled 2.7 kpc because the two displaced images lie farther
from the center of the extraction. Therefore the observed contrast
is at most $k T_{\max} L_{\rm wind}/(4\pi D_L^2)$ in physical flux
units. A common dust screen increases the required luminosity.

| Largest core dispersion (km/s) | First wing bin starts at (km/s) | Nominal floor ($10^{41}$ erg/s) | Relaxed floor ($10^{41}$ erg/s) |
|---:|---:|---:|---:|
| 57.3 | 150 | 5.82 | 3.84 |
| 72 | 150 | 4.46 | 2.83 |
| 90 | 190 | 2.93 | 1.73 |
| 110 | 240 | 1.76 | 0.90 |

For each row the first wing bin has weight equal to its upper edge
divided by its width. The subtraction is set by the largest allowed
core dispersion. The relaxed calculation lowers the contrast by
twice its assumed standard error, raises $k$ to 1.2 and sharpens
the PSF to 0.83″. These are sensitivity tests.

For case-B recombination at $10^4$ K with Hα coefficient
$3.56\times10^{-25}$ erg cm³ s⁻¹ and hydrogen mass fraction 0.75,
the nominal 72 km/s row requires
$\sum_i (M_i/M_\odot) x_{{\rm HII},i} (n_{e,i}/{\rm cm}^{-3})\ge 1.40\times10^9$.
Here $x_{\rm HII}$ is the ionized fraction of hydrogen. Use the
appropriate line coefficient for each emitting phase at a different
temperature. A directional wind, emission from other fast gas,
a non-Gaussian systemic component or residual [N II] in the
continuum windows can change the bound.
