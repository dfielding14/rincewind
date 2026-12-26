# Light through groups of clouds in J1416+1223

The surface that intercepts starlight can be larger than the surface that feels the hot wind. There is a limit. Every ray through a fragment also crosses its group's envelope. Fragments shadow each other, especially if they move together. [`nested.py`](nested.py) predicts how much light survives both kinds of overlap.

## Try one wind

Run this example from the repository root. The first call compiles [`nested.cpp`](nested.cpp) with a C++17 compiler. The joint wind example also needs the [cooling table](README.md).

~~~python
from study.classy.fit_envelope import EXAMPLE, JointFit
from study.classy.nested_check import apparent, reference

fit = JointFit()
cold, warm, args, diameter_H = fit.inputs(EXAMPLE)
si = fit.uv
p = si.predict(*args)
print(si.loglike(p))                  # only the 24 fitted bins
mean, cov = si.check(p)
print(mean.mean(), cov.mean()**0.5)    # withheld 1309 wing and its error
print(si.columns(*args, diameter_NH=diameter_H))
print(apparent(si, *args, line=1265))
print(abs(reference(si, *args, damping=True) - p).max())
~~~

At the example parameters the withheld mean is about **0.97 ± 0.09**. The true excited column is about **6.3 × 10¹³ cm⁻²**. Even the apparent column of the isolated 1264.738 Å line at COS resolution is about **3.9 × 10¹³ cm⁻²**. This wind agrees with the weak withheld wing while exceeding the published excited column. Much of the predicted absorption is at smaller blueshifts, where re-emission matters.

To use a different radial model, construct `Silicon(r_edges_kpc, gradient=True)` from [`nested.py`](nested.py). The arguments of `predict` and `columns` are scalars or arrays with one value per shell.

| Argument | Meaning |
|---|---|
| `v_kms` | Mean radial outflow speed in km/s |
| `group_hits` | Mean number of group disks intercepted on a radial crossing of the shell |
| `cloud_hits` | Mean number of fragment disks intercepted through an envelope **diameter** |
| `diameter_NSiII` | Column through one fragment **diameter**, ground plus excited, in cm⁻² |
| `ne_cm3` | Electron density inside a fragment in cm⁻³ |
| `b_kms` | Internal Doppler parameter of a fragment, including 2.43 km/s thermal broadening at 10⁴ K |
| `bulk_kms` | One-dimensional Gaussian dispersion of group velocities in km/s |
| `internal_kms` | Optional dispersion of fragment centers relative to the group in km/s, zero by default |

## Where saturation enters

For a sphere of uniform density the chord fraction $x$ has probability density $2x$ on $[0,1]$. The mean absorption probability with diameter optical depth $t$ is

$$
A(t) = \int_0^1 2x (1-e^{-tx})\,dx
     = 1-\frac{2[1-(1+t)e^{-t}]}{t^2}.
$$

Sum the optical depths of **all** overlapping transitions in a fragment before computing $A$. The level ratio for electron excitation at $10^4$ K is approximated by $R=1.919\,n_e/(1650+n_e)$. The excited fraction is $R/(1+R)$. For a transition with wavelength $\lambda$ in Å and oscillator strength $f$, the peak diameter optical depth is $1.497364\times10^{-15} f\lambda N_{\rm level}/b$.

Write $G_s$ for a normalized Gaussian of dispersion $s$ and $*$ for velocity convolution. If the mean fragment count through the group diameter is $k$, then the mean absorption probability of a group at a given velocity is

$$
B = G_{\rm bulk} * A\!\left(k\, [G_{\rm internal} * A(t)]\right).
$$

The first $A$ encountered by the photons accounts for a random fragment chord. The outer $A$ combines a Poisson number of fragments with a random group chord. A second Poisson average gives the transmission along a ray, $\exp[-\sum_i h_i B_i]$, with $h_i$ the radial group count times the projected path factor. Shift each $B_i$ by the local line-of-sight speed. Average **transmission** over the stars, then convolve in flux with the instrument response.

The total Si II column on a ray is $\sum_i (4/9)h_i k_i N_i$. Each mean chord supplies a factor $2/3$. The union of the fragment disks covers $1-\exp[-\sum_i h_i A(k_i)]$ along that ray in expectation. Under `mode="independent"` replace the outer $A(t)$ by $2t/3$ to distribute the same projected fragment area independently through the wind. Under `mode="thin"` make that replacement at both levels. In all three modes the final ray transmission is an exponential.

These expectations assume a locally uniform, dilute population of independent spherical groups containing much smaller spheres. The Poisson model neglects the exclusion of overlapping spheres, the finite boundary layer of a group and correlations with UV knots. Warm and hot gas contribute no Si II. Re-emission and systemic or unrelated absorption are omitted.

## Foreground and resolution

The [COS near-UV acquisition image](https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:HST/product/lc3410ckq_flt.fits) supplies the brightness in 0.025″ annuli within the 1.25″ radius aperture. Its aperture half-light radius is 0.092″. The distance scale uses 0.27 kpc per 0.13″ from [Xu et al. (2022)](https://doi.org/10.3847/1538-4357/ac6d56). Stars lie in the central plane. We retain the instrumental point-spread function and vignetting in the image and assume the same illumination at the far-UV lines. Try `source="point"`, `"wide_center"`, `"no_sky"` or `"stretch"`. The last option stretches the aperture along with the image.

For an annulus of constant brightness, `path` gives the exact mean near-side distance inside a shell divided by its radial thickness. `mu` gives the path-weighted projection of radial velocity. The flux calculation uses one representative ray per annulus. Increase `sub` to divide each annulus into equal areas. With `gradient=True`, average the opacity over a velocity interval estimated from the segment length and $d(\mu u)/dz = \mu^2 du/dr + (1-\mu^2)u/r$. Use this option for a smooth accelerating wind. Without it the code assigns one projected speed per shell and ray.

For a convergence check increase the number of shells, increase `sub` and decrease `dv`, the velocity spacing in km/s before instrumental smoothing. Narrow, saturated features may require `dv=1` or less. `order` sets samples per internal Doppler width. [`nested_check.py`](nested_check.py) independently integrates the transfer with Fourier convolution, optionally including natural line widths. **Check damping for large columns**, particularly if the groups move coherently. The fast likelihood uses Doppler cores.

## Which photons enter the likelihood?

The public [CLASSY v1 COS coadd](https://doi.org/10.17909/m3fq-jj25) and selection are described in [DATA.md](DATA.md). The new reduction fits the stellar continuum **jointly** for the ground and excited windows. The data velocity labels use $c(\lambda/\lambda_{\rm ref}-1)$ at $z=0.12316$. The model translates the whole multiplet on a log wavelength grid using the narrow X-shooter Hα centroid, $z=0.1231335$ or −7.07 km/s relative to the coadd convention. Set `vsys` to vary the registration.

| Binning wavelength [Å] | Wing [km/s] | Reference [km/s] | Mean wing flux | Use |
|---:|---:|---:|---:|---|
| 1193.29 | −440 to −240 | +530 to +710 | 0.432 | Fit |
| 1526.71 | −640 to −240 | +460 to +840 | 0.791 | Fit |
| 1264.73 | −400 to −200 | +520 to +920 | 0.840 | Fit |
| 1309.28 | −400 to −200 | +340 to +560 | 0.916 | Withheld |

The 1526 region also includes two fitted windows at −1560 to −1480 and −1320 to −1240 km/s. All bins are 40 km/s wide. The red reference of 1309 avoids the possible Galactic S I triplet near 1474 Å. `alt=True` interchanges the references of the two excited lines, shifting their wing means to 0.837 and 1.048. **These are alternative reductions of the same data.**

An empirical Gaussian line-spread function with dispersion 19.53 km/s is averaged at the actual unmasked wavelengths in each bin and reference. `predict` divides the modeled bin transmission by the modeled red transmission. Use `absolute=True` to recover both separately. [Kelleher & Podobedova (2008), Table 8](https://srd.nist.gov/jpcrdreprint/1.2734566.pdf#page=37) give the laboratory wavelengths, oscillator strengths and decay rates. We include 1190, 1194 and 1197 in the 1193 region, 1533 near 1526, both 1264.738 and 1265.002 plus 1260.422 near 1265, and 1304 near 1309. The 1264.738 and 1265.002 lines are only 63 km/s apart.

We exclude every fitted bin, test bin and reference from the broad stellar fit. The 500 stellar bootstrap realizations share the same templates and continuum parameters across all four regions. They resample 10 Å blocks and vary the stellar width, shift and tilt. The fractional covariance $K$ includes the measured reference uncertainty and three nuisance allowances within each region. These are a 5% common scale, a 5.55% term correlated over 100 km/s and a slope with standard deviation 3% per 1000 km/s. The coadd lacks a full noise covariance. Statistical errors $s$ are inflated using adjacent block differences.

For predicted relative flux $p$ the covariance is $V_{ij}=s_i^2\delta_{ij}+p_i K_{ij}p_j$. `loglike` uses the first 24 bins and includes $\log\det V$. For least squares use `residuals(p, determinant=True)`. `check(p)` gives the five-bin conditional mean and covariance of 1309 given the fitted data at this parameter point. For posterior predictions use it on individual draws and include the spread between draws.

**Keep the published column reconstructions out of this likelihood.** They reuse COS photons. [CLASSY VI, Table 3](https://doi.org/10.3847/1538-4357/acbf46) gives ground and excited columns of $1.7512\times10^{14}$ and $(8.24\pm0.71)\times10^{12}$ cm⁻². Its excited estimate assumes weak absorption and separates re-emission. The blueshifted hydrogen estimate is $\log_{10} N_{\rm H}=20.07\pm0.02$ ([Xu, Fielding et al. 2026](https://doi.org/10.3847/1538-4357/ae63d1)). `columns` and `nested_check.hydrogen` count hydrogen in the fragments using the silicon velocity kernel. The inferred and true columns can differ substantially, especially if the silicon fraction varies with radius.

## Reproduce

The tests and direct projection require NumPy, SciPy and a C++17 compiler. To regenerate the two small COS archives, prepare the published templates, coadd and `continuum.csv` as in [DATA.md](DATA.md). To regenerate the stellar image weights, obtain the calibrated acquisition file linked above. The reduction scripts need Astropy.

~~~sh
python -m unittest study.classy.test_nested
mkdir -p local_data
python -m study.classy.nested_reduce NEW_DIR --out local_data
python -m study.classy.nested_image lc3410ckq_flt.fits local_data/nested_image
~~~

The spectra retain the coadd's [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) terms. See [Berg et al. (2022)](https://doi.org/10.3847/1538-4365/ac6c03) and [James et al. (2022)](https://doi.org/10.3847/1538-4365/ac8008) for the atlas and processing. The image is from HST program 13017, PI Timothy Heckman.
