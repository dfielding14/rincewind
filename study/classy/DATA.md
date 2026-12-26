# CLASSY measurements

## Published profile summaries

[Xu, Fielding et al. (2026), Table 1](https://doi.org/10.3847/1538-4357/ae63d1) provide the hydrogen peak speed, fast-side half-width, integrated blue column, marginal uncertainties, star formation rate, half-light radius and stellar mass. In `data/summary/xu2026.csv`, all logarithms are in base 10 and all velocity measurements in km/s. Error columns ending in `_lo` and `_hi` are positive widths. The three loading and mass estimates from the paper and its reported fit statistic are included only for comparison. All 484 numerical entries transcribed from this table were checked against the [preprint](https://arxiv.org/html/2605.01105v1).

The hydrogen profiles rely on spectral decomposition, partial covering and ionization corrections. The sample includes 18 CLASSY objects and four H15 objects from Heckman et al. (2015). The circular speed comes from [Xu et al. (2022), Table A2](https://doi.org/10.3847/1538-4357/ac6d56). The nebular oxygen abundance comes from [Berg et al. (2022)](https://doi.org/10.3847/1538-4365/ac6c03) or [Wang et al. (2020)](https://doi.org/10.3847/1538-4357/ab88b4) for H15. Use $Z_0=10^{(12+\log_{10}({\rm O/H}))-8.69}$.

[Xu et al. (2023), Table 3](https://doi.org/10.3847/1538-4357/acbf46) report the ground and fine-structure columns and the density inferred from their ratio. The 18 CLASSY objects include nine density detections and four limits. The density table has a different selection of galaxies. The main fits do not use these densities.

## Direct profile data

The inputs are derived from [CLASSY v1 at MAST](https://doi.org/10.17909/m3fq-jj25). [Berg et al.](https://doi.org/10.3847/1538-4365/ac6c03) describe the atlas and [James et al.](https://doi.org/10.3847/1538-4365/ac8008) describe the spectral processing. The derived products change the systemic redshift convention, binning and continuum normalization of the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) coadds. J1144+4012 and J1416+1223 have the clearest Si II deficits among five targets checked. This is an exploratory, selected subsample.

We use the extinction-corrected, unbinned, high-resolution rest coadd, shift to the Xu et al. (2022) systemic redshift and mask foreground lines and defective pixels. Velocities in the coadds are signed $v=c(\lambda/\lambda_0-1)$. Each fitted bin is 40 km/s wide. The two fitted regions contain Si II 1193 and 1526 Å and may include Si II 1190 and Si II* 1194, 1197 and 1533 Å. We include these transitions with the oscillator strengths in Xu et al. (2022, 2023).

| Host | 1193 wing [km/s] | 1526 wing [km/s] | Additional 1526 windows, lower edge [km/s] | Bins |
|---|---|---|---|---:|
| J1144+4012 | −480 to −160 | −640 to −160 | −1560, −1320, −1040, −800 | 28 |
| J1416+1223 | −440 to −240 | −640 to −240 | −1560, −1320 | 19 |

The additional windows are each 80 km/s wide. The cuts reduce systemic contamination. Some of the absorption could still come from other gas. The LSF is approximated by a Gaussian with dispersion 47.6 and 19.5 km/s, respectively, from the widths of Milky Way lines. Intrinsic foreground absorption broadens these estimates.

A nonnegative mixture of 40 [FiCUS Starburst99 templates](https://github.com/asalda/FiCUS/tree/99318a7f4591acdba5b1ce02cc35d5b944fcba16/inputs/ssp_bases/SB99/SB99_HIRES_NEBoff) and a flat component is fitted to 1230–1590 Å, excluding both fitted lines and their sidebands. Five hundred bootstrap fits resample 10 Å blocks and vary tilt, velocity width and registration. The local spectral shape is anchored to red sidebands. The 1193 bands are +660 to +810 and +530 to +710 km/s for J1144 and J1416. The 1526 band is +460 to +840 km/s for both.

In each `_red.csv` file, `v` is the center velocity and `line` identifies the transition. `flux` and `err` are the mean flux and statistical error divided by the estimated continuum. Adjacent block differences are used to inflate statistical errors. Columns `k0`, `k1` and so on make up the rows of `cont_cov`, the fractional continuum covariance summed over template shapes, shared sideband noise and a model discrepancy allowance. The latter includes a 5% coherent scale per line, a correlation length of 100 km/s with amplitudes of 7.43% and 5.46%, and a linear tilt of 3% per 1000 km/s. These are nuisance priors. The coadds do not provide full pixel covariances.

For predicted relative transmission $T$, the marginalized flux has covariance $\operatorname{diag}(\mathrm{err}^2)+\operatorname{diag}(T)K\operatorname{diag}(T)$, where $K$ is `cont_cov`. Include its log determinant. Wing checks average the fluxes of the two lines separately and propagate this full covariance. The tail check uses only the sparse 1526 windows.

For `bounds.csv`, compare the whole −400 to −200 km/s wing with local two-sided references. Adopt the lowest continuum ratio from any of the 40 templates, reduce it by 10% and propagate the statistical errors with a one-sided ratio limit. `depth95_simultaneous` allows for ten primary comparisons over five targets. A flux deficit bounds the fraction of light behind *some* absorber. Attributing it to the wind requires an assumption about absorption by other gas. The geometric tests in `analyze.py` use either a central ray or a uniformly bright disk inside the launch sphere. For this disk the mean number of intersections is at most twice the central value.

The withheld `_excited.csv` fluxes average −400 to −200 km/s around 1264.73 and 1309.28 Å. In the portable diagnostic each transition is treated in isolation, with an unabsorbed reference. The omitted 1265.02 Å transition would lower the predicted absolute transmission. Fluorescent emission or absorption of the reference could increase the measured relative flux.

## Optional recalibration

The fitted arrays are small enough to use directly. To rebuild them from MAST, copy the scripts in `data/reduce` to a new directory. Install Astropy, NumPy and SciPy, then run the commands there. The input checksums are pinned. Compare the resulting arrays to those in `data/spectra` before changing the calibration.

```sh
bash fetch.sh
python measure.py
python calibrate.py --red
python excited.py
```

From the repository, export text tables from the rebuilt calibration with the following command. Each value is checked against the original floating-point number.

```sh
python -m study.classy.flux_data NEW_DIR/*_red.npz NEW_DIR/*_excited.npz --out NEW_DIR
```
