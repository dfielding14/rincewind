# Can a young wind bubble explain J1416+1223?

**One view fits fast Hα and much of Si II. Other lines and gas histories disagree.**

The two spectra sample different gas. Hα depends strongly on density and comes from both sides of the source. The low ions in absorption sample foreground gas covering the UV stars. Use the [VLT spectrum](https://dataportal.eso.org/dataPortal/file/ADP.2017-05-12T11:59:45.616) and the [CLASSY spectra](https://doi.org/10.17909/m3fq-jj25). Can one set of gas motions explain both?

[Drag and mass exchange](DRIFT.md) cannot hold these clouds in [cooler groups](ENVELOPE.md). As an experiment, give the clumpy wind extra coupling and let a [spherical bubble](../../docs/radhydro.md) sweep up ambient gas in other directions. We assign directions to these two radial flows when predicting the spectra. This treatment omits lateral interactions between the flows. The extra force on the clouds remains unexplained. Together they use 82% of the adopted power and receive 37% of the stellar ionizing photons.

Light crosses the 2.06 kpc bubble in 6,700 years. **We see the approaching edge that much later in its evolution than the receding edge.** As the shell blocks starlight, fast gas can lose [O III] while retaining Hα emission.

![Optical and UV fluxes for one view of a bubble and a clumpy wind](../../docs/figures/j1416-silicon.png)

The upper left panel adds the red and blue wings of Hα. The other three compare direct light from the UV stars and two estimates including light returned by the wind. The asterisk marks absorption from the excited level of Si II. Errors in adjacent bands are correlated.

## How long does the match last?

View both winds at 1.679 Myr, 4,800 years after the shell first absorbs 90% of the direct ionizing light. Use the [0.90″ × 3.36″ VLT extraction](BALMER.md) with 0.90″ seeing. Flux units are $10^{-17}$ erg cm⁻² s⁻¹.

| Measurement | Data | 50-year sampling | Five years near peak |
|---|---:|---:|---:|
| Hα blue 450–540 km/s | 17.41 ± 0.78 | 17.17 | 16.84 |
| [O III] at those speeds | 3.55 ± 0.76 | 3.79 | 3.66 |
| [S II] wing contrast | 24.76 ± 2.98 | 24.86 | 24.31 |

The bubble supplies 10.03 of the fast Hα. We tune 256 sky patches and raise the calibration 20%. This fixed view fails 50 years earlier and later.

Refine a launch with 160 ambient cells. Require fast [O III] ≤5.07 and [S II] 6716 ≤6.40 at 300–470 km/s. At 45 trial ages **fast Hα cannot exceed 13.88**, or 14.91 allowing independent ages by direction. We need ≥15.85 within two detector errors. This assumes simultaneous starts, 0.49 solar abundances and the adopted sky grid, slit background, seeing and extinction law.

At 1.545 Myr two grids agree on total Hα to 0.04%. The mass below 30,000 K and above 450 km/s changes from 1.83 to 0.26 million solar masses. **The wing dims elevenfold.** [Cooling during the first shock](../../docs/radhydro.md#test-the-cold-mass-before-interpreting-its-spectrum) affects which gas later emits.

During one pulse at 1.65 Myr, slower Hα along the same directions limits fast Hα to **12.08** for simultaneous starts or **15.34** for any primary age. This assumes one transmission per wind and direction. Seeing, gas motion and nitrogen subtraction matter.

After this pulse we sampled two launches, with 64 and 96 ambient cells, 261 times each from 1.665 to 1.730 Myr. No swept gas exceeded 450 km/s. Even allowing extra line broadening, different obscuration of every layer and an older clumpy wind, fast Hα in these two models cannot exceed **14.97**. The fully sampled exposures run from 1.6685 to 1.7265 Myr. During the interval the temperature floor supplied substantial heat on the finer grid, which could have affected the later dynamics.

## Which light is missing?

Model Hubble’s UV aperture as a circle of radius 1.25″ (2.6 kpc). In the first view the excited Si II pair near 1265 Å removes direct light equivalent to a black trough 94 km/s wide. The [reported column](https://arxiv.org/pdf/2301.11498#page=19) plus two errors permits 39 km/s *if it counts the whole outflow against the same stars*. Re-emission reduces the apparent deficit to 31–51 km/s depending on dust.

At 320–400 km/s the Si IV 1393 Å flux is **0.140 ± 0.042** of the local reference. Direct light gives 0.365. Scattering and emission raise it to **0.474–0.538** assuming a circularly averaged near-UV image and steady gas during scattering.

## Give the clumpy wind an earlier start

![Optical and ultraviolet measurements and two wind models with different arrangements of dust](../../docs/figures/j1416-delay.png)

Removing telescope blur could put half the UV light inside 65 pc. Start the primary 1.5 Myr earlier. With local dust the second view passes Hα, Si II and broad Si IV. But C II at 400–640 km/s gives **0.065 versus 0.542 ± 0.032 observed**. Refitting a shared dust screen gives 0.124. In the narrow Si IV trough the shared screen gives 0.424, three times the measured flux. With this screen all four Si II bands are within two quoted errors. A 96 pc image with different local dust gives 0.081.

Assume one wind per azimuth in the approaching cone ($\cos\theta>63/64$, about 10.14°). Both compact images then imply ≥$1.96\times10^{20}$ cool H nuclei cm⁻² at 240–640 km/s for these models. [Observers infer](https://arxiv.org/html/2605.01105v1) $1.17\times10^{20}$ for the whole outflow using the [same UV photons](NESTED.md) and an ionization correction. Saturation hides gas. In three simulated pulses the inferred ground Si II columns at these speeds are only 8–12% of their true values.

## Does the same gas emit on different grids?

A [separate test from launch](../../docs/first-shock.md) follows the half-million solar masses that supply nearly the entire fast Hα pulse in one bubble. Putting more cells into those masses **after** they cool preserves the pulse. Putting the same cells there from the start keeps the gas hot through 1.545 Myr. The first shock heats the coarse cell so slowly that it radiates much of the energy before it gets hot.

At 1.595 Myr that one cell supplies **3.961** in the fast blue wing. Four pieces present from launch supply **0.00032**. Other parts of the bubble cool, so the light from all the swept gas actually **increases from 3.964 to 5.533**. The total cold mass increases by only 5%. These are simultaneous snapshots with uniform angular coverage, 0.992″ seeing, no dust and no clumpy wind. The age, aperture and angular distribution matter for the comparison with the galaxy.

Try averaging over time. A short spike can move from one snapshot to the next as we refine the grid. Compare the largest and smallest means for launches that cover the same ages.

Age interval [Myr] | Pieces at launch | Mean swept cold mass | Mean radial Si II column | Mean fast Hα flux
---|---|---:|---:|---:
1.585–1.612 | 1, 2, 4, 8 | 2.1% apart | 6.8% apart | factor of 2.26
1.585–1.595 | 8, 16 | 0.5% apart | 7.6% apart | 2.5% apart

The two finest grids agree quite well on the mean Hα before the spike. Only the first four cover the full comparison. In the figure archive, go to `radiation/jwind` and run `python average_pulse.py` with NumPy 2 or later. Read the column `all_blue_spacing` in `theory/shock_means.csv`. How much does the mean flux change if you omit every other snapshot?

Much closer to the wind an even thinner layer cools earlier as we add cells. At the onset of rapid compression on three grids, its fast Hα contributes only 1.03, 0.53 and 0.013 through the slit. The galaxy gives 17.41 ± 0.78 in the same units. Even a view chosen to maximize this light, free of dust and slit losses, gives less than 4.07 at all three instants. These early layers sample different masses and ages on the three grids. Compare gas over both a fixed mass interval and the observed range of velocities when refining a wind.

## Did the temperature floor power the fast optical lines?

Trace the light from the exposure back to each emitting direction. At polar angle $\theta$ from the observer and radius $r$ it left the gas at an age $t+r\cos\theta/c$. In the first view, all the fast Hα and [O III] light from the bubble was emitted by 1.682230 Myr, at least 120 years before the floor first added heat. In both delayed views it was emitted before the main heating spike. There the floor had already added a smaller amount of heat. The emitting gas itself was warmer than the floor.

A different exposure could be badly affected. During the spike the 1,000 K floor supplies more power than the starburst injects mechanically. Check the [change in floor heat over the exposure](../../docs/radhydro.md#read-the-results) and test the same gas with rates extending to lower temperatures.

## How many ions can the spectrum hide?

![Direct Si II absorption and returning light in a mock spectrum, with estimates of the excited column in the observed and simulated spectra](../../docs/figures/j1416-excited.png)

Apply the same absorption and emission model to four excited Si II features in both the observed and simulated spectra. For this figure restrict the blueshift of the absorption component to 160–600 km/s. Use full covering, one Gaussian optical depth, and Gaussian emission in each feature. Include uncertainties in the stellar continuum. Thick and thin bars span 68% and 95% of the posterior. The diamond counts the actual ions in front of the simulated stars.

Two mock fits recover only **29% and 18%** of the true excited Si II column. Returning light and saturation make the apparent columns in the real and mock spectra look similar. Allowing slower absorption and stronger emission broadens the inference. A spectrum reaching the weak Si II 1808 Å line could help test the hidden ground-state column.

Even the weak line can saturate. Look along one radius of the 16-piece bubble at 1.545 Myr. Over 240–640 km/s, the 1808 Å equivalent width is 32% of the optically thin estimate with thermal motions alone. Adding a dispersion of 10 km/s in each cell raises it to 77%. For 1526 Å the same two numbers are 2% and 6%. This test excludes the second wind, dust and returning light. Run `python shock_silicon.py` with NumPy and SciPy in the same archive directory. Compare the two widths in `theory/shock_silicon.csv`.

Allowing gaps between cold clouds and adding warm foreground gas can improve the other ions. At the measured nebular abundance and assumed radial depths, the two examples would need more heat than the entire isotropic wind supplies in their directions. Increasing the metal abundance or allowing heat to arrive from the sides weakens this argument. We do not yet have a dynamical model satisfying all the lines.

In the separate **rincewind-coupled.zip** figure archive, open **j1416/populations/bubble**. Use **FIGURE.md**, **SCREENS.md**, **PULSE.md** and **uv/APPARENT.md** for the measurements, assumptions and tests. From that folder run **python student_shape.py** to reproduce one Hα limit. For the source spectra and the independent ground-state fit, start with [the CLASSY exercise](README.md) in this branch.
