# Fit a cloud wind to CLASSY

Can three summaries of a column profile determine the sizes of the clouds? This study fits three local exchange laws to the same observations. It then predicts the coverage of the UV source and the density inside the clouds. A second fit uses calibrated HST/COS fluxes directly.

The [equations](MODEL.md) give a spherical, supersonic, steady limit of Rincewind's single-population cloud wind. A small C++ kernel integrates the equations for every proposal. There is no grid of precomputed winds. The time-dependent solver is used in an independent transfer test. Neither fit models propagation through the swept shell of a wind bubble.

For J1416+1223, [test a cooler envelope around small clouds](ENVELOPE.md). Start with a limit on how much energy the gas can radiate. Then fit the VLT Hα and HST/COS Si II wings together, predict a withheld line and check whether the warm gas can carry the cloudlets. Then give the cold gas a second possible origin in the [swept shell of a young bubble](SHELL.md).

## Start with a model you can solve analytically

Run these commands from the repository root, with Rincewind installed. NumPy and SciPy are sufficient for the sampler. Start with a wind of constant speed and constant mass flux.

```sh
python -m study.classy.example_inference
```

The [example](example_inference.py) converts a hydrogen profile into a positive peak speed, blue-side half-width and log column. It checks the result against a Gaussian with a known integral. Replace `predictor(host)` with your own wind calculation. A batch of N parameter vectors should return an N × 3 array in that order. Supply a row of NaNs for an inadmissible solution. For a Rincewind snapshot, pass velocity bin edges and `absorption(...)["dnh_dv"]` to `column_observables`. Check convergence in bin and window size. Raw transmissions and ionic columns require their own forward models.

## Fit the steady wind

The coupled wind also needs a C++17 compiler, a POSIX host and the Wiersma cooling table. Install h5py to prepare the table once. The script downloads a pinned file and verifies its SHA-256. The steady and transmission kernels compile at first use in a temporary directory. Set `CXX` if the compiler is not named `c++`.

```sh
python study/classy/references/cooling.py
python -m study.classy.test_data
python -m study.classy.test_steady
python -m study.classy.test_flux
python -m study.classy.test_chains
python -m study.classy.first_fit
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m study.classy.fit --galaxies J1416+1223 --out output/classy/h
python -m study.classy.analyze output/classy/h --check --out output/classy/h.csv
```

The short [first fit](first_fit.py) prints the posterior and covering for J1416+1223 directly. On the reference run, the median peak speed, half-width and log column were 378 km/s, 112 km/s and 20.069. The median geometric covering was 0.48.

Try the [cloud size limit](BOUND.md) to test whether a wind fitted to hydrogen covers enough of the UV source to explain the observed Si II absorption.

The default laws are `fb22` (area factors 2), `fb22-low` (1/3) and `fb22-net` (2 with simultaneous transfers canceled). Omitting `--galaxies` fits 18 CLASSY galaxies and four from Heckman et al. (2015). The rows marked H15 are a separate sample. Use `--workers N` only with the corresponding CPU resources available. Each archive is a separate fit and records the host, random seed and settings. Use fresh output directories to keep earlier chains.

## Fit fluxes separately

```sh
python -m study.classy.fit_flux --galaxies J1416+1223 --laws fb22-low --out output/classy/cos
python -m study.classy.analyze output/classy/cos --out output/classy/cos.csv
python -m study.classy.flux_diagnostics output/classy/cos --out output/classy/wings.csv
```

This fits the Si II 1193 and 1526 blue wings directly, including sparse higher-speed bins. The default targets are J1144+4012 and J1416+1223. They have especially clear absorption. The fit compares reference coefficients with a family that jointly rescales the cloud mass, turbulent velocity and drag. Si II* at 1265 and 1309 is withheld. The H estimates also use these COS spectra. **Do not multiply the two likelihoods.** See the [data sources and calibration](DATA.md).

## Understand the posterior

Each run starts with a space-filling sample of the bounded prior. A progressively less tempered pilot learns a mixture of heavy-tailed proposal distributions. Each subsequent Markov chain uses a fixed proposal and the independence Metropolis–Hastings acceptance probability. Independent pilots start from different seeds. The saved `chain[replicate_chain, step, parameter]` includes repeated states after rejection. `theta` and `predict` give randomly selected draws and their predictions. The flux archives also contain the derived hydrogen quantities in `aux`. The diagnostic order is in `steady.KEYS`.

Inspect rank-normalized and folded split $\widehat R$, bulk and tail effective sample sizes, and the difference in log integrated likelihood between independently trained pilots. The CSV flags $\widehat R>1.01$ or fewer than 400 effective draws. A failed check warrants more training draws, more mixture components, a longer run, or a different sampler. Agreement does not rule out an undiscovered mode.

The summary likelihood uses independent, two-piece Gaussian residuals with the published lower or upper error according to the sign of the model residual. It has three data and usually four free parameters. `qmed` is the median squared standardized residual summed over measurements. `ppc` is the posterior average probability that a fresh noisy measurement would have a larger discrepancy from the generating model. For either likelihood the squared discrepancy of replicated data has a chi-square distribution with dimension equal to the number of measurements. These probabilities are model checks. There are no positive residual degrees of freedom for a conventional reduced chi-square in the three-summary fit.

## Repeat the reported runs

The following seeds and settings generate the main fits. The replacement for J1429+0643 uses a larger pilot because an isolated mode mixed poorly. The diagnostics and fits can vary slightly with the compiler and numerical libraries. The commands use one worker by default and can take hours.

```sh
python -m study.classy.fit --out output/classy/h --replicas 3 --rounds 23 \
    --train 8192 --components 20 --seed 236127
python -m study.classy.fit --out output/classy/h --galaxies J1429+0643 \
    --laws fb22-low --replicas 4 --rounds 24 --train 32768 \
    --components 24 --steps 16384 --seed 54489
python -m study.classy.fit_flux --out output/classy/cos --train 8192 \
    --steps 16384 --components 24 --seed 918477
python -m study.classy.fit_flux --out output/classy/cos --galaxies J1144+4012 \
    --laws fb22-low --modes fixed --replicas 4 --train 32768 \
    --steps 32768 --components 28 --seed 73373
python -m study.classy.analyze output/classy/h --check --out output/classy/h.csv
python -m study.classy.analyze output/classy/cos --out output/classy/cos.csv
python -m study.classy.profiles output/classy/h --out output/classy/rates.csv
python -m study.classy.flux_diagnostics output/classy/cos --out output/classy/wings.csv
```

For the optional figures install dbfplot 0.18 and its dependencies. The script reads the complete fits in the directories specified above.

```sh
MPLBACKEND=Agg python -m study.classy.plots --column output/classy/h \
    --cos output/classy/cos --table output/classy/h.csv --out output/classy/figures
```

## Interpreting the choice of mass prior

Compare the scaled COS fit above with a prior on physical launch mass. These two priors select very different trajectories. In particular, assigning a lower bound of ten solar masses to the *reference* mass allows the actual mass to fall below one solar mass.

```sh
python -m study.classy.fit_flux --modes free --actual-mass --train 8192 \
    --steps 16384 --components 24 --seed 314159 --out output/classy/physical
python -m study.classy.analyze output/classy/physical --out output/classy/physical.csv
python -m study.classy.flux_diagnostics output/classy/physical --out output/classy/test.csv
```

Inspect the coherent wing residuals and compare the COS fits' predictions for the hydrogen observables. When a fit rests against a prior cutoff, move that cutoff and refit. The H and Si observables constrain different aspects of the same spectra. Disagreement between them can probe the ionization correction, hidden saturation, different material in the two tracers or assumptions of the wind model.

The optional figure below compares the two COS fits. In the diagnostic table `H1193_ratio` divides the hydrogen column within the observed Si II 1193 wing by the entire published blue hydrogen column. A value greater than one flags a difference between the reductions that already arises within the observed velocity range. To test predicted absorption of one transition, train on the other one with `--hold 1526` or `--hold 1193`. The `held_wing` check conditions the continuum errors in the predicted transition on the fitted one.

```sh
MPLBACKEND=Agg python -m study.classy.prior_plot output/classy --out output/classy/figures
```
