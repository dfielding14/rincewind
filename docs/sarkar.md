[Spherical solver](radhydro.md) · [Reading a single-phase spectrum](radiation.md)

# Does a starburst wind keep its highly ionized oxygen?

A wind cools as it expands. It can cool faster than its ions recombine. At the same time, photons from the hot source region can ionize gas several kiloparsecs away. [Sarkar, Sternberg & Gnat (2022)](https://doi.org/10.3847/1538-4357/ac9835) separated these effects with four one-dimensional simulations. Here is how to do that experiment with Rincewind. The numbers below come from simulations using the authors' stellar histories and an independently constructed spectral library.

![Temperature outside the starburst in six winds, with open symbols for the four published profiles](figures/starburst-temperature.png)

All six winds expand and cool. The two curves at the bottom use [collisional equilibrium cooling tables](radhydro.md#compare-with-equilibrium-cooling). Farther out, the surviving highly charged ions in the top two winds are less efficient coolants. The gas stays warmer.

## The four winds

Use the same evolving stars, extragalactic background, halo, source region and abundances in every wind. Keep the bolometric gas losses on when disabling wind photons.

| Paper label | Mode | Wind light | Physical question |
|---|---|---|---|
| PIE | `mode="pie"` | `self_light=False` | Which ions balance collisions and the external light at the current pressure? |
| PIE-SR | `mode="pie"` | `self_light=True` | How much does light from the rest of the gas change that balance? |
| NEI | `mode="nei"` | `self_light=False` | Which ions survive the trip from the source? |
| NEI-SR | `mode="nei"` | `self_light=True` | What happens when both processes operate? |

For another control, set `mode="cie"`, omit stellar and background photons, and supply a [collisional equilibrium cooling curve](radhydro.md#compare-with-equilibrium-cooling). Keep the mass and power histories of the starburst. Compare the same mixture and the same convention for the power per newly injected gram.

## Specify the wind

Inject stellar ejecta and heat uniformly inside 200 pc. Use a star formation rate of $10\,M_\odot$ per year, three times the stellar mass loss and 30% of the mechanical power. At 28 Myr the injection rates are $5.13\,M_\odot$ per year and $1.10\times10^{42}$ erg/s. Use the full history to model the early expansion. The gas initially forms a hydrostatic halo at $2\times10^6$ K with central mass density $10^{-3}m_p$ cm$^{-3}$. Use the potential in the paper and a domain from 10 pc to 10 kpc.

The [public PLUTO distribution](https://gitlab.com/kartickchsarkar/pluto-neq-radiation) supplies stellar histories, background light and atomic rates. The spectral coefficients in this comparison use [Cloudy C17.03](https://data.nublado.org/cloudy_releases/c17/). There are ten elements from hydrogen to iron, with 112 charge states and 56 photon groups. Each radiative capture releases the stored ionization energy as well as the captured electron's kinetic energy. The solver needs both contributions in its [emission table](radhydro.md).

Rincewind includes the two solar cooling curves and a [hydrogen wind](../examples/ionizing_cluster.py) that runs without external inputs. For this ten-element experiment, the prepared spectra, rates and driver are in the separate `spherical-winds.tar.gz` study archive. In its `student` directory run `python experiment.py first NEI-SR --cells 24`. Check the profiles and conservation residuals before increasing the resolution. The archive's `START.md` lists the commands for all six winds.

Two choices matter for this comparison.

- The published core profiles are consistent with adding mass at the local velocity. Set `comoving=True` for this test. It supplies extra kinetic energy, about 9% of the integrated thermal power. The exact initialization is unavailable. Injection at rest is the Rincewind default.
- For comparison with the public equilibrium rate equations, let each bound-free absorption release just one electron in PIE. Add `sigma2` to `sigma` and then zero `sigma2` before building the equilibrium plasma. NEI allows a single absorption to eject two electrons. For a controlled comparison of reaction times alone, leave the atomic rates identical in both modes.

## Measure a gas temperature and an ion column

At radius $r$, read the gas temperature from `wind.profile(state)`. At impact parameter $b$, integrate ionic densities along the **full** chord. For an element with atomic number $Z$, Rincewind stores $Z+1$ charge states starting with the neutral. After running the 24-cell command above in the study archive, read its checkpoint.

```python
import numpy as np
from rincewind import radhydro

from experiment import build

wind, _, first = build("NEI-SR", cells=24)  # first is the index of neutral oxygen
state = wind.resume("first.state.npz")
kpc = 3.08567758149e21
q = wind.profile(state)
T = np.interp(2*kpc, q["radius"], q["temperature"])
oxygen = radhydro.columns(wind, state, [2*kpc])[0, first:first+9]
print(T, oxygen[5], oxygen[7])  # K, O VI and O VIII in cm^-2
```

![O VI and O VIII columns along full sightlines, showing both the gas calculation and the published values](figures/starburst-oxygen.png)

## Results at 28 Myr

Each pair gives **Rincewind / published curve**. Speed and temperature are local values at $r=2$ kpc. Columns are along the full chord at $b=2$ kpc. Rincewind used 819 shells, 160 inside the source, and 24 annuli for angular transport. The reference values come from the vector curves in [Figures 2 and 5](https://arxiv.org/abs/2203.15814). A dash means the curve lies below the plotted range.

| Wind | Speed [km/s] | Temperature [1,000 K] | O VI [cm⁻²] | O VIII [cm⁻²] |
|---|---:|---:|---:|---:|
| PIE | 774.4 / 772.4 | 37.6 / 38.6 | 3.61e12 / — | 9.60e06 / — |
| PIE-SR | 774.9 / 772.8 | 61.2 / 60.9 | 2.48e15 / 2.17e15 | 3.40e13 / 2.38e13 |
| NEI | 776.1 / 774.3 | 116.6 / 113.1 | 1.18e15 / 1.16e15 | 9.22e14 / 8.56e14 |
| NEI-SR | 776.3 / 775.7 | 128.4 / 125.0 | 2.26e15 / 2.16e15 | 3.23e15 / 2.97e15 |

Wind light enhances the NEI O VIII column **3.50 times**. The published enhancement is **3.47**. Our absolute NEI-SR column is 1.09 times the published value. Refining from 491 to 819 shells changes the NEI-SR temperature by -0.6% and the O VIII column by -0.7%.

Away from the starburst we also checked 14 radii between 0.25 and 7 kpc. For NEI-SR the largest absolute fractional differences from the paper are **0.2%** in speed, **8.5%** in temperature, **9.7%** in O VI column and **13.4%** in O VIII column. These are comparisons to plotted curves. The digitization and line widths limit their precision.

The two collisional controls are much colder. The Gnat & Sternberg loss table gives **20,930 K** at 2 kpc. The independent Cloudy loss table with the same abundances gives **30,705 K**. With finite reaction times, highly charged oxygen survives far outside the core. The resulting charge distribution suppresses line cooling.

Gas and ions evolve in time in NEI. For the comparison above, light adjusts immediately to changes in opacity and emission. In a separate 246-shell pair, [allowing time for photons to travel](radhydro.md) changes the O VIII column at 2 kpc by only 0.003%. A sudden change in source luminosity or an opaque shell can make the delay important.

### Two differences and how to test them

- Our PIE-SR O VIII column is 1.43 times the published value. At 491 shells, allowing two-electron ejection multiplies this column by 3.11 in PIE-SR and by 1.01 in NEI-SR. Compare identical atomic rates before interpreting the effects of reaction times.
- The published NEI-SR light above 739 eV in the spectrum labeled 200 pc is about twice as intense as in our wind. The intensities agree at 10 kpc. [Move the observer through the same emitting gas](hard-radiation.md) to reproduce the difference. The stellar bands and a sudden jump in the published spectra favor a change in the sampled radius for some photon groups. The original recording routine remains unverified.

We tested the first discrepancy by rerunning both irradiated winds with frequency-group averages of the cross sections from the authors' public code. We restricted each channel to transitions energetically possible at the group energy. At 491 shells the equilibrium O VIII column drops from $3.40\times10^{13}$ to $3.03\times10^{13}$ cm⁻², still 27% high. The NEI column changes by only +0.74%. Solving the oxygen balance on each set of profiles suggests that most of the remaining equilibrium difference arises from the spectrum. Its shape between the two radii shown in the paper has to be inferred.

### Put the same energy in at rest

![Density in the source and comparison of speed, O VIII and hard photons with two stationary injection models and one comoving model](figures/starburst-injection.png)

Could the additional kinetic energy explain the effect of comoving ejecta? We injected mass at rest with a thermal power multiplier of 1.08799. This matches the **integrated** thermal plus kinetic input of the comoving wind. The injected mass, light and chemistry are the same. The energy input at each age and place within the core can differ.

At 28 Myr the speed at 2 kpc comes within 1.7% of the comoving value, but the emission measure over 20–200 pc $\int n_e n_{\rm H}\,dV$ is **1.99 times** as large and the O VIII column $N_8$ is **35% higher**. The mean photon intensity $J_{739}$ above 739 eV comes closer to the published value at 200 pc, but is **1.80 times** the published value at 10 kpc. No choice of injection here fits both those intensities and the gas density. We infer local-velocity injection from the density and velocity inside the core, where the two treatments differ most. The paper does not specify this momentum source.

The right panel divides each quantity by the published value. All three simulations use 491 shells. In the student archive, the three input choices are the default, **--at-rest**, and **--at-rest --heat 1.08799**.

## What to check when changing the source

![Seven paired winds at different star formation rates and the same source radius](figures/starburst-rates.png)

We ran seven pairs, varying the normalization of the stellar history while leaving the halo and background fixed. Gas emissivity per volume scales with density squared at fixed temperature and ion fractions. The upper left panel divides the escaping photon rate above 739 eV by a square law normalized at $10\,M_\odot$ per year. It stays within 9% of unity. The O VIII column peaks near the middle of the range. The upper right panel gives the temperature at 2 kpc. Both columns are measured at an impact parameter of 2 kpc, where the ambient halo still contributes half the O VIII at the lowest star formation rate.

In an approximately steady, supersonic wind with nearly constant speed $v$, mass conservation gives $n\propto\dot M/(r^2v)$. For a two-body rate coefficient $\alpha(T)$, the remaining number of reactions per particle is approximately

$$
\int_r^\infty \frac{\alpha(T)n_e}{v}\,dr' \simeq
\frac{\alpha(T)n_e(r)r}{v}
$$

if $\alpha$ and the electron fraction vary slowly. A value below unity means an ion has a good chance of surviving expansion. Evaluate the integral along the wind if $\alpha$ changes quickly. For photoionization use the local photo rate in place of $\alpha n_e$. O VIII can come from both O IX recombination and O VII photoionization.

At $3\,M_\odot$ per year an O VIII ion at 2 kpc survives about twice as long as the local expansion time. Captures by O IX supply 96% of new O VIII there. At $30\,M_\odot$ per year it survives for only 3% of the expansion time, and O VII photoionization supplies 97% of new O VIII. Use **--sfr** and **--band** in the separate study archive to explore this change.

Keep the bolometric losses the same and transport only wind photons above the O VII ionization threshold of 739 eV. At a star formation rate of 10 this recovers 95% of the O VIII **increase** due to wind light. At 30 it recovers only 4%. Softer photons keep the dense gas warmer and help make O VII. In this wind a large photoionization rate per O VII ion produces little O VIII if the O VII is scarce.

For a nearly steady wind, integrate the nine oxygen fractions from the measured values at $3R_\star$ using $v\,dx/dr=A(r)x$. Here $A_{ij}$ is the transition rate from stage $j$ to $i$, and each column of $A$ sums to zero. With the final gas and radiation profiles, this recovers O VI and O VIII columns at 2 kpc to within 4.1% for three 491-shell winds forming 3, 10 and 30 solar masses of stars per year. Replacing only the temperature by an adiabatic $T\propto r^{-4/3}$ overestimates O VIII by a factor of 8.8 in the densest wind. In the most diffuse wind, imposing instantaneous balance at the measured temperature underestimates O VIII by a factor of 168.

There is also a useful scaling test. Multiply all radii, times, mass and power injection rates and stellar photon rates by $a$. Divide the ambient density and background intensity by $a$, and use $\Phi_{\rm new}(ar)=\Phi_{\rm old}(r)$ for the new potential. Gas speed, temperature, optical depth, charge fractions and ionic columns at corresponding positions stay the same. This holds for two-body, low-density rates and a correspondingly stretched source history. A fixed galaxy potential or a fixed stellar evolution clock breaks the symmetry.

## Predict the column for another starburst

![A steady wind prediction and two new evolving winds with star formation rates of 23 and 36, alongside two measures of the role of light](figures/starburst-forecast.png)

The solid blue curve uses the 28 Myr stars, a steady source and an expanding wind with finite reaction times. It predicts a minimum at about $23\,M_\odot$ per year and a subsequent rise. The two red points test predictions made before evolving those winds. The smallest starbursts have a substantial halo contribution which the steady wind omits.

In the right panel the purple curve counts the ions on the sightline which last entered O VIII by photoionization, even far upstream. The orange curve asks a different question. Given the **measured** O VII, how much O VIII can we explain by local rate balance? Add the reaction equations for O VIII and O IX to cancel all transitions between those stages. Outside the source this gives

$$
x_8 = \frac{k_{78}x_7+k_{68}x_6+k_{79}x_7}{k_{87}}
-\frac{1}{k_{87}}\frac{D(x_8+x_9)}{Dt}.
$$

Here $x_i$ is the oxygen fraction in stage $i$, $k_{ij}$ is the reaction rate from $i$ to $j$, and $D/Dt$ follows the gas. We allow one- and two-electron ionization and capture of one electron. In these winds $k_{68}=k_{79}=0$. Multiply the first term by the oxygen density and integrate over the chord to make the orange curve. At the reference rate this accounts for only 30% of the O VIII. **57%** of all O VIII was last made by light. In an expanding wind, an ion can outlive the conditions that made it.

The steady calculation uses no measured profiles. Try these two commands in the student archive to compare a mean correction to the injected power with local cooling throughout the source.

~~~sh
python steady/forecast.py uniform 36 --annuli 36
python steady/distributed.py local 36
~~~

At 36 the two estimates give $1.78\times10^{15}$ and $2.46\times10^{15}$ cm⁻². The evolving 655-shell wind gives **$2.32\times10^{15}$**. At 23 the simpler estimate happens to agree better, giving $8.30\times10^{14}$ versus **$8.16\times10^{14}$**. Refining from 491 to 655 shells changes neither measured column by as much as 0.5%. Both estimates assume the whole wind was launched under today's stellar conditions. When the source changes, the radiation reaches the outer wind much sooner than the gas does.

![Evolution of the O VIII columns after fixing the stellar inputs, compared to the steady prediction](figures/starburst-history.png)

To isolate source variability, we continued four 491-shell winds for another 24 Myr while holding the stellar rates at their 28 Myr values. The gas, ions and wind light kept evolving. At impact parameters of 2 and 5 kpc the largest errors of the local-cooling prediction across these winds fell from 16% and 48% to **4.1% and 5.7%**. The outer column took longer to settle. This is a useful control when deciding how long to run a wind with time-varying inputs.

We checked two new predictions with local cooling. At star formation rates of 27 and 38 solar masses per year, we predicted columns of $1.07$ and $3.13\times10^{15}$ cm⁻² at 2 kpc. The evolving winds gave $0.966$ and $2.98\times10^{15}$ cm⁻². Both changed by less than 0.5% between 491 and 655 shells.

## When did the gas leave the source?

![Errors in predicting O VIII at 2 and 5 kpc with different models of the gas and stellar history](figures/starburst-parcels.png)

Let a parcel leave the starburst at age $u$. Use the speed $v(r,u)$ of a steady wind with the stellar inputs at launch. It arrives at radius $r$ at time $t$. Conservation of mass gives

$$
t(r,u)=u+\int_{R_\star}^r \frac{dr'}{v(r',u)}, \qquad
\rho(r,t)=\frac{\dot M(u)}{4\pi r^2v(r,u)}\left(\frac{\partial t}{\partial u}\right)^{-1}_r .
$$

The gas injected in time $du$ passes the observer in time $dt$. When later gas catches up, $dt/du$ falls below one. This increases the density and changes the cooling and recombination rates.

Start with the stellar history, without using gas profiles from any simulation. At each radius select the launch age that gives $t=28$ Myr. The orange curve holds the light fixed at each parcel's launch age. Red updates the incident light along its flight. Purple also accounts for compression of the gas. We integrate the thermal and ionization equations along each flight before projecting the chord. Over seven winds the largest error in O VIII at 5 kpc falls from 51% to **3.4%**. The version with gas compression assumes freely expanding gas and prescribed speeds. It cannot account for collisions between shells or an extended halo.

We then predicted a wind with a star formation rate of $14\,M_\odot$ per year, marked with filled symbols. At 5 kpc, today's stars alone give $8.13\times10^{13}$ cm⁻². Following the gas and light gives **$4.95\times10^{13}$ cm⁻²**. The 491- and 655-shell winds gave $5.18$ and $5.15\times10^{13}$ cm⁻². The history model is **3.8% low** at the finer resolution. Across the three chords at 1, 2 and 5 kpc the measured O VIII column changes by at most 0.9% under refinement.

In the student archive, predict this wind with the commands below. Check $N(\mathrm{O\,VIII})$ in **steady/ages14_1.csv** against the spherical simulation. To make a different prediction, choose a rate with a hot transonic wind over the entire launch history.

~~~sh
python steady/sample_age.py 14
python steady/parcels.py 14 1
python experiment.py compare NEI-SR --cells 96 --sfr 14
~~~

The last command runs to 28 Myr. It prints columns at 2 kpc. For a 5 kpc chord, read its checkpoint.

~~~python
from experiment import build, KPC
from rincewind import radhydro

wind, _, first = build("NEI-SR", 96, sfr=14.)
state = wind.resume("compare.state.npz")
print(radhydro.columns(wind, state, [5*KPC])[0, first+7])
~~~
