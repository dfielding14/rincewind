[Velocity bins](velocity-bins.md) · [Cloud moments](cloud-moments.md) · [Head and tail growth](cloud-growth.md)

# Does fast gas have a different composition?

Imagine an ionized wind overtaking many neutral clouds. A cloud that acquires more of the wind also receives more momentum. Can we see the faster gas in a particular ion? First try the [closed-cell experiment](../examples/selective_capture.py), where no atoms change charge. Then turn on ionization and shielding in an [expanding lobe](../examples/capture_lobe.py).

## How many velocity bins?

Run `python examples/selective_capture.py`. Clouds initially at rest gain 50% of their mass from a wind moving at 1,000 km/s. By momentum conservation they end up moving at 333.3 km/s on average. Each cloud can acquire a different amount. The [analytic moment model](cloud-moments.md) predicts distinct speeds and dispersions for original and newly captured material.

| Velocity bins | All gas dispersion | Original speed | Original dispersion | Captured speed | Captured dispersion | Fraction of added kinetic energy lost to averaging |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.0 | 333.3 | 0.0 | 333.3 | 0.0 | 1 |
| 4 | 134.2 | 306.3 | 138.3 | 387.4 | 106.7 | 0.358 |
| 8 | 166.7 | 291.6 | 160.1 | 416.7 | 147.3 | 0.00251 |
| 16 | 166.9 | 291.5 | 159.9 | 416.9 | 148.3 | 0.00000155 |
| Analytic | 166.9 | 291.5 | 159.9 | 416.9 | 148.3 | 0 |

The speeds and one-dimensional dispersions are in km/s. The total mean is correct in **every** row. Sixteen steps with sixteen equally spaced velocity bins suffice for these particular moments. Try `--bins 8 12 16 --steps 32`. Change the event size or the velocity range and repeat the test.

## Add capture to a radiating wind

```python
import numpy as np
from rincewind import radhydro as rh
from rincewind.cloud_laws import CloudTail
from rincewind.clouds import Clouds, Sizes

sizes = Sizes([1.e29], [1.]).resolve_velocity(np.arange(1, 16)*2.e7/16)
clouds = Clouds(0., 0., sizes, 8.e11, population="sectional",
                law=CloudTail(cooling_fraction=.98))
model = rh.Medium(clouds=clouds, implicit=True, slip_heat=1., interface_light="path",
                  selective_capture=rh.SelectiveCapture(fraction=.15, variance=.005))
```

The default `selective_capture=None` shares the mass gain uniformly in each bin. To describe unequal capture, define $X$ as the fraction of new mass in an individual encounter. Each gram of new mass meets $(1-X)/X$ grams of resident gas. Weight encounters by the **new** mass. Set `fraction` to $a=\langle X\rangle$ and `variance` to $b-a^2$, where $b=\langle X^2\rangle$. For finite clouds require $0<a<1$ and $a^2\le b<a$. A pure wind cohort would carry mass with zero cloud count. The rate law determines how many grams are captured. These two parameters describe how they are shared.

## Estimate the encounter sizes from cooling

Try `selective_capture=rh.SelectiveCapture.cooling(nodes=32, max_fraction=.5)` with a cloud law that follows a [cooling path](parcel-cooling.md). For each trial blend with new fraction $X$, calculate its isobaric time $\tau(X)$ to reach the law's cooling criterion. Use the local pressure, donor composition and the specified `slip_heat`. Adopt a flat incident distribution per gram of wind and an exponential distribution of residence times with mean

$$
t_e=\frac{(1+\sqrt\chi)R_h}{|v_h-v_c|}.
$$

Here $\chi$ is the cloud to diffuse density ratio. For a law tracking the surviving head, use its radius $R_h=R(M_o/M)^{1/3}$. Otherwise use the whole cloud radius $R$. The calculation uses the current velocity and composition in each bin. The conditional probability of return for a blend is $q(X)=\exp[-\tau(X)/t_e]$. Estimate $a$ and $b$ by integrating $Xq$ and $X^2 q$ and dividing each by the integral of $q$. At zero slip every supported path has unit weight and no slip energy is available.

The integration range defaults to $0<X<1/2$. This avoids counting mostly hot gas as returning cloud material when the diffuse gas cools rapidly on its own. Try `max_fraction=1.` as a sensitivity test. Both the flat incident distribution and the residence time need calibration against resolved clouds. They determine how a given gain is shared. The chosen growth law still sets the mass gain. The reference blend determines the spectrum, with its normalization reduced by the kinetic energy of the spread.

Quadrature in $\sqrt X$ gives extra resolution to weak encounters. A cooling cutoff or a mismatch between the actual ionization energy and the equilibrium endpoint can leave only a narrow interval of supported fractions. If no sample has a finite return time, share that gain uniformly and record its surviving mass in `wind.transfers(state)["capture_unsampled"]` in grams. Check this account and vary the node count even if it vanishes.

## Which gas is ionized?

```sh
python examples/capture_lobe.py --photons 0
python examples/capture_lobe.py --photons 1e46
python examples/capture_lobe.py --photons 0 --shared
python examples/capture_lobe.py --photons 1e46 --shared
```

The lobe starts with diffuse ionized hydrogen at 200 km/s and neutral clouds at rest. Supply stellar photons to one lobe. Gas and interfaces emit in both experiments. After $5\times10^{10}$ s, sum the cloud ion columns along the axis, weighting each stream and shell by its ion inventory times the path length divided by the shell volume. The velocities below are positive outward and include only motion of the cloud centers.

| Capture | Stellar photons/s | H I speed (km/s) | H II column (cm⁻²) | H II speed (km/s) | H II dispersion (km/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shared | 0 | 5.09 | $1.59\times10^{16}$ | 5.10 | 0.25 |
| Unequal | 0 | 4.89 | $1.55\times10^{16}$ | 29.28 | 16.15 |
| Shared | $10^{46}$ | 5.38 | $4.70\times10^{17}$ | 5.56 | 0.08 |
| Unequal | $10^{46}$ | 5.22 | $4.70\times10^{17}$ | 6.10 | 7.37 |

Starlight can ionize slow material that was already in the clouds. The H II column increases and its speed becomes less distinctive. Try comparing the H II mass with the mass of gas the clouds acquired. They need not agree. The wind label counts stellar injection. The gas around the initial clouds has zero stellar label and can also be captured.

The table uses sixteen velocity bins. Doubling them keeps the displayed values for unequal capture. This is a three-shell teaching problem with approximate hydrogen rates. Check spatial, time and angular resolution separately before drawing physical conclusions. A column-weighted speed is an optically thin diagnostic. A saturated line needs radiative transfer and a covering estimate.

### Why does the velocity range matter?

In the illuminated example, try `python examples/capture_lobe.py --nodes 16`. With sixteen bins spaced by 12.5 km/s, the solver loses **all** the extra kinetic energy to bin averaging. The cooling calculation favors smaller encounters than in the table above. Refine the velocity spacing around the occupied cloud speeds.

```sh
python examples/capture_lobe.py --photons 0 --span 40 --bins 16 --nodes 32
python examples/capture_lobe.py --photons 0 --span 40 --bins 64 --nodes 64
```

Here `--span 40` sets the spacing to $40/N_{\rm bins}$ km/s. The outer bins remain open. The table gives H II speeds and dispersions in km/s, using cooling to select encounter sizes.

| Velocity bins | Cooling nodes | Speed without stars | Dispersion without stars | Speed with stars | Dispersion with stars |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 16 | 10.949 | 4.127 | 5.673 | 2.486 |
| 16 | 32 | 11.367 | 4.525 | 5.673 | 2.474 |
| 16 | 64 | 11.410 | 4.542 | 5.673 | 2.475 |
| 16 | 128 | 11.408 | 4.542 | 5.673 | 2.475 |
| 64 | 64 | 11.412 | 4.543 | 5.674 | 2.514 |

Refining the cooling integral matters most for the unilluminated clouds. The illuminated width is still sensitive to velocity spacing. In the last row, projection removes 0.05% of the kinetic energy added by unequal capture without stars and 0.12% with stars. Doubling the span at the same bin count gives widths of 4.542 and 2.504 km/s. All these runs give zero for `capture_unsampled`.

## How the two populations are constructed

For an accepted transfer let $G$ be gross growth, $L$ be gross loss and $M'=M+G-L$. The [shared-donor update](../rincewind/cloud_sources.py) can strip some of the gas that just arrived. Eliminating the cold donor from its linear equations gives the surviving incoming fraction

$$
y=\frac{G}{M'}\frac{M'+\sqrt{MM'}}{M'+\sqrt{MM'}+L},\qquad r=1-y.
$$

For every ion, grain mass, grain count and wind tracer, the new concentration is $r c+y h_*$, using the old concentration $c$ and the common hot donor $h_*$. The surviving launch material has zero incoming concentration. It uses the same linear survival factor here. This agrees to second order in the transfer with continuous uniform stripping.

Write $Z$ for the old fraction of a particular cloud in this step. Its first three mass-weighted moments are $r,\ r^{2-a},\ r^{3-3a+b}$. Two-node Gaussian quadrature gives two positive masses with those moments. A node at $Z=z$ with mass weight $w$ receives mass $wM'$, count $Nwz/r$ and concentrations $zc+(1-z)h_*$. This conserves cloud count, elemental inventories and the mean transfer. It approximates the distribution at higher orders.

Let $v'$ be the shared final speed and $u_*$ the hot donor speed. Put $d=(u_*-v')/r$. The node speed is $v'+(r-z)d$. The extra kinetic energy is $M'\,\mathrm{Var}(Z)d^2/2$. If drag and recoil leave less slip energy available, shorten both velocity offsets by the same factor. Deduct the extra energy from the prompt interface loss before calculating its photons. The reference [cooling trajectory](parcel-cooling.md) still determines the growth rate and spectral shape. Neither partial cooling nor thermalization of diffuse eddies funds the spread.

Each cohort inherits the specific thermal enthalpy and shape of its parent. Sort by individual mass and speed, combine extensive inventories, restore the spherical area floor and calculate shielding for the resulting populations. Pressure, radiation and drag act on the new bins. The two nodes represent whole clouds with different growth histories. Describing different parts of a single cloud this way is an additional physical assumption.

## Which grains are exposed?

For a dusty wind with one uniform cloud layer, add `capture_dust=True` to process grains during the [cooling passage](grain-passage.md). Each cohort carries its own ions and grains. Use the **parent** stream's reference trajectory for both cohorts, after deducting the energy placed in their relative motion. This assigns one exposure history even if the two cohorts acquire very different amounts of wind.

First compute the sample $S$ of hot material allowed by the cooling time and the available hot and cold masses of the parent. The trajectory calls for $D$ grams of resident material per gram of new gas. For a cohort with $H_i$ incoming and $C_i$ resident grams, expose

$$
S_i=\min\left(S\frac{H_i}{\sum_j H_j},\frac{C_i}{D}\right)
$$

grams of its hot donor and $D S_i$ grams of its cold donor. Omit the second bound if $D=0$. The surviving solids and released neutral atoms join **that cohort** before sorting. A virgin cloud is left alone. A stream that dissolves returns its processed inventory to the diffuse gas.

Why apply the cooling clock before splitting? As the step shrinks, fewer clouds receive a large impulse. Both their acquired and resident masses can scale with the step. Applying a second duration limit to that shrinking group would make the processed mass per unit time tend to zero.

Try the [receiving-cloud test](../tests/test_selective_capture.py) with $X=1/2$ and $D>1$. In a short step, repeated encounters are rare. One gram of new wind meets one gram of old gas. If the cooling clock allows the full gain, the pair limit exposes one resident gram and $1/D$ hot grams per gram gained. In the test, steps of $10^{10}$, $5\times10^9$ and $2.5\times10^9$ s expose 0.99979, 0.99989 and 0.99995 resident grams per gram gained. The faster cohort accounts for over 99.99% of the eroded mass in the last step. With a broad distribution of encounter sizes, three moments need not resolve every cap on processing. Check the feed ratio and the distribution of grain loss across velocities.

## Check numerical losses

- `wind.transfers(state)["capture_spread"]` measures the cumulative kinetic energy resolved at capture, before bin averaging. It is already included in cloud motion.
- Report `projection_loss` and `stream_loss`. Binning and radial transport can erase the entire effect. These numerical losses do not emit photons or drive turbulence.
- Refine around the speeds of the products and check individual ion columns and widths. Where unrelated streams intersect, their projection loss can exceed the entire energy supplied by uneven capture. Keep the minimum mass pivot fixed when varying mass bins.

Use one uniform, thermally supported layer with [sectional velocity bins](velocity-bins.md). Diffuse eddies, stars, ions, grains and binary events are available. Internal cloud turbulence, finite pressure response, displacement, detached streams and deferred heating are excluded. Each bin holds one composition and one mean velocity. The two-node approximation cannot predict arbitrary line shapes or preserve a distribution of optical depths within a bin.
