# Which gas supplies the light at each speed?

You have many gas samples and want to try new spectral lines later. For an optically thin line, summarize each **parent charge** separately. For example, electron excitation of O VII and recombination of O VIII can both supply O VII light. Their temperature and speed distributions can be very different.

For each sample, multiply the local electron density by the **number** of parent ions. If you have ions per gram, multiply by gas mass too. Include any aperture weight in this product. Use the observed component of the velocity and, optionally, a local rms dispersion in the same units. No equilibrium ion fractions are needed.

## Try two parents

The following synthetic gas has increasingly fast motion at higher temperatures. The rates illustrate excitation and recombination and have units of erg cm³/s. Compare a single temperature per parent with six temperatures and the direct sum over all the gas.

~~~python
import numpy as np
from rincewind.emission_moments import summarize, line

T = np.geomspace(2.e4, 2.e6, 201)                  # K
v = 100 + 500 * (1 - np.exp(-T / 2.e5))           # km/s
sigma = 15.                                        # km/s
ne = 1.e5 / T                                      # electrons/cm³
ions = 1.e50 * np.exp(-0.5 * ((np.log10(T) - 5.2) / 0.4)**2)
donors = 1.e50 - ions

def excite(T):
    return 1.e-20 * np.exp(-2.e5 / T)

def capture(T):
    return 1.e-22 * np.sqrt(1.e5 / T)

for n in (1, 6):
    ion = summarize(T, ne * ions, v, sigma, nodes=n)
    donor = summarize(T, ne * donors, v, sigma, nodes=n)
    print(n, line([(ion, excite), (donor, capture)]))

light = ne * (ions * excite(T) + donors * capture(T))
speed = np.average(v, weights=light)
width = np.sqrt(np.average((v - speed)**2 + sigma**2, weights=light))
print("Direct", light.sum(), speed, width)
~~~

The three results are power in erg/s, centroid and rms width in km/s. The width includes the separation of the two populations. With one node the centroid is 265 km/s. With six it is 374.87 km/s, close to the direct result of 374.83 km/s. An empty or dark line has zero power and undefined centroid and width (`NaN`).

Keep `ion` and `donor` and change the two rate functions later. For a tabulated rate, use a function such as `lambda T: np.interp(np.log10(T), logT, rate)`. Save a record's four arrays with `np.savez(path, **vars(ion))`. Load them into `rincewind.emission_moments.PairSummary` by field name.

## Why keep the velocity matrices?

Let $w_i$ be the pair weight in sample $i$, $x_i=\log_{10}(T_i/\mathrm K)$ and $q(T)$ the rate. The [algorithm](../rincewind/emission_moments.py) constructs an $m$-node [Gaussian quadrature](https://dlmf.nist.gov/3.5.vi) for $x$ with weights $w$. To calculate velocities, interpolate $\sqrt q$ at its nodes with a polynomial $p(x)$ of degree at most $m-1$. Use the **same nonnegative light** $w_i p(x_i)^2$ for power, centroid and width. Its sum is precisely the Gaussian estimate for $q$ because the rule integrates $p^2$ exactly.

At one node, the rule uses the pair-weighted geometric mean temperature. It assigns the same rate to all speeds. With more nodes, the two matrices retain the correlation of temperature with speed and its scatter. To see how they work, write $a_j=\sqrt{W_j q(T_j)/L}$, where $T_j,W_j$ are the Gaussian temperatures and pair weights and $L=\sum_j W_j q(T_j)$. The symmetric matrix $V$ describes motion projected onto the polynomial basis. The triangular matrix $R$ accounts for the remaining scatter and local dispersion. For this one parent the centroid and variance are
$$
 \bar v=a^\mathsf T V a,\qquad
 \sigma^2=\|Va-\bar v a\|^2+\|Ra\|^2 .
$$
Adding squares lets the code calculate a narrow width without subtracting two large squared speeds. The record uses at most $m(m+3)$ numbers, or 54 per parent at the default $m=6$. When the gas has $m$ or fewer distinct temperatures, their values and weighted velocity statistics are retained exactly.

## Check the width separately

Power is exact for $q$ of degree up to $2m-1$ in $x$. All three results are exact when $\sqrt q$ is a polynomial of degree up to $m-1$. Good power alone does **not** guarantee a good width or centroid. A sharp peak between the nodes can even go undetected.

Repeat with more nodes and check against direct sums. For well-separated phases, summarize each separately and include all the records with their corresponding rates in `line`. These records assume a fixed aperture, sightline and dispersion. They omit scattering and rate dependencies other than temperature. If the desired lines are already known, you can simply save their exact powers, centroids and widths. To choose streams *before* evolving a wind, see [sampling the mixtures](mixture-spectra.md).
