[Rincewind](../README.md) · [Manual](README.md) · [Cloud populations](population.md)

# Can the cloud solver recover a changing mass distribution?

Splits and mergers can exactly balance in number while redistributing mass. In the test below, both the count and the mean mass stay constant. After one reaction time, the **total cloud area falls by 10.20%**. Using the mean mass for every cloud would give constant area. This difference matters for drag, mixing and interception of clouds along a sightline.

Run the [one-cell tests](../tests/test_kinetic_solution.py) from the repository root.

~~~sh
python -m unittest discover -s tests -p test_kinetic_solution.py
~~~

The tests start with identical clouds of mass $m_0$ and effective count $N_0$ in volume $V$, with no transport, injection or hot–cold exchange. The destruction threshold stays at $2^{-30}m_0$, well below the smallest bin center.

Let $x_i=m_i/m_0$, $n_i=N_i/N_0$ and $P_q=\sum_i n_i x_i^q$. Recover $m_i$ from the **actual mass divided by count** in each occupied bin. All moments start at unity. $P_0$ measures count and $P_1$ mass. $P_2$ and $P_3$ emphasize the high-mass tail. At fixed cloud density, both projected and surface area of spheres scale as $A/A_0=P_{2/3}$.

## Split or merge

For binary splits into equal halves at constant rate $a$ per cloud, generation $j$ at $\theta=at$ has

$$
x_j=2^{-j},\qquad n_j=e^{-\theta}(2\theta)^j/j!,\qquad
P_q=\exp[(2^{1-q}-1)\theta],\qquad j=0,1,\ldots
$$

A randomly chosen mass element experiences a Poisson number of splits. Its generation probabilities are the mass fractions $n_jx_j$. See [Doumic & Van Brunt, Proposition 1](https://arxiv.org/abs/1704.06087) with zero growth and two daughters.

For mergers with constant symmetric kernel $K$ in units of volume per time, let $\tau=KN_0t/(2V)$. The [Smoluchowski solution](https://arxiv.org/pdf/2103.09481#page=2) for initially equal masses gives

$$
x_j=j,\qquad n_j=\frac{\tau^{j-1}}{(1+\tau)^{j+1}},\qquad j=1,2,\ldots
$$

Hence $P_0=(1+\tau)^{-1}$, $P_1=1$, $P_2=1+2\tau$ and $P_3=1+6\tau(1+\tau)$. The factor $1/2$ counts each unordered pair once, including pairs within the same bin.

There is a simple check of the upper mass boundary. Put bins at $x=1,\ldots,k$. The last bin collects every merger product with $x\ge k$. These products can never return to a lower bin, and the constant kernel is insensitive to their individual masses. At $\tau=1$ their normalized count is $2^{-k}$, their mean is $k+1$ and their variance is 2. Keeping their mass and count gives $P_2=3-2^{1-k}$ in the limit of small time steps. With just three bins, the last mean reaches 4 and $P_2$ reaches 2.75. Halving the time step cannot recover the variance lost in that bin.

## Split and merge at fixed total count

Set $KN_0/(2V)=a$. Then $dP_0/d\theta=P_0-P_0^2$, so $P_0=P_1=1$ at all times. Each process accumulates $N_0\theta$ events. For a split, $x^q$ changes by $(2^{1-q}-1)x^q$. A merger contributes $(x+y)^q-x^q-y^q$. Summing gives

$$
\frac{dP_2}{d\theta}=2-\tfrac12 P_2,\qquad
\frac{dP_3}{d\theta}=6P_2-\tfrac34 P_3.
$$

Thus $P_2=4-3e^{-\theta/2}$ and $P_3=32-72e^{-\theta/2}+41e^{-3\theta/4}$. At $\theta=1$, the variance of $m/m_0$ is $P_2-1=1.1804$. The following reference values apply at $\theta=1$ for splits and $\tau=1$ for mergers.

| Process | Count $P_0$ | Area $P_{2/3}$ | $P_2$ | $P_3$ |
| --- | ---: | ---: | ---: | ---: |
| Splits | 2.718282 | 1.296828 | 0.606531 | 0.472367 |
| Mergers | 0.500000 | 0.759814 | 3.000000 | 13.000000 |
| Both | 1.000000 | 0.897978 | 2.180408 | 7.696821 |

## Time and mass resolution

![The two separate mass distributions converge at second order in time. With both processes active, area falls at fixed count, and the high-mass tail needs finer bins than the area.](figures/kinetic-validation.png)

**Top row.** Use 24 bins aligned with the discrete masses in each pure solution. Symbols show the mass fractions at $\theta=1$ or $\tau=1$ after 96 steps, with lines joining the exact values. The $L^1$ error sums absolute mass-fraction discrepancies over all 24 bins. The reference includes merger overflow and neglects less than $10^{-24}$ of the split mass. The errors are $7.39\times10^{-6}$ for splits and $1.34\times10^{-5}$ for mergers. Over 24–384 steps, halving the time step reduces each error by a factor of 4.00–4.05. Each step calls [exchange_cells](../rincewind/cloud_sources.py) once.

**Bottom row.** Activate both processes and use logarithmically spaced bin centers from $x=2^{-8}$ to 16. The squares on the left show area with 49 bins and $\Delta\theta=1/256$. The right panel shows absolute relative errors at $\theta=1$ after 512 steps. The table gives the **signed errors in percent**, and includes a pure merger comparison on a logarithmic grid from $x=1$ to 32.

| Bins per factor of two | Both, area | Both, $P_2$ | Both, $P_3$ | Mergers, $P_3$ |
| ---: | ---: | ---: | ---: | ---: |
| 1 | +0.538 | −6.87 | −21.2 | −17.0 |
| 2 | +0.121 | −1.70 | −5.85 | −2.70 |
| 4 | +0.0230 | −0.350 | −1.28 | −0.170 |
| 8 | +0.00562 | −0.0912 | −0.342 | −0.00860 |

Using 256 steps changes these errors by less than 0.003 percentage points. At the finest spacing, extending the combined grid to $[2^{-10},64]$ also changes the errors by less than 0.003 percentage points. Reproduce the table from the repository root with

~~~sh
PYTHONPATH=tests python - <<'PY'
import numpy as np
from test_kinetic_solution import monodisperse, moments

for b in (1, 2, 4, 8):
    grid = np.exp2(np.arange(-8*b, 4*b+1)/b)
    x, n, _ = map(np.asarray, monodisperse(grid, 1., 1.)(512))
    _, area, _, p2, p3 = moments(x, n)
    grid = np.exp2(np.arange(5*b+1)/b)
    x, n, _ = map(np.asarray, monodisperse(grid, 0., 1.)(512))
    exact = [.89797787132, 4-3*np.exp(-.5), 32-72*np.exp(-.5)+41*np.exp(-.75), 13.]
    print(b, 100*(np.array([area, p2, p3, n @ x**3])/exact - 1))
PY
~~~

Pooling unequal masses at their mean increases spherical area and lowers $P_2$ and $P_3$ at each averaging operation. The area error alone can hide a poorly resolved tail. These checks isolate population evolution with constant rates. In a wind, repeat the spacing and range tests for the observables of interest. Keep the physical destruction mass fixed when changing the smallest bin. The test rates provide no calibration for breakup or sticking in a wind.

## Independent area calculation

For the combined case, evaluate the Laplace transform $F(s)=\sum_i n_i e^{-s x_i}$ of the **unbinned** distribution. The same event bookkeeping gives $\partial_\theta F=2F(s/2)-3F+F^2$. Set $D=F-e^{-s}$ to avoid subtracting nearly equal numbers at small $s$. For $0<q<1$,

$$
P_q=1-\frac{q}{\Gamma(1-q)}\int_0^\infty D(s)s^{-q}d\ln s.
$$

The grid below represents $s/2$ exactly except at the lower boundary, where we take $D=0$ since $D=O(s^2)$. This numerical reference uses no mass bins.

~~~python
from math import gamma
import numpy as np
from scipy.integrate import solve_ivp

d, cut, q = 4, 48, 2/3
s = np.exp2(np.arange(-d*cut, d*cut+1)/d)
y = np.exp(-s/2)

def rhs(theta, D):
    rate = y*(2+y)*np.expm1(-s/2)**2 + (2*y*y - 3 + D)*D
    rate[d:] += 2*D[:-d]
    return rate

r = solve_ivp(rhs, (0., 1.), np.zeros_like(s), method="DOP853",
              rtol=2.e-12, atol=2.e-14)
assert r.success
print(1 - q*np.log(2)/(d*gamma(1-q)) * (s**(-q) @ r.y[:, -1]))
~~~

Doubling the sampling from 4 to 8 points per factor of two, extending the range from $2^{\pm48}$ to $2^{\pm64}$ and tightening both time tolerances tenfold leaves $A/A_0=0.89797787132$ unchanged to the digits shown.
