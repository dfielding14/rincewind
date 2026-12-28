# Which new material should join a moving stream?

In a wind, a group near the peak of the O VI emission at one radius can be too cold to emit at another. Changing the groups everywhere at once would move old gas that has already cooled, changed its charge or separated from the parent cloud.

The optional `EnthalpySampling` changes only the **supply of new material**. It works with [stripped gas](stripped-gas.md), including the pressure and stress limits of `SurfaceFeed`. Its objective is to keep gas with similar launch temperatures together. Temperatures can still diverge after launch.

## Choose a reference in the wind

At a representative site suppose the mixture receives 0.015 grams of wind per gram stripped from the parent. Each gram of wind can supply about $8\times10^{15}$ erg of heat. If the proportions also fluctuate across the interface, sample a distribution of mixtures.

~~~python
from rincewind import radhydro as rh

sigma = 1.5       # width in natural log of the hot-to-cold ratio
eta = .015        # mass supply ratio H/C
energy = 8.e15    # erg/g of wind
sample = rh.EnthalpySampling(sigma, reference=eta*energy, max_shift=.5)
mix = rh.MixingRatios.lognormal(sigma, 24)
law = rh.StrippedGas(ratios=mix, sampling=sample)
~~~

Use `law` in `rh.Medium` with one unforced stream per mixture per parent. In `rh.stripped_rates(wind, state)`, `birth_shift` gives the **requested** displacement for each parent and cell. Values larger than `max_shift` in absolute value are clipped on application. Check how much of the gas and mechanical power enters in those cells.

## Follow the enthalpy at birth

Let $q$ be the wind-to-cloud mass ratio of an individual mixture, and $x=q/(1+q)$. For mixing at constant pressure its initial thermal enthalpy per gram exceeds that of the parent by approximately

$$
x(h_h-h_c)+\tfrac12 b\,x(1-x)(u_h-u_c)^2 \simeq qE,\qquad
E=h_h-h_c+\tfrac12 b(u_h-u_c)^2 .
$$

Here $h_h,h_c$ exclude turbulent support. If the receiving stream cannot store random motions, include the wind eddy enthalpy in $h_h$. The fraction $b$ of the relative kinetic energy heats the gas directly. The last approximation requires $q\ll1$. The temperatures also depend on changes of pressure, the motion of previously stripped gas and ionization.

With [finite pressure response](cloud-compression.md), the cloud and wind first mix at their combined volume. Heating then raises internal energy. Use $E=h_h-h_c+\gamma b(u_h-u_c)^2/2$ in the reference energy for this case. The solver includes this factor of $\gamma=5/3$ in its local estimate. Later pressure adjustment can change the temperatures substantially.

How small should $q$ be? Suppose the hot donor has the larger thermal enthalpy and the partition of heat is fixed. The enthalpy term in the excess is smaller than its small-$q$ estimate by a factor $1/(1+q)$. For the heat from relative motion the factor is $1/(1+q)^2$. At $q=0.1$ the initial excess is therefore only 83–91% of $qE$. This estimate labels the streams. Energy transfer in the solver always uses the masses and momenta themselves.

With a lognormal distribution of donor ratios $q=\eta\exp(\sigma z-\sigma^2/2)$, the coordinate $z$ is standard normal per gram of stripped gas. The material in a stream keeps the same $qE$ when

$$
z+d=\text{constant},\quad d=\ln(\eta E/\text{reference})/\sigma .
$$

Move the two donor distributions relative to the fixed streams. If the initial shares of the two supplies in stream $i$ are $c_i,h_i$, the new shares are

$$
c'_i = t_i c_i/Z_c,\quad h'_i = t_i h_i/Z_h,\qquad
t_i=(h_i/c_i)^{d/\sigma},\quad Z_c=\sum_i t_i c_i,\quad Z_h=\sum_i t_i h_i.
$$

Here $c_i,h_i$ are fractions, distinct from the specific enthalpies above. Both supplies still sum to one. Displacing a normal distribution by $d$ multiplies its density by a constant times $\exp(dz)$. In a continuously sampled lognormal distribution $Z_h/Z_c=\exp(\sigma d)$. A coarse set of mixtures can give appreciably different values.

To check the sampling independently of the small-$q$ approximation, compute the ratio of $qE$ in each stream to its reference value. For the estimated supplies this is $\exp(\sigma d_{\rm requested}) Z_c/Z_h$, with $Z_c,Z_h$ evaluated at the clipped shift. This factor is the same for every stream. A value far from one can signal poor sampling or a shift outside the design range.

With `SurfaceFeed` the wind first estimates $b$ using the original distribution. It then recalculates the allowed thrust and stirring with the new shares. If either supply vanishes or $E\le0$, the displacement is zero. A parent's last remnant uses the original shares. Old gas stays in its stream and its phase and age evolve as usual. Areas, drag and the kinetic energy converted to heat can change if two pieces of gas at different velocities now enter the same stream.

## Compress a set of parcel histories

Use [line yields and velocity moments](mixture-spectra.md) at one reference site to choose the streams. The example uses a synthetic line.

~~~python
import numpy as np

fine = rh.MixingRatios.lognormal(sigma, 193, stretch=1.8)
x = eta*np.array(fine.hot)/(eta*np.array(fine.hot) + fine.cold)
yield_per_gram = np.exp(-.5*((x-.02)/.008)**2)
few, i = sample.compress(fine, 15, hot_fraction=eta/(1.+eta),
                         emission=yield_per_gram)
law = rh.StrippedGas(ratios=few, sampling=sample)
print(len(i), "velocity groups")
~~~

The algorithm matches `fine` in both donor totals and kinetic energy partition at zero displacement. It also enforces these moments with the factors $t_i$ for both displacement limits. At either limit this matches the displaced distributions exactly in their energy partition **at a supply ratio of $\eta Z_h/Z_c$**. Only at that ratio do all hot mass fractions equal their reference values. Other energies and incident spectra may require new tests. Use remaining groups to match the largest independent variations of the line strengths and their first speed moments over the three displacements.

Compare with `sampling=None`, which fixes the donor shares everywhere. Increase the numbers of velocity and age groups separately. The transformation has no guarantee of accuracy for an arbitrary set of donor weights, a wind-dominated mixture or a rapidly changing light field.
