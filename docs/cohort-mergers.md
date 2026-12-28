# Which ages of stripped gas can share a stream?

Suppose the oldest gas has just cooled and the next group is still hot.
Combining the two can erase almost all of the cool gas. Combining two
younger groups at similar temperatures may preserve the cool mass
better. Use the following option to test this idea.

~~~python
from rincewind import radhydro as rh

year = 365.25 * 86400
clock = rh.BirthIntervals(count=3, width=100 * year, entropy_after=1)
law = rh.StrippedGas(cohorts=clock)
~~~

Allocate four detached streams of equal object mass for each combination
of parent and birth mixture. See [how to initialize the gas](stripped-gas.md).
Every 100 years a stream must become available for new gas.

1. Use a vacant slot if one exists. Its mass must be zero at every radius.
2. Exclude the newest group from consideration. In general,
   `entropy_after=k` protects the first `k` slots. Set it to zero to
   consider every adjacent pair.
3. Predict how much entropy each remaining adjacent pair would produce
   on mixing. Sum over layers and radial cells. Merge the pair with
   the smallest sum. The oldest pair wins a tie.
4. Shift younger groups up one slot to leave the first one empty.
   No gas is erased. The pair's relative kinetic energy heats the gas.

In this example the two candidates are slots 1 and 2, or slots 2 and 3,
counting from zero. Each birth mixture of each parent gets one decision
for the entire flow, so material moving between radial cells meets the
same generations. The slots remain ordered. They no longer specify the
exact dates when the older gas entered the stream. Leave `entropy_after`
unset for the usual fixed birth intervals and a single pool of old gas.
The option supports [a finite pressure response](cloud-response.md)
or instantaneous equilibrium in **dilute** gas. It excludes displacement
of the wind by the clouds.

## Entropy produced in a merger

In one layer of one cell let $N_{is}$ count particles of species $s$
in each group $i=1,2$. Count each ionic charge and the free electrons
separately. Define $N_i=\sum_s N_{is}$, $N_s=\sum_i N_{is}$ and
$N=\sum_i N_i$. Write $E_i$ for thermal energy, $V_i$ for volume,
$E=E_1+E_2$ and $V=V_1+V_2$. Let $q$ be this layer's share of
the kinetic energy lost in the merger,
$$
Q=\frac12\frac{M_1 M_2}{M_1+M_2}(u_1-u_2)^2.
$$

For fixed total volume and frozen species the change in ideal monatomic
gas entropy is
$$
\frac{\Delta S}{k_B}=\frac32\sum_i N_i
     \ln\frac{(E+q)N_i}{E_i N}
 +\sum_{i,s}N_{is}\ln\frac{N_{is} V}{N_s V_i}.
$$

The first term measures the change in temperature and the second the
change in partial densities. Both are nonnegative. Empty species give
zero. Each species has the same particle count before and after the
merger, so its entropy constant cancels. Ion binding energy, dust and
random cloud motions are excluded from $E_i$.

At common pressure the layer volume is proportional to its total
enthalpy $H_i$, including turbulent support. Mixing increases the
combined volume by the factor $b=1+q/(H_1+H_2)$. To use the formula
above, imagine compressing the result adiabatically back to $V$. This
leaves its entropy unchanged and restores the original energy in random
motions. Use $H_i$ in place of $V_i$ and replace $q$ in the temperature
term by $(H_1+H_2)(b^\gamma-1)/\gamma$.

## What to check

The change in entropy can be arbitrarily small while a line fades by
a factor of two. Mix equal volumes of hydrogen at the same temperature
and nucleus density, one neutral and one with a tiny ionized fraction.
If the two gases have the same velocity, the temperature stays the
same while the integrated recombination rate halves. The rate scales
as the square of the ionized fraction. There is no guarantee about
future cooling, light or the mass below a temperature threshold.
The entropy calculation excludes grains and molecular excitation.

Even a trace of fresh gas can force a merger of two older groups
when the newest one is protected. In a wind with intermittent
stripping, compare with `entropy_after=0`.

### A test with a dusty wind

In a southern M82 lobe with three cloud sizes and one mixture per
size, start every birth interval 1 kyr apart. At 10 kyr compare
with the wind in which all ten groups have kept their own histories.
Measure the stripped gas at 0.406–3.402 kpc immediately after the
tenth boundary. This trial includes a finite pressure response and
omits thermal charge exchange. The last two columns are ratios to
the result with ten independent groups.

| `count` | `entropy_after` | Mass below 20,000 K | O VI 1032 Å luminosity |
| ---: | ---: | ---: | ---: |
| 3 | `None` | 0.446 | 0.984 |
| 3 | 0 | 1.051 | 0.949 |
| 3 | 1 | 1.084 | 0.995 |
| 5 | 1 | 0.983 | 0.999 |

The mass in detached gas in this region differs by less than 0.001%
across these choices. With four slots, protecting the youngest helps the O VI
prediction but increases the error in cool mass relative to allowing
every pair. Six slots with protection work well for both measurements
at this time.

At fixed width, increase the count until no groups have to be combined
over the time of interest. Compare line fluxes, dust survival and cool
mass before and after individual boundaries. Then decrease the width.
Even the youngest group can contain gas that ionizes faster than the
duration of one interval. Estimate [when hydrogen supplies the first
electrons](mixture-spectra.md#how-soon-do-the-electrons-appear).

[Entropy calculation](../rincewind/radhydro/cohort_entropy.py) ·
[Independent check against phase temperatures and densities](../tests/test_cohort_entropy.py) ·
[Restart at a boundary](../tests/test_birth_intervals.py)
