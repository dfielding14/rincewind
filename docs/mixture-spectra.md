# Which mixture speeds carry the light?

A thin range of temperatures can produce most of the light in a spectral line. The speeds that carry most of the momentum of [gas stripped from clouds](stripped-gas.md) can miss this temperature range altogether. If you know how much light each mixture emits, use `compress_for_lines` to select a few of the original mixtures **before** starting the wind.

## Try a narrow line

Suppose the mean wind mass fraction is $f=0.03$. Most of the light per gram comes from material with a wind mass fraction near $x=0.12$. The following example uses a synthetic emissivity. The quoted velocity is in the frame of the cold gas.

~~~python
import numpy as np
from rincewind import radhydro as rh

f = .03
slip = 800.  # km/s

def motion(mix):
    hot = f*np.array(mix.hot)
    mass = hot + (1.-f)*np.array(mix.cold)
    return mass, hot/mass

fine = rh.MixingRatios.lognormal(1.5, 193)
mass, x = motion(fine)
light = np.exp(-.5*((x-.12)/.015)**2)
few, i = fine.compress_for_lines(5, hot_fraction=f, emission=light)
for mix, line in [(fine, light), (few, light[i])]:
    m, x = motion(mix)
    flux = m @ line
    speed = slip * ((m*x) @ line) / flux
    print(len(x), flux, speed)
~~~

Use `few` as `rh.StrippedGas(ratios=few)`. Allocate a detached stream for each of the `len(i)` mixtures per parent and age. Each of these streams gets the same proportion of wind to cloud as a row `i` of the original distribution. Its share of the **total** supply can change greatly.

## How much information do we need?

Write $c_i,h_i$ for the fractions of the two donors going into mixture $i$. Its share of the total mass is $m_i=(1-f)c_i+fh_i$. In units of the slip, its speed relative to the cloud at birth is $x_i=fh_i/m_i$. Reweight $c_i$ and $h_i$ by the **same** nonnegative multiplier, leaving $x_i$ unchanged. In this example five independent sums constrain the weights.

1. The respective sums of $c_i$ and $h_i$ fix both donor masses and the total momentum.
2. The sum of $m_i(x_i-f)^2$ fixes the kinetic energy in the spread of speeds. The remaining energy of relative motion is available to heat or stir the gas.
3. For line yield $L_i$, the sums of $m_i L_i$ and $m_i L_i x_i$ give the total light and its first velocity moment.

Both sums in the last step match to numerical precision here. The spectra of an evolving wind may depend on subsequent drag, cooling, return and absorption.

## Several lines, ages or wind conditions

Give `emission` one row per original mixture and a column per measurement. All entries must be finite and nonnegative. Supply a scalar `hot_fraction` for one wind, or a value for each column. For constant input over a time $t$, use the **integrated** energy emitted by an isolated parcel up to age $t$, per gram of mixture. Multiplying the average yield by the total input rate gives the instantaneous light from gas of all ages. This construction assumes that the donors and the conditions along each parcel history stay the same throughout the injection.

[The algorithm](../rincewind/mixture_spectra.py) matches the first two mechanical constraints for every supplied $f$. If these constraints need more velocities than the requested group count, increase the count or choose fewer distinct values of $f$. Each yield is normalized by its original mean. The residual in the first moment is measured about the original line centroid, in units of one tenth of the slip. When the remaining slots cannot match all the light and velocity moments, the algorithm uses their leading independent variations from a singular value decomposition. The reference distribution for that calculation is the mixture mass at the median of the distinct $f$ values. A small change of scale protects rare, bright mixtures.

Following the idea of [positive quadrature on a finite set](https://arxiv.org/abs/1611.02065), a linear program finds nonnegative weights reproducing the retained moments. At a vertex of this program there can be at most as many occupied speeds as independent constraints. Among such solutions the code minimizes the weighted sum of the largest absolute omitted moment at each speed. It can return fewer groups than requested. For a fixed selection, inspect the light and centroid errors **column by column** as in the example. Save the weights and indices with your study. Different libraries can select different solutions with the same cost.

## Check your predictions

- Check the line strength first. If the reduced distribution is nearly dark in a line, a small error in the centered first moment allows a large shift of the centroid.
- A line can have the right strength and centroid but the wrong width. To include the second moment at birth, add a column `line*x**2`. To emphasize an observed velocity window, multiply the yield by the fraction of the broadened line landing inside that window.
- Include more than one radius, age and radiation field. Test inside and outside the range used to select the weights.
- Double the initial number of parcel histories and check both light and speed. Repeat with more selected speeds. The largest error of an individual line can increase between two group counts.
- Keep both young and old detached gas under observation. A stream that continually collects newly heated or highly ionized gas can emit very differently from an isolated parcel.
- Check the kinetic energy at **other** donor ratios. The one-sided bound for `compress` does not apply here. At every ratio the two donor totals and the total momentum still match.

For light from gas that has already evolved, [summarize each parent ion's temperatures and velocities](emission-moments.md) and evaluate new line rates later.

## How soon do the electrons appear?

A small amount of wind can heat neutral cloud gas rapidly. As it
ionizes, each new electron helps ionize the remaining atoms. The
temperature and the charge states of the metals can change long
before a bright line appears. Even when the light peaks after hundreds
of years, you may need to resolve the first few years of mixing.

Estimate the time to remove half the original H I. Let $x_0$ be the
initial fraction of ionized hydrogen, $n_H$ the density of hydrogen
nuclei and $n_{e,0}$ the electron density. Obtain the electron impact
coefficient $C$ and the photoionization rate $\Gamma$ at birth.
Assume constant $C$, $\Gamma$, $n_H$ and the number of electrons from
other species. Neglect recombination and charge exchange. For $C>0$,
put $z=n_{e,0}/n_H-x_0+\Gamma/(n_H C)$. Then

$$
\dot x=(1-x)n_H C(x+z),\qquad
t_{1/2}=\frac{\ln[1+(1+z)/(x_0+z)]}{n_H C(1+z)} .
$$

The result applies when there is initially some neutral H and at
least one way to produce ions. With photoionization alone, use
$t_{1/2}=\ln(2)/\Gamma$.

For a trial with $x_0=0.01$, $n_H=1$ cm⁻³, $n_{e,0}=0.012$ cm⁻³,
$C=3\times10^{-8}$ cm³/s and no light, the estimate is 4.7 yr.
Holding the electron density fixed would give 61 yr. Both estimates
can fail if ionization and line cooling exhaust the available heat.

Follow [one reacting parcel](parcel-cooling.md#follow-evolving-charge-states)
through this stage. Compare the light through each age with a stream
receiving fresh gas. Vary [the duration of each birth
interval](stripped-gas.md#keep-successive-generations-apart) separately
from the number of velocities. The estimated time above does not
change any rates or timestep in the solver.

## Why did a line move?

Suppose two winds use the same radial cells, cloud populations and
birth speeds. One follows gas of different ages separately. At the
same time in both winds, find the **mass-weighted** mean speed $u_i$
of the stripped gas in each combination $i$ of radius, parent and
birth speed. Find the fraction $p_i$ of the line power it emits.
The line centroid $v$ is

$$
v=\sum_i p_i u_i+s,
$$

where $s$ measures the preference of the line for faster or slower
gas *within* each group. Take the difference between the winds,
denoted by $\Delta$. A bar denotes the arithmetic mean of the two
values. Then

$$
\Delta v=\sum_i \bar u_i\,\Delta p_i
          +\sum_i\bar p_i\,\Delta u_i+\Delta s.
$$

The first term is a change in which groups emit. The second measures
their change in speed. For a group empty in one wind, use the other
wind's speed in both. This assigns the appearance or disappearance of
the group to the first term. Require nonzero total light in each wind.

In a test of the southern M82 lobe with three birth speeds and three
parent sizes, keeping successive 1 kyr groups apart shifts the intrinsic
O VI 1032 Å centroid by about $-510$ km/s at 10 kyr. The three terms
are $-502$, $+0.04$ and $-8$ km/s. Gas slower than 600 km/s emits
27 times as much light in the calculation with age groups. These are
axial speeds at 0.406–3.402 kpc. The trial omits thermal charge exchange.
To compare with a spectrum, include the relevant channels of emission,
[project the gas into the aperture](projections.md) and apply extinction.
