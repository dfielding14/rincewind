[Steady layers](shear-layers.md) · [Radiating wind](radiating-clouds.md) · [Tests](../tests/test_layer_reactions.py)

# Can a cloud supply the ions that produce a line?

Consider a wind depositing a trace element into a cloud. Some ions recombine in the turbulent layer between them. If the cloud supplies ions too, the line can count more recombinations than there are ions in the incident wind. `shear.react` tells you how much of each state the cloud gains or loses. It also works for other transitions that conserve a total, such as moving one refractory element between grain sizes and the gas.

This is a diagnostic on an existing temperature profile. It holds the rates, the flow, the temperature and the light from the original calculation fixed. The resolved [wind chemistry](radhydro.md) and [cooling of reacting parcels](parcel-cooling.md) are separate calculations.

## Try two charge states

~~~python
import numpy as np
from rincewind import shear

front, = shear.layers([1., 4.], density=1., loss=2., cold=1., hot=4.,
                      slip=2., refine=4)
# The high state can recombine. There is no ionization in this example.
rates = [[0., 0.], [49./front.time, 0.]]
for r in (0., 5., np.inf):
    q = shear.react(front, wind=[.1, .9], cloud=[.95, .05],
                    rates=rates, recycling=r)
    print(r, q.delivered[1], q.transfers[1, 0])
~~~

| Cloud supply per gram of wind | High ions delivered | Recombinations |
|---|---:|---:|
| 0 | 0.002 | 0.898 |
| 5 | −0.119 | 1.019 |
| Fixed cloud composition | −0.289 | 1.189 |

The incoming wind carries 0.9 high ions per unit mass. With a supply of 5, the cloud contributes 0.119 of its 0.25 high ions. Holding the surface at 5% high ions throughout the exchange would require at least $0.289/0.05=5.78$ grams of fresh material per gram of wind. That is a lower bound obtained by assuming complete depletion of the high ions.

## Supply your own reactions

Give `wind` and `cloud` amounts per gram in the same units. Their totals can differ. Give `rates[k, i, j]` in inverse time from state `i` to state `j` at `front.fraction[k]`. Leave the diagonal zero. For example, on an atomic profile, use `front.temperature` and density `front.mass / front.volume` to estimate the electron density and the transition rates. For grains, use the mass of one element in each size range and include a receiving gas state.

`q.abundance[k]` is the local composition per gram. `q.surface` gives the composition at the cloud. `q.transfers[i, j]` gives the amount processed from `i` to `j` per gram of uptake. For a line with power `eps` per ion, the energy radiated by state `i` per gram captured is `front.mass @ (eps * q.abundance[:, i])` if amounts are numbers per gram.

Check the net gain of each state and repeat at twice the resolution.

~~~python
wind = np.array([.1, .9])
np.testing.assert_allclose(q.delivered, wind + q.transfers.sum(0) - q.transfers.sum(1))
~~~

Closure of this identity alone says nothing about convergence. Rapid reactions in a nearly isothermal zone can lie between temperature samples. Set `refine=1, 2, 4, ...` in `shear.layers` or `rh.shear_layers` to sample more densely throughout the layer and near both boundaries.

## Follow the flux into the cloud

Use $y$ from zero at the surface to one in the wind. A row vector $X$ of abundances has inward flux per unit wind uptake $F=X+(1-y)X'$. Form a matrix $R$ from the input rates by subtracting each row sum on the diagonal. Divide the mass in a small interval by the steady wind uptake rate to get a time $m(y)\,dy$. The equation
$$
F'=(1-y)X''=-m X R
$$
says that each reaction adds to the flow of its products toward the cloud.

The wind fixes $X(1)=X_h$. Feed $r$ grams of cloud material at $X_c$ per gram of wind captured. Let $1+r$ grams at the surface composition $X(0)$ join the cloud. The cold boundary obeys
$$
F(0)=(1+r)X(0)-rX_c,\qquad X'(0)=r[X(0)-X_c].
$$
This makes $F_i(0)\ge-rX_{c,i}$ for every state. At $r=0$ the wind can deposit ions in the cloud and the cloud supplies none. At infinite $r$ the surface stays at $X_c$.

The obstacle still receives the shear impulse. With finite recycling, the gas at the surface already contains a fraction $1/(1+r)$ of wind. A passive tracer of wind origin has abundance $(1+ry)/(1+r)$. The original coordinate $y$ tracks material from the wind edge since last contact with the surface.

## How we solve the equations

At a node reactions increase the inward flux by `front.mass[k]` times $X_kR_k$. Between nodes the flux is constant and the abundance varies linearly. The [solver](../rincewind/_shear_react.py) writes the flux as $b+XA$. At the wind $b=X_h$ and $A=0$. Crossing a node adds `front.mass[k]` times $R_k$ to $A$.

Going from $y_i$ to $y_{i-1}$, put $f=(y_i-y_{i-1})/(1-y_{i-1})$. Then
$$
M=(I-fA)^{-1},\qquad b_{\rm new}=bM,\qquad A_{\rm new}=(1-f)AM.
$$
The entries of $M$ are nonnegative and its rows sum to one. Solve the surface balance for $X(0)$ and walk back to the wind. The resulting abundances are nonnegative. Their sum equals the linear interpolation between the totals in $X(0)$ and $X_h$.

**Two states with the same total abundance in each donor have a simple limit.** At the surface let $k=1-\operatorname{tr}(A)$. The entire solution at finite $r$ is a fraction $r/(r+k)$ of the fixed-surface solution plus $k/(r+k)$ of the free solution. This follows because differences have zero sum and hence are eigenvectors of $A$ with eigenvalue $\operatorname{tr}(A)$. Every integrated line with prescribed emissivity is bounded by these two solutions.

**Check the heat supply.** Each charge delivered carries stored ionization energy. Changing the electron count or the returned grain mass can also change the temperature, density and pressure. If these effects or the line energy are important to the flow, solve the reacting energy and transport equations together. The fixed-profile diagnostic alone cannot predict the luminosity of that flow.

## Can the same gas motions carry all the ions?

If turbulent motion supplies the diffusive flux, each ion must be correlated with the velocity normal to the surface. The *same* velocity transports all the elements. Check the required rms fluctuation against the local normal rms assumed in the pressure model.

~~~python
from rincewind import charge_transport as transport, shear

front, = shear.layers([1., 4.], 1., 2., cold=1., hot=4., slip=2., refine=4)
origin = shear.react(front, [1., 0.], [0., 1.], 0., recycling=5.)
ion = shear.react(front, [.1, .9], [.95, .05],
                  [[0., 0.], [49./front.time, 0.]], recycling=5.)
y, required = transport.layer_rms(front.fraction, [origin.abundance, ion.abundance],
                                  speed=.2)
print(y[required.argmax()], required.max())
~~~

Here the density is uniform. In a compressible layer give the inward mass flux per area divided by the density in each interval as the speed. For wind and cloud origin alone the required rms is $v_n\sqrt{(1-Y)/Y}$, where $Y=(1+5y)/6$ in the example. Adding a set of charge states can increase the requirement.

Each element must have a constant positive total along the layer. Different elements can have different totals and use different units. If an element's abundance varies, append the difference between its maximum possible abundance and its local total as an extra state. The result then gives a necessary bound. Additional physical relations between local abundances, temperature and wind origin can raise the requirement further.

Midpoints avoid dividing by a vanishing ion fraction at an endpoint. An absent ion with zero flux costs nothing. A fraction rising linearly out of zero at an interior point has an unbounded local velocity requirement there. Refine the grid around rapid changes and check the surface flux separately. The diagnostic uses only the intervals between the supplied samples.

### The minimum variance

For each element let $p_i$ denote its fractions, with $\sum_i p_i=1$. Its required covariances with the inward velocity fluctuation $V$ are $m_i=v_n(1-y)p_i'$. Draw an ionic label according to the charge fractions of each gas parcel. Then the mean of $V$ conditional on label $i$ is $m_i/p_i$. For one element the least possible variance is $\sum_i m_i^2/p_i$. For several elements the largest individual variance is a lower bound and their sum is sufficient. Both estimates can be loose.

For an exact test from specified covariances, call

~~~python
p = [.1, .9]
print(transport.minimum_variance([(p, [.13, -.13]), (p, [-.13, .13])]))
~~~

The answer is 0.338. The rare labels require opposite motions. A velocity of $+1.3$ in 10% of the gas, $-1.3$ in another 10%, and zero elsewhere realizes both fluxes. Either element alone would need variance only 0.188. The function **velocity_law** returns the probabilities and velocities achieving the minimum.

To see why the test works, write $(x)_+=\max(x,0)$. For each threshold $t$, conditioning on the labels of element $Z$ gives

$$
\mathbb E[(V-t)_+]\ \ge\ C_Z(t)=\sum_i(m_i-tp_i)_+ .
$$

The maximum of the $C_Z$ is convex, equals $-t$ for sufficiently negative $t$ and vanishes for sufficiently positive $t$. Its slope jumps give probabilities for a velocity law with mean zero. It has the smallest possible variance since $V^2=2\int_0^\infty[(V-t)_++(-V-t)_+]\,dt$.

This common law can realize the specified marginals. To verify existence, assign each velocity to labels with arbitrary probabilities. The achievable label probabilities and first moments form a convex polytope. The largest value of any linear test on them is $\mathbb E[\max_i(a_i+b_i V)]$. This dominates $\sum_i(a_i p_i+b_i m_i)$ since the maximum of affine functions is affine plus a nonnegative combination of $(V-t)_+$. Thus no linear test separates the requested moments from the polytope. Assign labels for each element independently *conditional on* the common velocity.

The bound concerns simultaneous local fluxes. Labels may change by reactions along any trajectory. The construction leaves spatial coherence, pressure, energy dissipation and reaction kinetics to be checked separately. Molecular diffusion and ion drift can carry flux without requiring this bulk velocity.

[Velocity calculation](../rincewind/charge_transport.py) · [Independent coupling tests](../tests/test_charge_transport.py)

### Could stronger stirring solve the problem?

At total normal pressure $P$, stirring reduces the density.
Write $\theta=P_{\rm gas}/\rho$ and let $R$ be the required rms from
`layer_rms` with unit inward speed. For a mass flux $j$, the layer
needs $\sigma_n\ge Rj/\rho$. Since
$\rho=P/(\theta+\sigma_n^2)$, even unlimited stirring gives

$$
j\le\frac{P}{2R\sqrt{\theta}}.
$$

The maximum occurs at $\sigma_n^2=\theta$. Larger variance
reduces the allowed flux. This result holds at **fixed temperature,
composition, ionic gradients and total pressure**. Take the smallest
local limit along the profile.

~~~python
from rincewind import charge_transport as transport

y = [.4, .6]
charge = [[.7, .3], [.3, .7]]  # one element with two charges
mid, R = transport.layer_rms(y, [charge], speed=1.)
print(R, transport.flux_limit(pressure=2., theta=4., demand=R))
~~~

In consistent units the required rms speed is twice the mean and
the mass flux per area cannot exceed 0.25. As in the
[steady shear layer](shear-pressure.md), $P$ excludes the momentum
of the mean normal flow. If instead the known quantity is the full
momentum flux $P+j^2/\rho$, replace $P$ by that flux and $R$ by
$\sqrt{1+R^2}$ in the pressure-only bound.

If the gas only has random specific enthalpy $Q$, supply
`random_enthalpy=Q`, the remaining tangential `slip=abs(w)*(1.-mid)`
and a maximum velocity `correlation` $\alpha$. Allow **unequal**
directional variances. Kinetic energy plus normal pressure work
gives $2Q\ge3\sigma_n^2+\sigma_t^2$. Grant all the transverse energy
to the direction of the slip. Set $x=\sigma_n^2/\theta$,
$b=2Q/\theta$ and $u=|w|(1-y)/(\alpha\sqrt\theta)$. The ion and
stress limits together give

$$
\frac{j\sqrt\theta}{P}\le\frac{\sqrt{x}}{1+x}
\min\left(\frac1R,\frac{\sqrt{b-3x}}{u}\right),\qquad
0\le x\le b/3.
$$

The first expression peaks at $x=1$, the second at $b/(6+b)$.
Their intersection is at $(b-u^2/R^2)/3$. Clip the intersection to
the interval $[b/(6+b),1]$ to find the maximum. Omit a limit when
its denominator is zero. `flux_limit` does this calculation at every
point. This is a necessary test. A flow that changes its pressure
or charge state in response to the motion needs a new profile.
