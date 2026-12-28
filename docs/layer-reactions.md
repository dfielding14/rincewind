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
