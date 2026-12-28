[Full steady layer](shear-layers.md) · [Thin front in a wind](thin-front.md) · [Implementation](../rincewind/_shear_limits.py)

# How much gas must be in a radiating interface?

Sometimes a layer would need more mass or space than a cloud and the wind around it can supply. You can rule out such a layer even if there are several steady solutions, or if the solution is difficult to compute. This test is symmetric in the sign of the relative velocity and allows shear heating to drive the gas above the wind temperature.

~~~python
from rincewind.shear import limits

b = limits([1., 4.], density=1., loss=2., cold=1., hot=4., slip=2.)
print(b.time, b.thin_time)  # 5, 25/12
print(b.volume, b.cloud_time, b.wind_time)  # 5/2, 5/3, 5/6
~~~

For constant density and loss, the lower bounds are exact. If a surface captures two units of mass per unit time, it needs **at least** five units of volume and $10/3$ units of resident cloud material. A small `thin_time` alone does not guarantee that such a front can exist.

## Screen a radiating wind

In the [example with two shock angles](shear-layers.md#use-the-gas-in-one-radial-cell), keep the same `wind`, `state`, `law`, `uptake`, `gas`, `phase` and indices `i`, `j`.

~~~python
from rincewind import radhydro as rh

cold, wind_mass, volume = 0., 0., 0.
for path in range(law.n_paths):
    G = float(uptake[path])   # g/s
    if G == 0.:
        continue
    b = rh.shear_limits(wind, state, i, stream=j, path=path, composition=None)
    cold += G * b.cloud_time
    wind_mass += G * b.wind_time
    volume += G * b.volume
    print("Minimum time / thin estimate", b.time / b.thin_time)
    print("Minimum error of the thin light fraction", b.light_error)

print("Cloud mass needed / available", cold / gas.M[j, i])
print("Wind mass needed / available", wind_mass / phase["mass"][i, 0])
print("Volume needed / available", volume / gas.volume[i])
~~~

Sum wind mass and volume over **all** streams before testing the available supply. Treat each cloud mass separately. The pressure, exponent and composition must match those of the layers being tested. The diagnostic uses cold gas composition by default. Use `composition=None` to take the abundance mixture for each encounter. It includes full slip heating, without early eddy heating or external radiation.

## What sets the lower limit on time?

Use the notation of the [steady layer](shear-layers.md#how-do-heat-and-shear-move). Let $e=(h-h_c)/A$, $k=K/A$, $d=1-k$ and $\eta=\tau/\tau_{\rm thin}$. Normalize the running integral $I$ of the weighted volumetric loss so $I(d)=1$. The equations of the layer give
$$
(e')^2 = \eta I(e)-4ke,\qquad e(Y)\le Y-kY^2.
$$
The prime denotes a derivative in the hot material fraction $Y$. The slope squared must stay nonnegative from $e=0$ to the wind enthalpy $d$. Thus $\eta\ge \max_{[0,d]}4ke/I$. Include the limit at $e=0$ and any extrema between table knots. Also $\eta\ge1$ when $k\le1/2$, by the hot-edge flux [identity](shear-layers.md#does-the-temperature-turn-over).

The first passage from 0 to $d$ can span at most one unit of $Y$. Let $B_i$ be a lower bound on $\int de/\sqrt I$ across interval $i$, and $a_i$ the minimum of $4ke/I$ there. With $B=\sum B_i$,
$$
1\ge \sum_i \frac{B_i}{\sqrt{\eta-a_i}}
  \ge \frac{B}{\sqrt{\eta-\sum_i B_i a_i/B}},
\qquad
\eta\ge B^2 + \frac{\sum_i B_i a_i}{B}.
$$
The middle inequality uses convexity. To bound $B_i$ use the larger of two estimates. One uses the mean $I$ in the interval and the other integrates using an overestimate of $I$ from its steepest slope. The greatest of all three time bounds gives $\eta_0$.

## From time to mass

The volume, cloud mass and wind mass elements per unit uptake contain the factors $g/\rho_h$, $\rho g/\rho_h$ and $\rho g/\rho_h$. Their remaining weights are $\tau G'(Y)$, with
$$
G(y)=\left(y-y^2/2,\ y-y^2+y^3/3,\ y^2/2-y^3/3\right).
$$

For a threshold $e_i\le d$, a length at least $b_i/\sqrt\eta$ in $Y$ lies below it before first passage, where $b_i=\sum_{j<i}B_j$. The **weighted** passage satisfies
$$
\eta G(b_i/\sqrt\eta) \ge \eta_0 G(b_i/\sqrt{\eta_0}),
$$
since $2G-yG'\ge0$ on $[0,1]$. The passage itself can be shorter than $b_i/\sqrt{\eta_0}$. At the hot end use the analogous bound with $B-b_i$ for volume and wind mass above the threshold.

The parabola $Y-kY^2$ guarantees more cool material outside the roots of $Y-kY^2=e_i$. A layer can only turn above $d$ where $\eta=4ke/I$. If $\eta_0$ is higher everywhere, estimate first passage from the hot end as well. Use a straight line below $(e')^2$ to bound the remaining distance to $Y=1$ from above. Skip this estimate wherever the straight line becomes negative.

Take the strongest lower bound at each threshold. Multiply by stepwise lower estimates of the three density factors, using cumulative minima from both ends of the table. This is valid even if the density changes direction. Within each interval density and $g$ are linear, and the minimum of their product lies at an endpoint.


## A check on the spectrum

Can the thin front account for the light radiated by any of these steady layers? Consider the first crossing of a given $e\le d$. The normalized total energy $H=e+kY^2$ is convex and has $H(0)=0$. At the crossing $H'\ge H/Y$. The energy flux toward the insulated wall equals the power radiated up to this crossing. As a fraction of the incident power it is at least
$$
H+(1-Y)H'\ge \frac eY+kY\ge
\begin{cases}
2\sqrt{ke} & e<k,\\
e+k & e\ge k.
\end{cases}
$$
A return below the threshold only adds light. The [thin prediction](thin-front.md) is $\sqrt{I(e)}$. `light_error` gives the largest positive shortfall below the bound at any sampled knot. For example, 0.3 means that at least 30% of the power would need to shift to cooler gas to realize a steady layer. The test does not constrain externally powered light.

**A failure rules out the specified steady layer at this rate. Passing leaves the question open.** Check the age, thickness, ionization and small-scale structure in each case. The estimates apply only to the positive loss and interpolated tables supplied. Refine the input near cooling minima and allow for rounding before deciding that a bound has been exceeded. [Test cases](../tests/test_shear.py) include nonmonotone density and multiple temperature profiles.
