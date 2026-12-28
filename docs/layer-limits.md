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

If the cloud absorbs 20% of the incident power, pass `to_cloud=0.2` to the same calculation. The time falls to 4 and the thin estimate to 2. The volume and both masses fall by 20% in this example. With temperature-dependent losses the change can be much larger.

Use the same heat fraction in `limits` and `layers`. Zero insulates the cloud. Any fraction between 0 and 1, excluding 1, is allowed. A nonzero flux can carry the layer across an initial interval with no cooling.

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

Sum wind mass and volume over **all** streams before testing the available supply. Treat each cloud mass separately. The pressure, exponent, heat fraction and composition must match those of the layers being tested. The diagnostic uses cold gas composition by default. Use `composition=None` to take the abundance mixture for each encounter. It includes full slip heating, without early eddy heating or external radiation.

## What sets the lower limit on time?

Use the notation of the [steady layer](shear-layers.md#how-do-heat-and-shear-move). Let $e=(h-h_c)/A$, $k=K/A$, $d=1-k$ and $\beta$ be the heat fraction. The returned `thin_time` is $\tau_{\rm thin}(\beta)=(1-\beta^2)\tau_{\rm thin}(0)$. In the derivation use **$\eta=\tau/\tau_{\rm thin}(0)$** for every heat fraction.

Normalize the running integral $I$ of the weighted volumetric loss so $I(d)=1$, and write $q=dI/de$. In wind mass fraction $Y$, the normalized total enthalpy $H=e+kY^2$ obeys $H''=\eta q(e)/2$, $H(0)=0$, $H'(0)=\beta$, $H(1)=1$. Its first integral, tangent at 0 and chord give
$$
(e')^2 = \beta^2 + \eta I(e)-4ke,\qquad
\beta Y-kY^2\le e(Y)\le Y-kY^2.
$$
Write $T=(4ke-\beta^2)_+/I$ and $E=(\beta^2-4ke)_+$, where the subscript denotes the positive part. The slope squared is $(\eta-T)I+E$. It must stay nonnegative up to the wind enthalpy $d$. Thus $\eta\ge\max_{[0,d]}T$. Include the limit at 0 and any extrema between knots. Also $\eta\ge1-\beta^2$ when $k\le1/2$ by the [wind-edge flux identity](shear-layers.md#what-if-the-surface-absorbs-some-heat).

If $I=0$ up to $e_g>0$, set $T=0$ there. The crossing takes exactly $y_g=2e_g/(\beta+\sqrt{\beta^2-4ke_g})$ in $Y$. The test raises an error if the slope vanishes in this gap or $y_g\ge1$. With no gap set $y_g=0$.

### First passage to the wind enthalpy

For any known positive lower bound $\eta_*$ on $\eta$, let $B_i$ bound $\int de/\sqrt{I+E/\eta_*}$ from below on interval $i$. Let $a_i$ be the minimum of $T$ there. Because $T E=0$, the squared slope is at most $(\eta-a_i)(I+E/\eta_*)$. Put $B=\sum_i B_i$ over the intervals **after the gap** up to $d$. The first passage must fit in $1-y_g$, even if the profile later passes above $d$ and returns.

$$
1-y_g\ge \sum_i \frac{B_i}{\sqrt{\eta-a_i}}
  \ge \frac{B}{\sqrt{\eta-\sum_i B_i a_i/B}},
\qquad
\eta\ge \left(\frac{B}{1-y_g}\right)^2 + \frac{\sum_i B_i a_i}{B}.
$$
The middle inequality uses convexity. For zero heat the calculation retains the original two estimates of $B_i$, using the mean $I$ and a linear overestimate of $I$ from its steepest slope.

### Two additional bounds with heat flowing into the cloud

For $\beta>0$, integrate $B_i$ exactly since $I+E/\eta_*$ is piecewise quadratic. This also bounds the first passage from **above**. If $a_i^+$ is the maximum of $T$ in an interval, the slope squared there is at least $(\eta_*-a_i^+)(I+E/\eta_*)$. Sum $B_i/\sqrt{\eta_*-a_i^+}$ from the cloud to knot $j$ to get an upper bound $U_j$ on the first crossing. Cap it at 1 and use 1 if the denominator vanishes.

After crossing a knot below $d$, the profile stays above it through any reversal above $d$. Thus at $Y>U_j$ the loss $q$ cannot exceed $Q_j$, its largest value from knot $j$ to the maximum allowed enthalpy. This decreasing sequence bounds both moments of the loss. Write $n$ for the wind knot and $\Delta Q_j=Q_{j-1}-Q_j\ge0$. Then
$$
\begin{aligned}
1-\beta &=\int_0^1(1-Y)H''\,dY
 \le \frac{\eta}{4}\left[Q_n+\sum_{j=1}^n\Delta Q_j U_j(2-U_j)\right],\\
m&=\int_0^1 YH''\,dY
 \le \frac{\eta}{4}\left[Q_n+\sum_{j=1}^n\Delta Q_j U_j^2\right]=\eta M .
\end{aligned}
$$
The first line bounds the time needed to emit the incident power left after conduction. In the second, $m=H'(1)-1$. Substituting in $\eta=1-\beta^2+2(1-2k)m+m^2$ gives
$$
\eta\ge \frac{1-\beta^2}{1+2(2k-1)_+M}.
$$
This last bound is useful when cooling is concentrated close to the cloud and shear causes a reversal. Start with $\eta_*\ge4(1-\beta)/\max q$ using the first line with all $U_j=1$. Repeat the estimates once if they improve the bound. Call the largest lower bound $\eta_0$. The stronger tests for nonzero heat can give a jump in the *bounds* at zero heat.

## From time to mass

The volume, cloud mass and wind mass elements per unit uptake contain the factors $g/\rho_h$, $\rho g/\rho_h$ and $\rho g/\rho_h$. Their remaining weights are $\tau G'(Y)$, with
$$
G(y)=\left(y-y^2/2,\ y-y^2+y^3/3,\ y^2/2-y^3/3\right).
$$

For a threshold $e_i\le d$, a length at least $b_i/\sqrt\eta$ in $Y$ lies below it before first passage, where $b_i=\sum_{j<i}B_j$. For any initial loss-free intervals use their known lengths in $Y$ times $\sqrt{\eta_0}$ as $B_j$. The **weighted** passage satisfies
$$
\eta G(b_i/\sqrt\eta) \ge \eta_0 G(b_i/\sqrt{\eta_0}),
$$
since $2G-yG'\ge0$ on $[0,1]$. The passage itself can be shorter than $b_i/\sqrt{\eta_0}$. At the hot end use the analogous bound with the sum of $B_j$ from $e_i$ to $d$ for volume and wind mass above the threshold.

The parabola $Y-kY^2$ guarantees cool material outside the roots of $Y-kY^2=e_i$. When heat flows into the cloud, the tangent gives warm material wherever $\beta Y-kY^2>e_i$, as does $Y>U_i$ for $e_i\le d$.

A layer can only turn above $d$ where $\eta=T(e)$. If $\eta_0$ is higher everywhere, estimate first passage from the hot end as well. Use a straight line below $(e')^2$ to bound the remaining distance to $Y=1$ from above. Skip this estimate wherever the straight line becomes negative. Use the shorter of the two upper estimates in each interval when both are available.

Take the strongest lower bound at each threshold. Multiply by stepwise lower estimates of the three density factors, using cumulative minima from both ends of the table. This is valid even if the density changes direction. Within each interval density and $g$ are linear, and the minimum of their product lies at an endpoint.


## A check on the spectrum

Consider the first crossing of $0<e\le d$. By convexity $H'\ge H/Y$. The energy flux $F$ toward the cloud includes the heat reaching its surface and the light emitted up to this crossing. In units of incident power,
$$
F=H+(1-Y)H'\ge \frac eY+kY\ge
\begin{cases}
2\sqrt{ke} & e<k,\\
e+k & e\ge k.
\end{cases}
$$
For $\beta>0$ also use $p=\sqrt{\beta^2+\eta_0 I(e)}$ and $v=\sqrt{p^2-4ke}$. The rising slope is at least $v$. This gives $F\ge e+kY(2-Y)+(1-Y)v$, a concave function of $Y$. It equals $p$ at $Y_*=2e/(p+v)$ and $e+k$ at 1. For $Y\le Y_*$ the earlier bound $e/Y+kY$ is at least $p$. Thus $F\ge\min(p,e+k)$.

The radiated fraction below the threshold is at least $F-\beta$. The [thin prediction](thin-front.md) is $\sqrt{\beta^2+(1-\beta^2)I(e)}-\beta$. `light_error` gives the largest positive shortfall of this prediction below the bound at the sampled knots. For example, 0.3 means that at least 30% of the **incident power** would need to shift to cooler gas. Divide by $1-\beta$ to express the shortfall as a fraction of the light. The test does not constrain externally powered light.

**A failure rules out the specified steady layer at this rate. Passing leaves the question open.** Check the age, thickness, ionization and small-scale structure in each case. The estimates assume nonnegative loss with positive integral up to the wind enthalpy. The insulated case also requires positive loss at the cold edge. Refine the input near cooling minima and allow for rounding before deciding that a bound has been exceeded. [Test cases](../tests/test_shear.py) include nonmonotone density and multiple temperature profiles.
