[Cloud pressure and heating](layer-entropy.md) · [Minimum mass and volume](layer-inventory.md)

# Will the radiating surface fit on a cloud?

A calculation assuming a very thin layer can underestimate its depth by a factor of four even with uniform radiated power per volume. In an `EntropyDrive` wind we also calculate a **sufficient limit on the incoming mass per area** $j$. It accounts for every steady branch on the adopted pressure and loss table. Inspect `rh.driven_layer(...).checks["depth_bound"]` for the largest depth, in head radii, allowed by the independent table. Compare with `width_over_radius` for the resolved profile and `EntropyDrive.width` for the requested maximum.

## One surface

Use the [supported isobar](layer-entropy.md#using-one-surface) `p` of a cloud and wind. Suppose the radius of the cloud head is `radius`. Enforce a depth at most half this radius.

~~~python
from rincewind import layer_depth

radius = 1.
j_per_length = layer_depth.capacity(p.enthalpy, p.loss, 0., p.hot, slip, beta=.03)
j_limit = .5 * radius * j_per_length
~~~

With cgs inputs, `j_limit` is in g cm⁻² s⁻¹. Zero means that the table cannot certify a positive rate. A positive value gives **no guarantee of existence, stability or enough time and material** to form a layer. Test those [separately](forming-layer.md). In particular, compare the estimated isobar in a wind with a more finely resolved table evaluated at the actual densities and charge states.

## The time that sets the depth

Assume a plane at constant pressure with the same diffusivity $D=D_0(\rho_h/\rho)(1-Y)^2$ for momentum, total heat and material. The normalized speed $Y$ runs from 0 at the cloud to 1 at the wind. The [steady layer](shear-layers.md) has depth $\delta=j\tau/(2\rho_h)$ where $\tau$ is the front time. Write $b$ for the specific enthalpy above the cloud value, $w$ for slip and $A=b_h+w^2/2$ for the incident energy per gram. Set
$$
x=b/A,\quad k=w^2/(2A),\quad H=1-k,\qquad
I(x)=\int_0^{Ax}\mathcal L(b)\,db,\quad J(x)=I(x)/I(H).
$$
Here $\mathcal L$ is nonnegative radiated power per volume, linear between knots. Interpolate it in *total* enthalpy. The temperature can be nonmonotone in distance. The fraction $\beta$ of energy received by the cloud fixes the boundary enthalpy gradient. The first integral of the energy equation and the resulting depth are
$$
\left(\frac{dx}{dY}\right)^2=\eta J(x)+\beta^2-4kx,\quad
\eta=\frac{2\tau I(H)}{\rho_h A^2},\qquad
\delta=\frac{j\eta A^2}{4I(H)}.
$$

There are two possibilities.

* A trajectory turns around at a maximum $x_t\ge H$. Convexity of $x+kY^2$ implies $x\le Y-kY^2$ and hence $4kx_t\le1$. At the turn, $J(x_t)\ge1$ and the gradient vanishes. Thus $\eta\le1-\beta^2$. A prior turn below $H$ would prevent reaching the wind for a continuous, locally Lipschitz loss.
* The first rise takes the whole interval $0\le Y\le1$. Any $\eta$ large enough that the time to cross $0<x<H$ is strictly less than one is an upper bound.

## How fast can a rising trajectory cross?

Compare the gradient to that of $x=HY^2$. If $\eta>\sup(4x-\beta^2)/J(x)$, the crossing finishes too soon. Comparing with $x=\beta Y+(H-\beta)Y^2$ gives another upper bound, $4(1-\beta)\sup x/J(x)$.

A heated boundary can also cross a dark interval. At some $y<1$ with $2ky\le\beta$, the trajectory has already reached $d=y(\beta-ky)$. Repeat the second comparison starting there with slope $\beta-2ky$ and length $1-y$. This gives the bound
$$
\frac{4(1-\beta)}{(1-y)^2}\sup_{d<x\le H}\frac{x-d}{J(x)}.
$$
Omit rising solutions if the unforced trajectory reaches $H$ before the end. Use the best of the three bounds and allow at least $1-\beta^2$ for turns. Call the result $Q$.

On each thermal interval $[a,b]$, bound $J$ below by the shallower of its chord and the tangent at $a$. The resulting ratios of linear functions take their extrema at the ends. Across a bin containing $d$, the exact integral also satisfies
$J(x)\ge [J(b)-J(a)]\,(x-a)^2/(b-a)^2$. Hence $(x-d)/J(x)\le(b-a)^2/[4(d-a)(J(b)-J(a))]$ there. This can give a finite bound even if there is no cooling at the cold end of the bin.

## A tighter limit using one integration

Call the piecewise linear lower envelope $J_0$. Put $B=\sup(4kx-\beta^2)/J_0(x)$. For $\eta>B$ use $s=(\eta-B)^{-1/2}$. The time for a rising solution to reach the wind cannot exceed
$$
G(s)=\int_0^H \frac{s\,dx}
{\sqrt{J_0+(B J_0+\beta^2-4kx)s^2}} .
$$
Both terms in the denominator squared are nonnegative. As a function of $s$, the integrand is increasing and concave, so $G$ lies below any of its tangents. Pick a trial value $T>B$, with $s_0=(T-B)^{-1/2}$. Since the true passage takes one unit of $Y$,
$$
1\le G(s)\le G(s_0)+D(s/s_0-1),\quad D=s_0 G'(s_0).
$$
If $1-G(s_0)+D>0$ the upper bound on $\eta$ is
$$
B+(T-B)\left[\frac{D}{1-G(s_0)+D}\right]^2.
$$
Use the smaller of this bound and $Q$, allowing for turns as before. In each interval with endpoint speeds $u$ and $v$ at $T$, the contribution to $G$ is $2(b-a)/(u+v)$. Its derivative follows by differentiating the two square roots. The solver chooses $T$ near the thin estimate if the losses concentrate at the cold edge and closer to $Q$ otherwise. The choice affects how tight the bound is.

[Calculation](../rincewind/layer_depth.py) · [Tests](../tests/test_layer_depth.py)

The bound can be loose when much of the temperature interval radiates
very little. Near the minimum heat needed to cross such a gap, the
allowed uptake can be orders of magnitude below that of an individual
steady solution. Compare with `p.layers(slip, to_cloud=beta)` before
inferring a physical suppression of growth.
