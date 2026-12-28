[Supported cooling layer](layer-entropy.md) · [Depth bound](layer-depth.md) · [Windward shocks](windward-cloud.md)

# Can the wind supply all its radiating layers?

A thin, compressed surface can contain a lot of mass. If several clouds draw on the same wind, their steady radiating layers together could require more material than exists locally. Try `rh.EntropyDrive(inventory=True)` in the [supported layer example](layer-entropy.md#use-in-a-wind). This option is off by default. Use it independently of the [cloud shape](cloud-growth.md#how-much-of-a-stretched-tail-can-the-cloud-fill).

At a given uptake the wind calculates **upper bounds** on the mass from each donor and the volume of the entire steady layer. It reduces uptake as needed to satisfy two conditions.

1. Within each cloud stream, the patches can together use at most `exchange_depth` times the stream mass. This is the participating skin, or the whole cloud when `exchange_depth=1`.
2. Within each shell, the streams can together use at most the diffuse mass and the volume open to the wind. With [displacement](displacement.md), the open volume excludes the clouds. Charging the whole layer to that volume is conservative.

Both reductions multiply all patch rates on a stream by the same factor. Uptake through a shocked face still pays its share of the pressure impulse. The same uptake supplies the energy for stirring and emission. Stripping keeps its original law. The timestep still limits transfers by the remaining donor masses. Use `CloudTail` or `StirredTail` with `thin_front=1.`. The [parcel supply prescriptions](cloud-growth.md) and custom laws evaluated independently for each size are incompatible with this budget.

## Check a wind

For a state of a wind with the option enabled, compare the proposed and accepted rates.

~~~python
from rincewind import radhydro as rh

cfg = wind.options.medium.clouds
s, rates = rh.cloud_rates(wind, state)
free = s._replace(layer_demand=None)
proposed = cfg.law(free, cfg, None).grow
print(proposed.sum(), rates.grow.sum())  # g/s

uptake = rates.grow * cfg.law.shares(s)
used = uptake[..., None] * s.layer_demand
if cfg.law.n_paths > 1:
    used = used.sum(0)                   # sum angular patches
print(used[..., 0].max())                # largest participating cloud fraction
print(used[..., 1:].sum(0).max(axis=0))  # largest wind and open volume fractions
~~~

Each printed fraction should be at most one within roundoff. `proposed` still excludes any path outside the tabulated range. In `rh.windward_bounds`, the hypothetical ambient and maximum rates omit the joint inventory restriction because changing the face can redistribute demand. The [two-shell test](../tests/test_layer_budget.py) checks the shares, heat and conservation with a long wake.

This test assumes locally steady plane layers with constant pressure, equal diffusivities proportional to inverse density and nonnegative radiative loss. It checks instantaneous capacity. There is no new reservoir of mass or energy. It cannot establish that a layer forms in the available time, that the cloud has enough energy, or that the pressure holds along its wake. Material can still be scarce on an individual patch. Check the [lower bounds](layer-inventory.md), resolve individual profiles with `rh.driven_layer` and test the [formation time](forming-layer.md). A calculation with a refined pressure or loss curve can give different bounds.

## How to bound both donor masses

Use the [depth calculation](layer-depth.md) on the same pressure curve. Let $G$ be the uptake in g/s and $C$ the capacity in g/cm³/s. The layer occupies at most $G/C$ cm³. From cloud to wind the normalized shear coordinate $y$ runs from zero to one. A fraction $2(1-y)\,dy$ of the volume lies in $dy$. The mass fraction of incoming gas is $m+(1-m)y$, where $m$ is the donor mixture's wind fraction at the cloud edge.

Suppose $\bar\rho(y)$ bounds the density everywhere. Then the required masses are at most $G t_c$ from the cloud and $G t_h$ from the wind, where

$$
\begin{split}
 t_c &= \frac1C\int_0^1 2(1-m)(1-y)^2\bar\rho(y)\,dy,\\
 t_h &= \frac1C\int_0^1 2(1-y)[m+(1-m)y]\bar\rho(y)\,dy .
\end{split}
$$

Using the maximum density everywhere can overestimate the masses by orders of magnitude. Instead, find how far toward the wind each high-density part of the table could extend.

Let $h_c$ and $h_h$ be the two edge enthalpies, $w$ the slip, $A=h_h-h_c+w^2/2$ and $k=w^2/(2A)$. The excess enthalpy $x=(h-h_c)/A$ runs from zero to $H=1-k$ and may overshoot. We require $x\ge0$. Convexity of $x+ky^2$ gives $x\le y-ky^2$. For $k>1/2$ the table must extend up to $h_c+A/(4k)$. An unsupported table gets zero uptake.

As in the depth calculation, let $J(x)$ be the integral of the volumetric loss from zero to $x$, normalized to $J(H)=1$. The squared gradient is

$$
 D(x) = [x'(y)]^2 = \eta J(x) + \beta^2-4kx ,
$$

where $\beta$ is the fraction of incident power reaching the cloud. The depth calculation gives an upper bound on $\eta$. Convexity at the wind gives $x'(1)+2k\ge1$. Substitution in $D(H)$ gives a lower bound

$$ \eta \ge \max\left(0,\,4kH-\beta^2+\max(1-2k,0)^2\right). $$

For each knot $x_i$ between zero and $H$, bound the largest $y$ where $x(y)<x_i$.

- From the wind edge use the upper bound on $\eta$. A bin of width $\Delta x$ takes at least $\Delta x/\sqrt{\langle D\rangle}$ to cross in $y$, by convexity of $1/\sqrt D$. Subtract the sum to $H$ from one. This allows for repeated crossings.
- From the cloud edge use the lower bound on $\eta$. With loss linear in enthalpy, $D$ is quadratic in each bin. Bound it below by its chord when concave and by its two end tangents when convex. A linear segment with nonnegative end values $d_1,d_2$ takes at most $2\Delta x/(\sqrt{d_1}+\sqrt{d_2})$. Sum from zero. If a denominator vanishes or the lower bound goes negative, discard this estimate from there on.

The second estimate assumes one crossing on the way up. A turning point inside $(0,H)$ would also halt the first ascent. A return through the cold edge would give negative $x$ if $\beta>0$. For an insulated cloud ($\beta=0$), the profile could reach a peak $X\ge H$, revisit zero and rise to $H$ again. Since $D(X)=0$ and $J$ cannot decrease, $D(x)\le4k(X-x)$. For $k>0$ the three crossings take at least

$$
\frac{3\sqrt X-\sqrt{X-H}}{\sqrt k} \ge \sqrt{8H/k}
$$

in $y$. The minimum occurs at $X=9H/8$. Thus a return needs $k\ge8/9$. With zero slip the enthalpy is convex and cannot return. Use only the first estimate when a return is possible.

Call the tighter estimate $y_i$. Take the maximum density at and above $H$ as a base. For each density drop from $x_{i-1}$ to $x_i$ add that drop for $0\le y\le y_i$. Ignoring rises overestimates the density on irregular tables. With density linear in enthalpy, this staircase bounds every allowed profile. The code integrates both polynomials in $y$ exactly against the staircase.

The standalone [inventory function](../rincewind/layer_depth.py) returns $C,t_c,t_h$. When $C=0$ there is no certified rate and both returned times are placeholders. For a quick check, set density to a constant $\rho$. With $m=0$ the estimated masses are then $2G\rho/(3C)$ and $G\rho/(3C)$.

## How much energy can those layers hold?

At constant pressure $P_i$ the thermal and isotropic turbulent energy in a patch of volume $V_i$ is $U_i=3P_iV_i/2$. If all the patches have the same pressure as the wind, the open-volume restriction also bounds their combined energy by the wind energy in those two forms.

Suppose both donors have the same specific internal energy locally. The resident mass fraction at $y$ is $(1-m_i)(1-y)$. Integrating against $2(1-y)\,dy$ gives the **resident share of $U_i$** as $2(1-m_i)/3$. The wind share is $(1+2m_i)/3$. Use $V_i\le G_i/C_i$ above to check how much energy these shares could require.

For a [capsule](cloud-growth.md#how-much-of-a-stretched-tail-can-the-cloud-fill) with retained fraction $Z$, let $\epsilon$ be the maximum layer depth in head radii. At pressure balance without shocks the resident share divided by the whole cloud's thermal and turbulent energy is at most $2\epsilon(2+Z)/3$. Thus **half a head radius is sufficient** to keep this ratio below or equal to one.

For a cloud at uniform pressure $P_c$, let $P_0$ be the unshocked layer pressure and $\Delta P_n$ the maximum pressure rise at normal incidence. If each wind ray hits the shocked face only once, the ratio is bounded above by

$$
\frac{2\epsilon}{3}\,
\frac{(2+Z)P_0+(3Z/4)\Delta P_n}{P_c}.
$$

The two terms follow from the area of the capsule and the [pressure integrated over its projected face](windward-cloud.md#pressure-and-heat). A bound above one is inconclusive. Even a resolved excess could draw energy from the wind through heating or pressure work. The ratio attributes energy to gas currently in the layer. It cannot tell which donor supplied that energy. For a layered cloud check the energy in the participating skin separately. The [resolved energy diagnostic](shear-drive.md#can-the-layer-already-be-in-the-cloud) includes chemical binding and shear.

## Can a shorter layer carry the same momentum?

In [an initially cold layer](forming-layer.md), the wind can lose much of its tangential speed at the entrance. Let $b$ be the tangential speed relative to the cloud just inside the entrance divided by the nonzero incident slip. With constant supply $G$ and a steady momentum current, the volume up to $b$ is

$$
V=(2b-b^2)\,\frac{G\tau}{2\rho_h}.
$$

Here $\tau$ is the mixing time passed as `time` and $\rho_h$ is the density at the hot end of the patch’s reference pressure curve. Integrate $2(1-y)\,dy$ only as far as $b$. For $b=0.04$ the layer carries the full momentum current in just 7.84% of the nominal volume. A region flowing at the full wind speed beyond the shearing gas would add to this volume.

Assume the two materials share the same local specific energy. If the wind label is also steady, the resident share of stored thermal and isotropic turbulent energy at constant pressure becomes

$$
\frac{2(1-m)}{3}\,\frac{3-3b+b^2}{2-b}.
$$

For small $b$ this approaches $1-m$. During assembly use the measured label instead. For a single output `q` of `rh.forming_layer`, calculate

~~~python
volume = q.mass / q.density
resident_share = (1 - q.origin) @ volume / volume.sum()
~~~

A nearly constant luminosity or delivery rate can coexist with a growing volume. Track all three. Try `entry=0.99` to send 1% of the kinetic energy released at the entrance outside the slab. Its effect on the volume can be much larger than its effect on the light. This test keeps the incoming impulse fixed.
