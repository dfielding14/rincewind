[Cloud growth and stirring](shear-drive.md) · [Steady pressure model](shear-pressure.md)

# How soon could a steady radiating surface form?

Numerical continuation can miss steady solutions. `rh.driven_limits`
puts a lower bound on the mass and volume required by **every** profile
of the driven equilibrium layer, even if its temperature turns over.
It needs neither a guess for the profile nor a boundary value solver.
Here we derive the test. The [example](shear-drive.md) applies it.

## A clock for the layer

Assume a plane surface, constant pressure $P$, negligible normal
inertia and the same diffusivity, proportional to $1/\rho$, for
heat, momentum and composition. The volumetric loss $\mathcal L$
is nonnegative. There is no external heating. Use the coordinate
$0\le y\le1$ from cloud to wind. With incident energy per mass $A$
and tangential slip $w$, write

$$
k=w^2/(2A),\quad d=1-k,\quad E(y)=y-ky^2,\quad
a=(h-h_c)/A,\quad x=a[1-g(y)(1-y)] .
$$

Here $a\ge0$ is total excess enthalpy and $x$ is its gas component.
The rest is in random motions. The user can specify any interval
in $[0,1]$ for $g(y)$. Let $\rho_0(x)$ include the constant
background pressure support. Set $t=\tau/(A\rho_h)$, where $\tau$
is the layer time and $\rho_h$ the wind density at this pressure.
The equations for density and total energy $H=a+ky^2$ are

$$
1/\rho=1/\rho_0(x)+A(a-x)/(2.5P),\quad
H''=t\mathcal L,\quad H(0)=0,\quad H'(0)=\beta,\quad H(1)=1 .
$$

The cloud receives a fraction $\beta$ of the power. Convexity gives
$a\le E$. Choose $0<p<d$ and denote the **last** crossing of $a=p$
by $s$. Suppose $l\le s\le u$. We bound the required inventories
in each such window and take the smallest results over windows
covering all possible $s$. The largest bounds from different
values of $p$ would also be safe.

## How fast can the energy rise?

Enclose the loss from above by a step function $Q(a)$. Write
$I(a)=2\int_0^a Q(b)\,db$. On the first ascent, multiply
$a''+2k\le tQ(a)$ by $2a'\ge0$ and integrate to get

$$
(a')^2\le B(a)=\beta^2-4ka+tI(a).
$$

An ascent from a subsequent minimum $m$ gives $B(a)-B(m)$.
The path has already risen through $m$, so $B(m)\ge0$. Even with
arbitrarily many turns, if $B$ ever fell below zero on the range
reached, there would be an interval where this piecewise linear
function set negative records. Both bounds would forbid any
ascent through that interval.

The incoming energy demands
$t\max Q\ge2(1-\beta)$. By convexity the slope of $H$ exceeds
or equals the secant slope from any earlier point. Thus at a new
maximum $a\le p$ we require $a'\ge a/u-ku$. At the first crossing
of $a>p$ after $s$ we require $a'\ge(a-p)/(1-l)-k(1-l)$.
In both cases $a'\ge\max(0,a-k)$ as well. Require $B$ to exceed
the square of the largest lower bound at each knot up to $d$.
Call the resulting lower bound on $t$ the initial estimate $t_0$.

Let $D(a)$ be the integral from 0 to $a$ of

$$
[\max(0,\beta^2-4kb)+t_0 I(b)]^{-1/2}\,db .
$$

Interpolate the quantity in brackets between knots, an overestimate at
its kink. The integral over each interval is twice its length divided
by the sum of the two endpoint speeds. For any $t\ge t_0$ the first
ascent through $a$ takes at least $D(a)\sqrt{t_0/t}$ in $y$.
Allow enough room for the whole ascent and for each side of $s$.
This gives

$$
F=\max(1,D(d),D(p)/u,[D(d)-D(p)]/(1-l)),\qquad t\ge t_1=t_0F^2 .
$$

## How much gas must fit?

Let $f$ be the fraction of wind material by origin at the cloud.
Write $z=f+(1-f)y$. Per unit input mass rate the volume,
resident cloud mass and captured wind mass are

$$
(V,C,W)=At\int_0^1(1-y)\,(1,\rho[1-z],\rho z)\,dy .
$$

A lower bound for $V$ is $At_1/2$. For each mass integral enclose
the density from below by a decreasing step function of $a$. Start
at its lowest value. Add each jump times the guaranteed weight of
the region below the corresponding threshold $b$.

1. Chords of $H$ meeting at $s$ give
   $a\le E-\min(L y,R[1-y])$.
   For $L$ use the smaller of $(E(v)-p)/v$ at the two endpoints
   $v=l,u$ since this ratio is concave. For $R$ use
   $(E(l)-p)/(1-l)$ since this ratio increases with $l$.
2. The first ascent contributes the interval from zero to
   $q=\min(1,D(b)/F)$ at $t_1$. At larger $t$ this interval
   can shrink by $\sqrt{t_1/t}$. But if $J$ is the cumulative
   integral of either mass weight, $J(q)/q^2$ decreases, so
   $tJ(q\sqrt{t_1/t})\ge t_1 J(q)$. Add the weight from the
   chord test only where $y>q$.


## How to enclose the density and light

On each interval of $a$ use $a\le E$ to bound $y$. For $a\le p$
also use $y\le u$. Together with the limits on $g$ this gives a range
of $x$ and of the random component $a-x$. Split at the knots of the
gas table. On each piece $1/\rho_0$ is convex and $\rho_0$ is linear,
so endpoints suffice for bounding the specific volume and density.

At reduced density $q\rho_0$, where $0\le q\le1$, an individual
quenched line at a table knot has loss

$$
L(q)=q^2\frac{b+cq}{1+mq+nq^2}\le
L(1)\left[1-\frac{1-q^2}{1+m+n}\right].
$$

All four coefficients are nonnegative. Bound $q$ from above using
the least possible $\rho_0$ and random component on each piece.
Add the line bounds to the other losses, which scale as $q^2$.
Linear interpolation then bounds the total loss on each piece.

## Limits of the test

All bounds apply to the tabulated equilibrium problem. They use
ordinary floating point arithmetic. Treat near equality as
inconclusive. Doubling `refine` subdivides both the enthalpy
intervals and the windows in $s$. Small bounds do not establish
that a layer exists. Even an admissible solution could be unstable.

[Implementation](../rincewind/_driven_limits.py) ·
[Uniform loss and a layer with slow starting cooling](../tests/test_shear_drive.py)
