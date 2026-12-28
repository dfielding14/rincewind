[Cloud mixtures](cloud-mixtures.md) · [Cooling paths](parcel-cooling.md) · [Calculation](../rincewind/cooling_bounds.py) · [Tests](../tests/test_cooling_bounds.py)

# How fast can a cloud radiate the energy of relative motion?

Sharing momentum between the wind and a cloud releases energy. Some of it may remain in unresolved motions. **Could the mixture cool faster if it turned those motions into heat gradually?** Use these bounds to check whether uncertainty about the timing matters. They leave the simulated wind unchanged.

## A two-point example

~~~python
from rincewind.cooling_bounds import cooling_times

q = cooling_times([1., 3.], [3., 1.], mixed=1., total=3., goal=2.25)
print(q.pulse, q.shear, q.isotropic, q.plateau)
~~~

The initial thermal enthalpy per gram is 1. The stored motions contribute 2 more units of enthalpy. Stop once the gas has radiated 0.75 units. At the imposed pressure, gas with thermal enthalpy $E$ loses $r(E)=4-E$ units per unit time.

|Result|Value|Meaning|
|---|---:|---|
|`pulse`|0.560|Time if all the motions thermalize immediately|
|`shear`|0.250|Shortest time if the motions exert no normal stress|
|`isotropic`|0.492|Lower bound if the motions supply isotropic pressure|
|`plateau`|1.000|Thermal enthalpy at which to hold the gas in the fastest shear history. The hold can have zero duration.|

Gas with less thermal energy has a higher loss rate here. Shear can release heat just fast enough to hold $E=1$ until the target is met. Pressure-supporting motions also reduce the density. In this example the maximum of $E r(E)$ at $E=2$ gives the fastest isotropic history. In general the isotropic bound may be unattainable.

## Use the local state of a radiating wind

After [setting up a wind with cloud mixtures](cloud-mixtures.md), select an active stream, radial cell and path.

~~~python
q = rh.capture_times(wind, s, cell=0, stream=0, path=0)
print("Pulse time in seconds", q.pulse)
print("Fastest shear return in seconds", q.shear)
print("Isotropic lower limit in seconds", q.isotropic)
~~~

The cloud's exchange law sets the final enthalpy. The trial nonthermal reserve includes the relative heat after any shock at the cloud surface and the diffuse eddy energy included in the cooling calculation. Shock heating itself is already thermal. The selected cloud layer, metal abundances, depletion and pressure enter the equilibrium cooling table. When fine-structure lines depend on density, we find their maximum loss coefficient over all lower pressures before computing the isotropic bound. This can weaken that bound.

These times apply to a **dark, isobaric parcel in collisional equilibrium on its return path**. Its donors may have evolving charges. The wind diagnostic requires per-ion tables and `capture_nei=0`. It cannot bound times along a path with changing ion populations, external heating, changing chemical composition or changing confining pressure.

For [CloudTail](cloud-growth.md), faster return increases capture and suppresses escape. If even the lower limit on time predicts net loss, earlier or later heating alone cannot make this cloud grow at this instant. The cloud can still grow later. An infinite time means a blocked descent. If the only quantity of interest is gas below a kinetic temperature threshold, the right stopping rule can differ from the one here.

## Derivation

Let $W=E+y$ be total specific enthalpy. $E$ includes thermal enthalpy and any stored ionization energy. $y\ge0$ is stored in unresolved motion. Initially $W=W_i$ and $E=E_i$. At return $W=W_f$ and $E\le W_f$. The total loss is $\Delta=W_i-W_f$.

### Shear without pressure support

At the instant of fastest radiation along any proposed cooling history, call the thermal energy $x$. To get there and meet the target, the gas must cross the interval from $b=\max(E_i,x)$ down to $a=\min(W_f,x)$. Without external work, only radiation can lower $E$. Crossing this interval costs at least $\int_a^b dE/r(E)$. The remaining energy cannot radiate any faster than $r(x)$.

The sharp shortest time is

$$
t_{\min}=\min_{\max(E_{\rm floor},E_i-\Delta)\le x\le W_i}
\left[\int_a^b\frac{dE}{r(E)}+\frac{\Delta-b+a}{r(x)}\right].
$$

Supply $b-E_i$ of heat instantly, cool to $x$, hold there while radiating $\Delta-b+a$, then cool to $a$. Any unused energy $W_f-a$ remains stored. The derivative of the expression in brackets is $-(\Delta-b+a)\,r'(x)/r(x)^2$. Thus it suffices to test the rate peaks and endpoints. With piecewise linear power the crossing times use the reciprocal logarithmic mean on each interval. The [lattice test](../tests/test_cooling_bounds.py) independently optimizes over all sequences of reheating, cooling and holding.

### Isotropic motions

For monatomic gas let $g=5/3$ and $\beta=(g-1)/g=2/5$. The kinetic energy per gram of unresolved motions is $y/g$. Define $\theta=P_{\rm thermal}/\rho$ and $V=P_{\rm total}/\rho=\theta+\beta y$. The function $\theta(E)$ must obey $0\le d\theta/dE\le\beta$. Without binding energy use $\theta=\beta E$. In the low-density limit the power per gram scales as $\rho$. At the same total pressure,

$$
-\dot W=r(E)\theta/V,\qquad \dot y=-(g-1)y\,\dot V/V - D,\qquad D\ge0.
$$

Compression can remove thermal energy without radiating it. But both the full cooling speed and the thermal descent speed are bounded by $r(E)$. Eliminating $\dot V$ gives

$$
-\dot E\le r(E) \frac{\theta}{V}
\frac{\theta+(g-1)y}{\theta+(g-1)y(1-\theta')}\le r(E).
$$

Apply the same test after transforming energies to $H(E)=\int_{E_{\rm floor}}^E \theta(u)\,du$. Since $\theta(W)\le V$, both $-\dot H(W)$ and $-\dot H(E)$ are bounded above by $A(E)=\theta(E) r(E)$. The time integral over a thermal interval remains $\int dE/r(E)$. Substitute $H$ for each energy in the spare-loss term and the admissibility test, and use $A(x)$ for the plateau power. The maximum of the two lower bounds, in $E$ and in $H$, is the reported isotropic result.

To see why the crossing and spare terms can be added, take $x$ at the largest $A$ visited. During any small time interval the sum of the two costs

$$
\frac{-dH(W)}{A(x)}+
[-dH(E)]_+\left[\frac{1}{A(E)}-\frac{1}{A(x)}\right]
$$

is at most the elapsed time. Integrating the second term over the compulsory descent suffices. If that descent exceeds the total loss in $H$, crossing just the first part equal to this loss already costs at least the minimum above. At knots with vanishing power use one-sided limits. Both $r$ and $\theta$ are interpolated linearly in energy, so the maxima of their product can lie inside intervals.
