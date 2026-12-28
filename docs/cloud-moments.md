[Choose a model](models.md) · [Spatial spread of one cloud](cloud-spread.md) · [Head and tail growth](cloud-growth.md) · [Velocity bins](velocity-bins.md)

# Which material makes the fast wing of a line?

A cold cloud at rest acquires half its mass in gas moving at $1{,}000$ km/s. Momentum conservation gives a mean speed of $333$ km/s. Would a tracer unique to the original cloud have the same mean speed?

## Try a cloud made of many parcels

~~~python
from rincewind.cloud_moments import CloudEnsemble

# Start at rest. Label the original material and the incoming gas separately.
seed = CloudEnsemble.uniform(100., 0., labels=(1., 0.))  # solar masses, km/s
tail, loss = seed.capture(50., 1000., fraction=.15,
                          variance=.005, labels=(0., 1.))
for name, label in [("all", None), ("original", 0), ("captured", 1)]:
    mass, speed, width = tail.line(label)
    print(f"{name:9s} {mass:3.0f} {speed:6.1f} {width:6.1f}")
~~~

| Material | Mass ($M_\odot$) | Mean speed (km/s) | Dispersion (km/s) |
| --- | ---: | ---: | ---: |
| All | 150 | 333.3 | 166.9 |
| Original | 100 | 291.5 | 159.9 |
| Captured | 50 | 416.9 | 148.3 |

Some parcels acquired more gas than others. They move faster and contain proportionately less of the original material. Change `fraction` to zero and `variance` to zero. Every parcel now acquires the same amount per unit mass. Change the fraction to one. Wind and cloud gas now move independently and the lost kinetic energy vanishes.

This [Lagrangian calculation](../rincewind/cloud_moments.py) follows an ensemble through a sequence of prescribed encounters. It predicts moments without sampling individual parcels. In a spatial wind, a cell can receive clouds of many ages. Its present ratio of surviving mass to total mass does not specify its history. Use [selective capture](selective-capture.md) to evolve clouds with different gains in mass and velocity, or [independent streams](stripped-gas.md) to follow detached gas.

## What sets the spread?

Call the fraction of **new** mass in a single mixed parcel $X$. Weight the encounters by the new mass they contribute. Specify $a=\langle X\rangle$ and $b-a^2=\mathrm{Var}(X)$ under this weight. They are dimensionless. The fraction of new material in the whole cloud is fixed separately by the number of grams acquired.

Let $y$ contain the tracer mass fractions and velocity of a parcel. Its donor has values $h$ in the same units. Assume coherent donors, inelastic mixing and random sampling of the existing mass. A parcel gaining $dG$ starts with mass $(1-X)dG/X$ and ends with mass $dG/X$. Its difference $y-h$ shrinks by $1-X$. Accounting also for the increase in the total mass $M$ gives

$$
\frac{d\langle(y-h)^{\otimes j}\rangle}{d\ln M}
=-\lambda_j\langle(y-h)^{\otimes j}\rangle,\qquad
\lambda_j=\left\langle\frac{1-(1-X)^j}{X}\right\rangle_{\rm new}.
$$

Here $\otimes j$ forms all products of $j$ entries. The first three decay exponents are $1$, $2-a$ and $3-3a+b$. Multiply each moment about the donor by $(M_{\rm before}/M_{\rm after})^{\lambda_j}$ and recenter it at the new mean. The code uses central moments and exponential differences to keep small transfers accurate. Add one encounter at a time when the donor or the distribution changes. For a single nonzero $X$ the final, mass-weighted number of encounters is Poisson with mean $\ln(M_{\rm after}/M_{\rm before})/X$.

The incoming gas brings kinetic energy $Gv_h^2/2$. Capture dissipates
$$
 Q=\frac{M}{2}\left[1-\left(\frac{M}{M+G}\right)^{1-a}\right]
 \left[(u-v_h)^2+\sigma_u^2\right],
$$
where $u$ and $\sigma_u$ refer to the initial cold mass. The remaining kinetic energy includes relative motion. Avoid counting the same relative motion again in a pressure or radiation budget.

## Pressure and stirring

~~~python
pushed, hot_speed, drag_heat = tail.push(1000., .03, wind_mass=1000.)
mixed, stirring_heat = pushed.stir(.5)
print(mixed.line(0).velocity)
~~~

`push` supposes pressure acts on the original material, always label zero. A parcel with original fraction $C$ receives a speed increment proportional to $C$. Write $C'=C/\langle C\rangle$, $W=\langle C'^2\rangle$ and let $v$ now denote a parcel's speed. The component of wind slip along this pattern is $w=\langle C'(v_h-v)\rangle/W$. Use a force proportional to $w|w|$. The second argument of `push` is the force coefficient integrated in time, in units of mass per speed. The integration accounts for the changing slip and recoil of the wind. An absent head feels no drag. A head faster than the wind can lose momentum even if the mean cold gas lags the wind.

`stir` relaxes every parcel toward the common mean. The argument is the elapsed time in units of the mixing time. One possible estimate is $\int D/L^2\,dt$ using an eddy diffusivity $D$ and a chosen mixing length $L$. This assumes momentum and all tracers relax at the same rate. The returned heat is the lost relative kinetic energy. For material leaving in proportion to its presence, use `dataclasses.replace(cloud, mass=remaining_mass)`, with positive remaining mass. Such losses carry their share of label, momentum and kinetic energy.

## When is a tracer a line?

For weight proportional to mass times the concentration $c$ of a tracer, the centroid shift from the bulk is $\Delta u=\mathrm{Cov}(c,v)/\langle c\rangle$. The variance is
$$
\sigma_c^2=\sigma_u^2+\langle(c-\langle c\rangle)(v-u)^2\rangle/\langle c\rangle-\Delta u^2.
$$

Both the second and the **third** moments matter. The example could describe optically thin absorption if each tracer has fixed ion fraction and covers the source uniformly. It cannot distinguish thermal broadening from a change in ion fraction across a profile. Hα depends on temperature, density and ionization. Si II can saturate. Dust can disappear by sputtering. Use the [cloud radiation](radiating-clouds.md) and [projection](projections.md) models for those effects.

## How to falsify the model

In a steady wind with unlabeled incoming gas, an initially uniform cloud retains the exact relation $v=v_h-(v_h-u)C/\langle C\rangle$. Any residual at fixed composition requires additional physics or numerical mixing. A rounded upstream face, for example, experiences a nonuniform pressure impulse. A nearly pure cloud can then have a finite width even before it captures any gas.

The composition alone gives another test. Set $L_j=\ln\langle C^j\rangle/\ln\langle C\rangle$ when $0<\langle C\rangle<1$. Under random capture and uniform loss, starting from $C=1$ and omitting `stir`,
$$
A=2-L_2,\qquad B=3-3L_2+L_3,\qquad A^2\le B\le A.
$$
Here $A$ and $B$ are averages of $a$ and $b$ over the entire history, with weight $dG/M$. Violation of either inequality rejects random capture even if its rate and donor fractions can vary arbitrarily. Check the spatial resolution of the tracer, escape through the downstream boundary, and the temperature or entropy cut used to select the returning material.

## One physical estimate of the event sizes

Suppose incident hot mass samples $X$ uniformly and its residence time in the layer has an exponential distribution of mean $t_e$. Calculate the [cooling time](cloud-growth.md#which-cooling-time) $\tau(X)$ of a blend at each $X$ down to the temperature or entropy used to select cold gas. The fraction that can reach the cut before escaping is $\exp[-\tau(X)/t_e]$. Normalize this curve over $0<X<1$ to find the distribution **among successful captures**. Use it to calculate `fraction` and `variance`. The number of grams captured still needs a separate model.

An instructive special case is $\tau(X)=t_e (X/s)^2$. If $s\ll1$, extending the integrals to infinity gives $a=s/\sqrt{\pi}$ and $b=s^2/2$. The ratio $b/a^2=\pi/2$ is independent of $s$. Replacing the survival probability by a sharp cutoff at $s$ gives $b/a^2=4/3$. Neither probability law is established. Brief exposure to high pressure, patchy illumination or preferential return of dense material can change both the cooling time and its association with velocity.
