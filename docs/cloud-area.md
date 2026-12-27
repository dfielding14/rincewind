[Mixed parcels](interface-law.md) · [Cloud populations](cloud-bins.md) · [Local kernel](cloud-api.md#use-local-exchange-on-another-grid)

# Can a cloud gain area without breaking up?

A stretched tail can expose much more gas to hot–cold mixing than a sphere of the same mass. In [three-dimensional turbulent winds](https://arxiv.org/pdf/2510.03552v1#page=8), faster relative growth correlates with increasing surface area. [Nikolis & Gronke](https://arxiv.org/pdf/2404.19380#page=3) evolved a tail length in a wind model. Here we track an effective mixing area alongside cloud count, mass and momentum. The area enhancement affects **both** gross mass rates. The projected area for drag, encounters and absorption remains spherical.

Use `law=MixingParcel(stretch=1.), f_mix=1., f_cool=1.` in `Clouds`. This is a **proposed closure**, with a coefficient tested against the simulations below. The default `stretch=0.` evolves no surface inventory. The [three-bin example](cloud-bins.md#launch-one-mass-into-three-bins) combines stretching with breakup and mergers.

## What the solver carries

Let $A_s=4\pi N R^2$ be the spherical area for $N$ clouds of individual mass $m$, pressure-confined density $\rho_c$ and radius $R$. Define the excess $x\ge 0$ by $A=(1+x)A_s$. The additive quantity carried by the clouds is

$$
B=(1+x)N m^{2/3}, \qquad A=(36\pi)^{1/3}\rho_c^{-2/3}B .
$$

Isotropic compression of a cloud at fixed mass changes its area without changing $x$. Freshly injected clouds have $x=0$. To recover area from the example, use the confining pressure and the cloud temperature in each cell. The example has uniform $T_c$ and thermal confinement.

~~~python
from rincewind.clouds import sphere_measure

C = run["cold_classes"][-1]
B = run["cloud_surface"][-1]
rho_cloud = run["q"][-1, :, 2]/model.temperature
weight = rho_cloud**(-2/3)
print("Total area relative to spheres", (B*weight).sum()/(sphere_measure(C)*weight).sum())
~~~

This ratio is about 1.22. Individual bins need not have the same enhancement.

## Stretching, dilution and erosion

Write $G=(1+x)G_s$ and $L=(1+x)L_s$ for gross condensation and loss, using the [mixed-parcel sphere rates](interface-law.md#which-gas-changes-phase). Let $M=Nm$, $w=v_h-v_c$, $\sigma$ be the ambient 3D turbulent speed and $\ell$ its driving length. The cold and mixed sound speeds are $c_c=\sqrt{\gamma T_c}$ and $c_m=\sqrt{\gamma\sqrt{T_h T_c}}$, with $T=P_{\rm thermal}/\rho$ in velocity-squared units. Set

$$
\sigma_R=\sigma\min(1,R/\ell)^{1/3},\qquad
u=\min\!\left[\sqrt{w^2+\sigma_R^2},\sqrt{c_c^2+\min(\sigma,c_m)^2}\right].
$$

Without a driving length take $\sigma_R=\sigma$. The speed $u$ is bounded by relative motion on the cloud scale and by the estimated deformation speed of the cooler material. The exponent $1/3$ assumes an inertial range. The choice of the two bounds is phenomenological. With $\beta=\texttt{stretch}$ the model is

$$
\frac{dx}{dt}=\beta\frac{u}{R}\frac{G}{G+L}
                 - x\,\frac{G/3+L}{M}.
$$

No mass transfer gives zero change. Pure condensation at fixed cloud density and count gives $d(Rx)/dt=\beta u$. The relative excess is diluted as the sphere grows. Pure stripping reduces $x$ in proportion to the surviving mass. When both operate, the fraction $G/(G+L)$ suppresses stretching in an eroding cloud. This fraction is distinct from the cooling probability of an individual parcel.

At fixed local properties, the source $S=\beta(u/R)G_s/(G_s+L_s)$ is independent of shape and the sink is $Dx(1+x)$ with $D=(G_s/3+L_s)/M$. For $D>0$ the enhancement saturates at

$$
x_* = \tfrac12\left(\sqrt{1+4S/D}-1\right).
$$

The code evaluates production and damping at a predicted midpoint and integrates a linear source and sink with those frozen coefficients. The [tests](../tests/test_cloud_surface.py) check second-order convergence in growth and erosion and the analytic saturation trajectory for $G_s=L_s$ with comoving turbulence.

## Breakup and merger

Each fragment inherits its share of $B$. Merging adds the two inventories. Clamp $B$ to at least $N m^{2/3}$ after averaging within a bin. Splitting a cloud in half increases its spherical area by $2^{1/3}$. If the parent has at least that much enhancement, the daughters' shape factors fall by $2^{-1/3}$ and their **total effective area is unchanged**. The extra spherical area uses up some of the parent's unresolved excess. Conversely, spheres that merge can initially retain some of their separate area.

This prescription reduces the immediate double counting of fragmentation and deformation. It cannot separate overlapping wakes, distinguish nested fragments or describe how real collision products relax. With different cloud densities, conserving $B$ does not conserve physical area. Compare stretching alone with [binary events](pair-law.md) alone before combining them.

## Comparison with resolved simulations

Use one initially spherical cloud and a constant hot reservoir. Evolve its mass, velocity, tracer and $B$. Interpret the wind studies' cooling times at the mixed temperature as internal-energy times. Disable explicit splitting and merging. Fit only $\beta$ to the area in [Ghosh et al., Fig. 4](https://arxiv.org/pdf/2510.03552v1#page=8) at 2, 4 and 8 initial crushing times. Minimize the rms log error in $A/A_0=(1+x)(M/M_0)^{2/3}$ using the model mass. For the six lower-turbulence winds with cooling-time ratios of 0.001 and 0.1, the best fit is $\beta=1.007$. Omitting one wind at a time gives 0.885–1.062. Use the round value 1 below. Both models have $f_{\rm cool}=f_{\rm mix}=1$.

| Sample | Number of measurements | Spheres, mass error | Evolving area, mass error | Spheres, slip error | Evolving area, slip error |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Ghosh et al.](https://arxiv.org/pdf/2510.03552v1#page=6), weaker forcing | 30 | 0.243 | 0.077 | 0.263 | 0.197 |
| Same study, strongest forcing | 9 | 0.523 | 0.135 | 0.482 | 0.308 |
| [Abruzzo et al. 2024](https://arxiv.org/pdf/2210.15679v2#page=11), 22 winds | 65 | 0.223 | 0.203 | 0.176 | 0.088 |
| Same study, plotted snapshots only | 58 | 0.143 | 0.167 | 0.117 | 0.063 |

Mass error is rms in dex. Slip error is rms relative to the initial wind speed. The measurements use digitized figures, with interpolation to 2, 4 and 8 crushing times except in the last row. Ghosh et al. measure mass below $3T_c$ and surface at $2T_c$. Abruzzo et al. select gas by density. Several points come from each simulation. These data informed the design of the model.

![Cloud growth, acceleration and return of stripped gas in three independent wind studies](figures/cloud-acceleration.png)

The figure tests the response to [stirring](https://arxiv.org/pdf/2510.03552v1#page=6) and [wind speed](https://arxiv.org/pdf/2210.15679v2#page=11) at cooling-time ratios 0.001 and 0.0747, then follows the [original cloud gas](https://arxiv.org/pdf/2101.10344v1#page=14) in FastRC-T4e4. Here the two spherical controls use the **default** area factors of 2. The FB22 curve includes stirring at the cloud scale, with mixing speed $\sqrt{(0.1w)^2+(0.5\sigma_R)^2}$. The solid curve uses the same evolving area model as the table. Its acceleration depends on wind Mach number in the right direction but varies less than in the simulated winds.

**Better mass predictions can conceal the wrong area.** The area error rises from 0.117 dex in the 18 fitted points to 0.447 dex in six corresponding strong-forcing points. At turbulent Mach 0.67 and the shortest cooling time, the predicted mass at eight crushing times is $34 M_0$ versus $44 M_0$ measured. The measured surface reaches $219 A_0$ while the model gives only $64 A_0$. The model compensates with more net mass flux per unit area. In the slower-cooling wind at the same Mach number, the predicted normalized slip is 0.47 compared with 0.05 measured.

**A held-out comparison.** After fixing the prescription, use seven lower-Mach measurements from [Gronke et al. 2022, Figs. 6 and 17](https://arxiv.org/pdf/2107.13012v2). Approximate initial cooling to half the launch temperature by shrinking the cloud to $2^{-1/3}R_0$ at fixed mass. Infer a mixed cooling time of 56.4 times the cold cooling time from the authors' wind and size parameters. Compare to the geometric midpoint of the envelope of the plotted realizations at two and four turbulent crushing times $\sqrt\chi R_0/\sigma$.

At zero mean slip, mass error falls from 0.340 dex for spheres to 0.217 dex with evolving area. For Mach 0.18 and $\ell/R_0=40$, the cloud with initial radius 500 cold cooling lengths reaches $7.9M_0$ at four crushing times versus $6.2$–$7.9 M_0$ in the plotted runs. At 50 cooling lengths the prediction is $1.19M_0$ versus $2.51$–$4.48M_0$. This small, correlated sample leaves substantial uncertainty.

**An acceleration limit independent of area.** In a fixed reservoir with $w>0$ and drag $F\ge0$, the dense radial momentum deficit obeys

$$
\frac{d(Mw)}{dt}=-Lw-F\le0.
$$

In the [22 wind calculations](https://arxiv.org/pdf/2210.15679v2#page=11), 11 show an increase exceeding $0.1M_0w_0$ between two plotted snapshots. The original cloud material remaining in the dense phase also cannot increase if all incoming gas is fresh. Varying surface area in a fixed, uniform reservoir cannot account for these trends.

## Can a closed reservoir return enough stripped gas?

In [FastRC-T4e4 at 64 cells per radius](https://arxiv.org/pdf/2101.10344v1#page=14), the dense gas recovers original cloud material with negligible tracer loss from the domain. Write $m=M/M_0$, $Z$ for the original cloud fraction in the dense gas and $d=mZ$. Read three times from the plotted histories.

| Initial crushing times | $m$ | $Z$ | $d$ |
| ---: | ---: | ---: | ---: |
| 3.5 | 0.856 | 0.845 | 0.723 |
| 6 | 1.389 | 0.576 | 0.800 |
| 12.5 | 4.891 | 0.192 | 0.937 |

Try exchanging gas with one closed, initially pristine reservoir. Let the two phases together have constant mass $C M_0$. The hot tracer fraction is $Z_h=(1-d)/(C-m)$. If each phase gives up material of its mean composition, then

$$
M_0\dot Z=-G(Z-Z_h)/m,\qquad M_0\dot Z_h=L(Z-Z_h)/(C-m).
$$

The difference $Z-Z_h$ can only decay toward zero, so $Z_h$ never falls and $Z\ge1/C$. Between the first two times, $Z_{h,2}\ge Z_{h,1}$ requires

$$
C\le m_1+(1-d_1)\frac{m_2-m_1}{d_2-d_1}\simeq2.78 .
$$

Yet at the last time $C\ge1/Z_3\simeq5.2$. The two bounds still conflict when each measured mass and fraction varies by 0.01 independently. **No choice of stretching or mass rates in this closed two-phase system fits the three states.**

The actual wind tunnel is open. Spatially concentrated return of gas, renewed hot inflow or selective loss could change the result. Crossing the density threshold can also reflect compression. In a dynamical wind the local donor can differ from the upstream gas. Whether it describes the wake depends on spatial mixing and resolution.
