# Let the cloudlets fall behind

The [joint fit to J1416+1223](ENVELOPE.md) imposed a force to carry the cold cloudlets with their warm envelopes. Remove the force. Let the hot wind, the warm gas and the cloudlets each have their own mass flux and speed. How far can a group travel before it breaks up? How much Hα can it emit along the way?

For the example that fits the Hα and Si II wings, **less than one parsec**. Even the largest luminosity in the table below is less than a tenth of the [relaxed observational floor](BALMER.md). The first row enforces the optimistic local heat limit of the joint fit. The next three remove that limit and allow the pressure to rise. They still pay for heat from the same wind.

| Inner mixing coefficient | Check heat supply | What stops the calculation | Distance from launch, pc | Hα ceiling in $10^{41}$ erg/s |
|---|---|---|---:|---:|
| 1/3 | Yes | Too little heat | 0.0175 | 0.0044 |
| 1/3 | No | Cold volume fraction reaches 64% | 0.128 | 0.033 |
| 0.03 | No | Cold center trails by one group radius | 0.641 | 0.157 |
| 0 | No | Cold center trails by one group radius | 0.865 | 0.204 |

Strong exchange can consume the envelope. Weak exchange lets the envelope outrun the cloudlets. The smaller cloudlets still feel ram drag even when the mixing coefficient is zero. A different wind can form new groups as old ones break up. We are testing **survival of the original groups**. The luminosity ceiling does not include light from any ungrouped clouds left behind.

## Try the release experiment

With the [cooling table](README.md) in place, run the Python calculation and tests.

~~~sh
python -m study.classy.drift
python -m unittest study.classy.test_drift
~~~

~~~python
from study.classy.drift import release
from study.classy.fit_envelope import EXAMPLE

for area in (1/3, 0.03, 0.0):
    wind = release(EXAMPLE, area=area, heat=False, packed=0.80)
    print(wind["stop"], wind["distance_pc"], wind["upper_41"])
    print(wind["speed"])       # hot, warm and cold, in km/s
    print(wind["error"])       # mass, metal, momentum and total energy
~~~

Try replacing `EXAMPLE` with draws from the default joint fit. Keep repeat states in the sample. The release diagnostic uses the default host, launch Mach number, temperature, cloud count and outer exchange coefficient. It accepts the seven parameters in the same order as `JointFit()`. The last parameter controls Si II absorption and has no effect on these dynamics. Evolving those launches with new forces **tests an assumption of the fit**. Their weights come from the original constrained problem.

## Follow two gas parcels

Both start at 270 pc. Compute each flight time $t_i(r)=\int dr/u_i$. At the earlier of the two arrival times at a given radius, find where the slower parcel has reached. Divide the separation by the group radius at the warm parcel. Stop when the separation reaches one radius. Individual clouds near the boundary can leave much sooner. This calculation tracks mean velocities and does not follow a distribution of individual orbits.

For the luminosity ceiling integrate up to the larger of the two radii. Grant both slow phases the $10^4$ K recombination coefficient and the maximum $n_e n_p=[p/(2 k_B T)]^2$ allowed by thermal pressure. The result `upper_41` is an intrinsic luminosity in $10^{41}$ erg/s. Compare with 2.29, the lower limit for a spherical wind after relaxing the assumptions on calibration, distance and seeing. The diagnostic makes no extrapolation through the region where the envelope no longer surrounds the absorbers.

## Three streams and two surfaces

Notation follows [the group calculation](ENVELOPE.md). Write $m_i,u_i,s_i,\theta_i$ for mass flow, speed, variance in one direction and $k_B T_i/(0.62 m_p)$. Primes denote derivatives with respect to $\ln r$. Use the same filling relation and hot-wind energy at launch. At later radii,

$$
P=\sum_i m_i\theta_i/u_i,\qquad f_i=m_i\theta_i/(u_i P),
\qquad \psi=f_c/(f_c+f_w).
$$

Both populations keep their number fluxes. Thus the group radius cubed scales as $r^2 u_w(f_w+f_c)$ and the cloudlet radius cubed as $r^2 u_c f_c$. This lets the porosity, the number of cloudlets present per envelope and the surface available for drag change.

Use the same [mixing and drag laws](ENVELOPE.md) twice. At the outer surface, the warm gas alone picks up hot matter and feels the direct drag. At the inner surface, use the thermal density of warm gas and the full projected area of the cloudlets. On each surface label the hotter neighbor 1 and the cooler neighbor 2. Compute the slip from their evolving speeds, $d=u_1-u_2$. Grant the neighbors perfectly correlated Gaussian motions. In each direction the relative variance is $(\sigma_1-\sigma_2)^2$ where $\sigma=\sqrt{s}$. Independent velocities would give $s_1+s_2$.

If the hotter phase sheds $D$ to the cooler one and receives $L$ in return, their mass sources are $L-D$ and $D-L$. The force terms governing acceleration, after removing the impulse due to changing mass, are $-Ld-F$ and $Dd+F$ for drag $F$. Transferred material carries the donor's metal abundance. On each side, joining the other stream dissipates relative kinetic energy $e=[d^2+3(\sigma_1-\sigma_2)^2]/2$ per unit mass. With $h=5(\theta_1-\theta_2)/2$, pickup cools at rate $D(h+e)$ and shedding costs heat $L(h-e)$.

The hot stream has $s_h=0$. The others gain and lose random energy. In [the code](drift.py) the net rate is `work`. It includes drag, pickup, group collisions and stirring. At launch there is no relative velocity at the inner surface. The turbulence that powers mixing is assumed to be generated only by slip, so the inner mass transfer starts from zero. Outer drag soon changes the warm velocity.

For each phase, write $I$ for the sum of its acceleration forces, $A$ for its random power and $Z=d\ln p/d\ln r$. With $g=v_{\rm circ}^2$,

$$
\frac{u'}{u}=
\frac{10s/3-g-\theta Z+(uI-m's-2A/3)/m}{u^2-5s/3},\qquad
s'=\frac{2}{3}\left[\frac{A}{m}-s\left(2+\frac{u'}{u}\right)\right].
$$

Only the hot temperature changes. The energy equation gives $\theta_h'=t_0+t_1 Z$ with $t_0$ from drag heat left after stirring, evaporation cost and net radiation. Here $t_1=\sum m_i\theta_i/(2.5 m_h)$. Differentiate the pressure relation to determine $Z$. Evolve all variables with an adaptive Runge–Kutta method. Independently integrate the geometry and gravity terms in the momentum balance, and gravity, radiation, mixing and collisions in the energy balance.

The calculation stops at failure of the packing or volume cut, breakdown of the supersonic branch, depletion of a phase to 1%, or a mean drift of one radius. An integral of the relative velocity provides a backup stopping condition called `travel`. With `heat=True` a pressure rise or a heat flux outside the assumed capacity of either surface also stops it. A stopping distance of zero means that a cut failed at launch.
