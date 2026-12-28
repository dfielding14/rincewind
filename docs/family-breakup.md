[Models](models.md) · [Internal motions](cloud-internal.md) · [Cloud collisions](cloud-collisions.md)

# When do cloud fragments become exposed to the wind?

Eight equal spheres have the volume of one sphere of twice their radius. If they separate, they intercept twice as much light from a distant source when opaque. While tightly grouped, many can lie in shadow. For nearly transparent clouds the arrangement of the pieces has little effect on how much light they absorb.

**`FamilyBreakup` is an experimental model of gradual exposure.** A parent stream represents compact groups. Transverse motion inside the groups releases an increasing share of their material into a daughter stream. Once exposed, the smaller clouds accelerate, mix with the wind, absorb light and exchange metals with their grains independently. Try this model for weakly bound, already fragmenting clouds. The equations do not decide which clouds should fragment.


## Follow one family of eight

~~~python
import numpy as np
from rincewind import radhydro as rh
from rincewind.cloud_laws import CloudTail
from rincewind.clouds import Clouds, Sizes
from rincewind.geometry import Flared

size = Sizes(masses=[8.e28, 1.e28], weights=[1., 0.])
clouds = Clouds(0., 0., size, 1.e12, law=CloudTail())
medium = rh.Medium(clouds=clouds, internal=rh.CloudTurbulence(1.e6),
                   breakup=rh.FamilyBreakup(pairs=((0, 1),), start=1.e7),
                   implicit=True, layers=2, response=.35, cloud_advection="linear")

R = 1.e18
wind = rh.Wind(np.linspace(.1*R, 2*R, 5), R, rh.hydrogen([15., 20.]),
               medium=medium, photons=1.e43, geometry=Flared(R, 6*R), tube=4)
seed = rh.CloudSeed([[1.e-24], [0.]], velocity=1.e6, temperature=1.e3)
initial = wind.initial(.3, 2.e6, 3.e7, ions=[0., 1.], clouds=seed)
end = wind.advance(initial, 7.e8)
print("Area of the two interfaces [cm²]", wind.phases(end)["interface_area"].sum(1))
print("Extra clouds formed", wind.transfers(end)["splits"])
print("Energy residual", wind.residuals(end)["energy"]/initial.initial[2])
~~~


For continuous injection, supply a cloud mass rate and speed. Give each daughter zero injection weight. The launch masses fix the multiplicity $n=m_0/m_1\ge2$. At release each new object has its parent's *current* mass divided by $n$. For several populations supply disjoint pairs like `((0, 2), (1, 3))`. Use `coherence=0.` for an intact control. Family breakup requires fixed streams. [Rebinning by mass](cloud-bins.md) and [tracking stripped gas](stripped-gas.md) are separate options.

## Calculate the exposed fraction

Write $j=n^{1/3}$. At fixed mass and density, the projected area per parent increases from $\pi R^2$ to $j\pi R^2$ on full separation. The model clock integrates
$$dq = f\,\frac{\sqrt{2}\,\sigma}{R}\,dt,\qquad
\sigma^2=\frac{2\sum_{\rm layers}K}{3M}.$$
Here $\sigma$ is the one-dimensional rms internal speed of the parents. Their mass is $M$, total internal kinetic energy $\sum K$ and equivalent sphere radius $R$. The default coherent fraction $f=1$ uses the entire transverse rms speed. Halving $f$ doubles the opening time at fixed $R,\sigma$.

Let $N_0$ and $N_1$ be the intact and opening counts. They have the same properties and velocity. New clouds enter $N_0$. For one cohort take
$$
Q_j=\frac{j^3-1}{2j^2\sqrt{j-1}},\qquad
x=1.67835\,q/Q_j,\qquad
\frac{dN_0}{dx}=-N_0,\quad \frac{dN_1}{dx}=N_0-N_1.
$$
Expose $n N_1\,dx$ fragments. Starting from rest the exposed fraction is
$$F=1-(1+x)e^{-x}.$$
It starts as $x^2/2$ and reaches one half at $q=Q_j$. The opaque area is $1+(j-1)F$ times the initial area at constant density. These are ensemble averages.

### Why choose this distance?

Put $R=1$ and displace the centers of $n$ disks of area $a=\pi/j^2$ independently with an isotropic Gaussian distribution $p$. A projected rms distance $q$ relative to their centroid corresponds to raw mean square displacement $q_0^2=q^2/(1-1/n)$. At large separations each pair hides area $a^2\int p^2 d^2r=a^2/(2\pi q_0^2)$ to leading order. The share of additional area still hidden is approximately
$$
\frac{n(n-1)}{2}\frac{a^2}{2\pi q_0^2}\frac{1}{\pi(j-1)}=\frac{Q_j^2}{q^2}.
$$

A simple interpolation $F=q^2/(q^2+Q_j^2)$ gives this behavior at large $q$ and a quadratic rise at small $q$. The two-stage law uses **the same halfway point** and gives positive linear transport equations that combine families of different ages. Its last few fragments emerge faster than the interpolation predicts. A unidirectional expansion, correlated shadows and elongated wakes may change the area substantially. The radius for the clock is the volume-equivalent radius used in the photon transfer. Breakup leaves the dimensionless shapes of the heads and tails unchanged at release.

### Can the fragments escape?

For one parent with mass $m$, gravitational binding energy $|W|$ and turbulent energy $K$, homologous daughters at the same density retain $|W|/j^2$ of the original binding when far apart. The gravitational work to separate them is
$$
\frac{\Delta W}{K}=\frac{2(1-j^{-2})}{\alpha_K},
\qquad \alpha_K=\frac{2K}{|W|}.
$$
For a uniform sphere $\alpha_K=5R\sigma^2/(Gm)=10\sigma^2/v_{\rm esc}^2$, with surface escape speed $v_{\rm esc}=\sqrt{2Gm/R}$. For a layered sphere we integrate $Gm(<r)\,dm/r$ over its current density profile. The estimate treats any tail as part of the sphere, which can overstate binding. At uniform density a spherical head containing a fraction $u$ of the mass accounts for $u^{5/3}$ of the spherical estimate on its own. In `rh.cloud_checks(wind, state)`, multiply `virial_ratio` by `internal_fraction` to get $\alpha_K$.

The default, `binding=None`, leaves the motions inside the daughters and ignores binding. To test sensitivity to gravity, supply `binding="escape"` to `FamilyBreakup`. This assigns work $\Delta W$ to each released group and replaces the speed in **both stages** by
$$
v_{\perp}=\sqrt{2\max(0,\, f^2\sigma^2-\Delta W/m)}.
$$
For $f>0$, exposure pauses when $\alpha_K\le 3(1-j^{-2})/f^2$. An opening group keeps its place and can resume if conditions change. Only groups that actually release pay. This is an ensemble clock. Daughters receive no transverse kick. The model assumes all remaining kinetic energy becomes isotropic internal support. The axial speed difference between streams is never used to pay for separation.

#### Try a shorter separation

With `binding="stretch"`, the work is a fraction $1-\arctan(h)/h$ of the escape estimate. Imagine increasing both transverse distances between centers by a factor $\sqrt{1+h^2}$ while holding axial separations fixed. For isotropic initial pair directions the mean inverse separation decreases by the factor $\int_0^1[1+h^2(1-u^2)]^{-1/2}du=\arctan(h)/h$.

Choose $h$ so that the mean square transverse extent of the centers increases by $(Q_jR)^2$. Subtract the extent inside the daughters to get the initial transverse moment $I_\perp=\tfrac23(1-j^{-2})\langle r^2\rangle_m$ and set $h=Q_j R/\sqrt{I_\perp}$. This is a geometric assumption. An rms travel distance of $Q_jR$ gives this increase if the displacement is uncorrelated with the starting position. Purely outward motion would do more work over that distance.

For 1,000 daughters of a uniform parent the stretch costs 54.3% of full separation. The model still assigns full exposure to every group that makes the transition, so subsequent shadowing and further work can be underestimated.

#### Follow the energy

Each newly released layer pays a share $D$ proportional to its own $K$. Check the accumulated positive `wind.transfers(state)["separation_work"]` in erg. It enters the total and internal energy budgets and produces no light. At most $2f^2/3$ of the released kinetic energy can be charged.

- With `response`, the layer first loses $D$ from its motions at fixed volume and temperature. Its pressure drops. The stream loses $D$ and the layer record $\gamma D$, keeping the external $P V$ unchanged. Subsequent [pressure adjustment](cloud-response.md) includes compression work.
- In an instantly equilibrating dilute wind, the layer enthalpy $H$ drops by $D$. At fixed ambient pressure its volume changes by the factor $a=1-D/H$. Preserving the thermal adiabat gives $E_{\rm th}'=E_{\rm th}a^{1-\gamma}$ and $K'=(H-D)/\gamma-E_{\rm th}'$. The signed `internal_work` includes $K'-K+D$. With [displacement](displacement.md), specify `response` to let the gas fill the space as the daughters compress.

This treatment estimates a **change** in binding at release. It stores the accumulated work as an energy account and does not evolve a gravitational potential, pressure support against collapse, or the work of gravity during contraction, growth or mergers. The estimate uses the radius before compression. For a uniform parent, a smaller daughter binds more strongly and the full separation cost is overestimated. The overestimate relative to the charged work is $(a^{-1/3}-1)/(j^2-1)$ in the dilute limit. Since $a\ge 0.6$, this correction is below 0.2% for 1,000 daughters but can exceed 30% for two.

### Check the time integration

Hold an unforced cloud at rest and let internal motions dissipate into heat. With no cooling or mass exchange, the total supporting pressure and radius stay constant. For unit decay coefficient, put $z=t\sigma_0/R$ and $a=\sqrt3/2$. The surviving parents have $\sigma=\sigma_0/(1+az)$. Opening from $t=0$ gives
$$
q=\frac{f\sqrt2}{a}\ln(1+az).
$$
The wind updates exposure for half a step before transport and again after radiation. At $z=1$ with $f=1$ and eight daughters, the surviving parent mass fraction is 0.418617. Doubling the number of steps from 16 to 32 reduces its absolute error from $1.51\times10^{-4}$ to $3.77\times10^{-5}$. Even in this unforced example $q$ grows without bound.

With work per gram $w>0$ and $f\sigma_0>\sqrt{w}$, opening stops at $z=(f\sigma_0/\sqrt w-1)/a$. Integrating the reduced speed gives a finite $q_{\rm stop}=f\sqrt{8/3}\,(\operatorname{atanh}g-g)$, where $g=\sqrt{1-w/(f\sigma_0)^2}$. The speed approaches zero as a square root near arrest, so convergence across that point is slower.

For example, take a neutral hydrogen sphere of mass $3.2\times10^{35}$ g at 100 K with $\sigma_0=1$ km/s, under pressure $P/k_{\rm B}=5\times10^5$ K cm$^{-3}$. Its radius is 0.883 pc. With eight daughters, $f=1$ and complete separation, the speed threshold is 0.594 km/s. Opening stops after 0.681 Myr with **25.0%** of the initial parent mass released.

## What to check in a wind

- `cloud_opening_count` is $N_1$ by stream and radial cell. The total count in the parent stream is $N_0+N_1$. `splits` counts the net increase in objects from breakup. A dissolved cloud loses its opening count.
- Release transfers the same share of every layer and its constituents, with the optional energy charge above. Smaller clouds dissipate their random motions faster at equal dispersion.
- Combining different velocities in one daughter stream costs radial kinetic energy. Check `projection_loss` for this cumulative numerical loss. It contributes to the energy residual accounting and produces no photons. Another approximation results from assigning one mean object mass to all daughters in a cell.
- The clock accumulates even after the relative wind speed drops. A slowly dispersing but self-gravitating family could stay bound for much longer. Estimates assuming coherent motion can also overpredict separation after many eddy turnover times.
- Compare finer radial spacing, geometry, [cloud layers](cloud-skin.md), `cloud_trace` and `clouds.step_fraction`. Check the number of surviving daughters. Shielding and mixing can both change sharply during exposure.

[Update equations](../rincewind/radhydro/families.py) · [Tests of exposure and restart](../tests/test_cloud_families.py) · [Tests of binding, pressure and arrest](../tests/test_family_binding.py)
