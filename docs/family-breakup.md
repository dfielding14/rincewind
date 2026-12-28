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
For a uniform sphere $\alpha_K=5R\sigma^2/(Gm)=10\sigma^2/v_{\rm esc}^2$, with surface escape speed $v_{\rm esc}=\sqrt{2Gm/R}$. Use the current mass and radius of an individual parent. If the work is comparable to $K$, assuming free separation is questionable. Assigning the daughters actual transverse speeds of $f\sqrt2\,\sigma$ at infinity would cost another $2f^2K/3$. The model leaves $K$ inside the daughters and pays neither cost.

### Check the time integration

Hold an unforced cloud at rest and let internal motions dissipate into heat. With no cooling or mass exchange, the total supporting pressure and radius stay constant. For unit decay coefficient, put $z=t\sigma_0/R$ and $a=\sqrt3/2$. The surviving parents have $\sigma=\sigma_0/(1+az)$. Opening from $t=0$ gives
$$
q=\frac{f\sqrt2}{a}\ln(1+az).
$$
The wind updates exposure for half a step before transport and again after radiation. At $z=1$ with $f=1$ and eight daughters, the surviving parent mass fraction is 0.418617. Doubling the number of steps from 16 to 32 reduces its absolute error from $1.51\times10^{-4}$ to $3.77\times10^{-5}$. Even in this unforced example $q$ grows without bound.

## What to check in a wind

- `cloud_opening_count` is $N_1$ by stream and radial cell. The total count in the parent stream is $N_0+N_1$. `splits` counts the net increase in objects from breakup. A dissolved cloud loses its opening count.
- Release divides mass, momentum, enthalpy, ion content, grain content and turbulent energy in every cloud layer in the same proportion. Internal motions serve as a clock. Release adds no energy and gives no separate velocity kick. Smaller clouds dissipate their random motions faster.
- Combining different velocities in one daughter stream costs radial kinetic energy. Check `projection_loss` for this cumulative numerical loss. It contributes to the energy residual accounting and produces no photons. Another approximation results from assigning one mean object mass to all daughters in a cell.
- The clock accumulates even after the relative wind speed drops. A slowly dispersing but self-gravitating family could stay bound for much longer. Estimates assuming coherent motion can also overpredict separation after many eddy turnover times.
- Compare finer radial spacing, geometry, [cloud layers](cloud-skin.md), `cloud_trace` and `clouds.step_fraction`. Check the number of surviving daughters. Shielding and mixing can both change sharply during exposure.

[Update equations](../rincewind/radhydro/families.py) · [Tests of opaque and transparent clouds, budgets and restart](../tests/test_cloud_families.py)
