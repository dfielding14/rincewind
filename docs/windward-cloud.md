[Cloud pressure and thermal radiation](layer-entropy.md) · [Angular distribution of mixtures](cloud-mixtures.md)

# How much of a cloud feels the wind shock?

A long tail can have much more surface area than the compact head at its tip. Exposing it all to a normal shock can boost its confining pressure, shorten its cooling time and produce too much light. To test this assumption, divide the cloud into patches that share the same material and energy budgets. Only the part of the head hit at supersonic normal speed feels the higher pressure.

## Try three winds

In the [two-surface example](shear-drive.md#check-two-cloud-surfaces) set `shear_drive=rh.EntropyDrive()` and try each of these cloud laws.

~~~python
from rincewind.cloud_laws import CloudTail

ambient = CloudTail(thin_front=1.)
normal = CloudTail(thin_front=1., postshock=True, shock_pressure=True)
head = CloudTail(thin_front=1., postshock=True, shock_pressure=True, annuli=5)
~~~

`normal` treats every encounter as a normal shock if the slip is supersonic. With `head`, path 0 describes the subsonic and sheltered surface, including the tail. Paths 1 through 4 sample the supersonic part of the head from the rim towards the nose. Compare with 3 or 9 annuli for angular convergence. The number of temperature bins, cloud streams and radial shells can be varied independently. Switch on `bow_shock=True` to test reduced entrainment behind a sheltered head.

For the third wind `w`, pick a stream and a radial cell in a saved state `s`.

~~~python
from rincewind import cloud_ratios, radhydro as rh

local, rates = rh.cloud_rates(w, s)
law = w.options.medium.clouds.law
area, _ = cloud_ratios.weights(local, law)
capture = law.shares(local) * rates.grow
stream, cell = 0, 0
for i in range(law.annuli):
    print(i, float(area[i, stream, cell]), float(capture[i, stream, cell]))
    if capture[i, stream, cell] > 0:
        print(rh.driven_limits(w, s, cell, stream=stream, path=i))
~~~

The last two columns give the fraction of the exposed area and the wind captured in g/s. For a full solution use `rh.driven_layer(w, s, cell, stream=stream, path=i)`. Sum `cloud_fraction` and [`cloud_energy_fraction`](shear-drive.md#can-the-layer-already-be-in-the-cloud) across angles and `diffuse_fraction` across angles and streams. These inventory checks refer to gas in all the layers at one time. Measure the maximum `width_over_radius` separately. In a [startup test](forming-layer.md), give each layer its own `fraction` of cloud gas. Those fractions together cannot exceed one.

## Projected area limits the intercepted mass

For projected head area $a=\pi R_h^2$, the spherical surface element is $2a\,d\mu$. Measure the direction cosine $\mu$ from the nose. For slip speed $u$, wind density $\rho$ and total incident pressure $P=P_{\rm gas}+\rho S_h$, define
$$
\mathcal M^2=\frac{\rho u^2}{(5/3)P},\qquad \mu_0=\frac1{\max(1,\mathcal M)}.
$$
Only $\mu>\mu_0$ is shocked. Integrate uniformly in $\mu$ on this interval using Gauss–Legendre quadrature. Given [accessible mixing area](cloud-growth.md) $A\ge4a$, the remaining area is $A-2a(1-\mu_0)$. Weight stripping by head area and capture by accessible area.

Admit at most $\rho u\mu$ per unit shocked area and time. Thus
$$
\dot m_{\rm shocked}\le \rho u a(1-\mu_0^2).
$$
At Mach 3 and $A=40a$, only $1/30$ of the mixing area feels the shock. It can intercept up to $8/9$ of the incident flux through $a$.

## Pressure and heat

On a shocked patch, write $q=\mathcal M^2\mu^2$ and $b=1/4+3/(4q)$. The density rises to $\rho/b$. Slow the normal component of the slip by $b$, leaving the transverse component and assigned variance unchanged. The remaining speed, thermal enthalpy gained per gram, and total pressure are
$$
u_2^2=u^2[1-\mu^2(1-b^2)],\qquad
\Delta h=(u^2-u_2^2)/2,\qquad P_2=P(5q-1)/4 .
$$

A geometric bound also holds for a corrugated face if an incoming ray hits it just once. Divide the pressure rise on a patch by the rise at normal incidence. This fraction never exceeds the direction cosine,
$$
\frac{P_2(\mu)-P}{P_2(1)-P}=\frac{\mu^2-\mu_0^2}{1-\mu_0^2}\le\mu .
$$
Integration limits the pressure rise times area to the normal rise times the projected silhouette. Local stagnation, repeated shocks and pressure transmitted into sheltered gas can all invalidate this bound.

The wind solver calculates the [cooling and turbulent support](layer-entropy.md) separately on each surface. The shock only redistributes the energy of each captured gram. All contributions go to a single resolved cloud stream. The wind loses each gram's full incident momentum. Track the random enthalpy deposited with that mass, the energy retained as heat and stirring, and the cooling photons from **each** patch. Light from the shocked parts can have a different spectrum from the light from the wake.

`bow_shock` is an independent, empirical law for reducing the accessible area and the pressure force. Like the original [cloud law](cloud-growth.md), it uses the thermal wind Mach number. Only the impulse brought by wind captured on the supersonic cap reduces this pressure force. The calculation of $P_2$ uses the total stress given above.

## Could a different shape make the layer much brighter?

Use the following check with atomic gas and the default unlimited local wind supply. Each array has axes $(\text{stream},\text{cell})$.

~~~python
b = rh.windward_bounds(w, s, intervals=128)
for name in ("uptake", "power"):
    for prefix in ("ambient_", "", "maximum_"):
        print(prefix + name, b[prefix + name].sum())
~~~

Compare the whole surface at ambient pressure, the current round heads, and upper bounds for any arrangement of slopes. The units are g/s of wind captured and erg/s of mechanical power available to the layers before circulation, cooling and heating of the cloud. The power includes the incident slip energy and the net thermal and turbulent enthalpy. It excludes atomic binding, additional dissipated eddies and any radiation powered by the existing cloud. Growing the area, changing the wind or evolving to a later time changes the bound.

With [`EntropyDrive(inventory=True)`](layer-budget.md), the current uptake and power include the restriction on combined layer inventories. The ambient and maximum estimates omit it. Changing the face can free up material for other patches.

Let $j_0$ be the capture per unit area of path 0 before this restriction. Keep the area $A$, the silhouette $a$ and the local donors fixed. Assume that sheltered gas still receives at most $j_0$ and each incident ray hits only once. For any flux $j(\mu)$ on a supersonic patch,
$$
\dot m\le A j_0+a\sup_{\mu_0\le\mu\le1}
             \frac{[j(\mu)-j_0]_+}{\mu} .
$$
The extra flux acts over the projected element $\mu\,dA$. The inequality follows by adding those elements across the face. Per captured gram the shock preserves the wind energy. Higher pressure can only raise the variance carried into the cloud, so multiplying this mass bound by the available mechanical energy per gram of path 0 bounds the power as well.

The calculation bounds $j$ throughout each angular interval. Double the number of intervals to reduce the excess from finite angular resolution. The four constraints are the incident wind, the sonic capture speed, circulation through the cloud and the shear stress. The bound may be generous when additional constraints such as slow cooling reduce the uptake.

<details>
<summary>How to bound the shear stress without solving for every angle</summary>

On the [isobar](layer-entropy.md), denote the total pressure per density at the two equilibrium edges by $Q_c,Q_h$ and put $d=(Q_c/Q_h)^{2/3}$. Their chemical energies per gram differ by $\Delta I=I_h-I_c$. In the wind calculation the dimensionless stress $p$ is at most both $S_c/Q_c$ and $(S_h-d S_c)/(Q_h-d Q_c+2\Delta I/3)$. Adding the inequalities gives
$$
p(Q_h+2\Delta I/3)\le S_h.
$$
Let $Q_2=bP_2/\rho$ just behind the shock. The equilibrium hot edge has the same gas enthalpy as the incident gas after the shock. With $c_p=5/2$ in pressure-per-density units,
$$
Q_h+2\Delta I/3=Q_2+(I_{\rm in}-I_c)/c_p+4\Delta I/15\ge Q_2-D .
$$
Here $\Delta I\ge0$ and $D=[I_c-I_{\rm in}]_+/c_p$. To include all blends, use the greater value of $I_c$ for pure wind or pure cloud composition at the cloud temperature. The equilibrium binding there is linear in the abundances. Set $D=0$ for a wind without chemical energy.

For correlation limit $C$ the shear constraint becomes
$$
j\le C P_2 p/u_2\le C \rho S_h/[b\,u_2(1-D/Q_2)] .
$$
Use the right endpoint for $b$ and $u_2$ and the left for $Q_2$. If the denominator could be zero or negative, discard this constraint. The wind marker $f$ is constant or decreases with $\mu$. Use its left endpoint for the circulation bound $\rho_c\sigma_c f/\sqrt{(4+f)(1-f)}$. The upper bound on $\rho u\mu$ uses the right endpoint. Divide the resulting positive excess over $j_0$ by the left endpoint of $\mu$.

</details>

## Limitations

This picture assumes that the wake draws ambient wind from the sides. It omits the flow diverted around the head and treats compression as local and steady. It can miss high pressures transmitted to the rear of the cloud and gradients along long tails. It assumes all patches on a head share the same supply of cold gas and its mean velocity. Layer widths, time to establish the flow, available material and circulation through the cloud must still be checked.

[Geometry](../rincewind/cloud_ratios.py) · [Transfer rates](../rincewind/cloud_laws.py) · [Energy and photons](../rincewind/radhydro/entropy_drive.py) · [Conservation tests](../tests/test_entropy_drive.py)
