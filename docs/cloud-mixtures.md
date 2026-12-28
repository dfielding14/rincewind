[Growth and loss](cloud-growth.md) · [Cooling paths](parcel-cooling.md) · [Tests](../tests/test_capture_ratios.py)

# Can a cloud capture gas from a very fast wind?

Relative motion heats gas that mixes with the cloud. Some of it can still cool rapidly if it mixes with enough cold material. `CloudTail` can divide the incoming mass into several mixtures and can account for a normal shock in front of an unresolved cloud. Both effects are optional. The default wind with clouds still uses [Fielding & Bryan (2022)](https://doi.org/10.3847/1538-4357/ac2f41).

~~~python
from rincewind import cloud_ratios, radhydro as rh
from rincewind.cloud_laws import CloudTail
from rincewind.clouds import Clouds

ratios = rh.MixingRatios.lognormal(sigma=1.3, groups=8)
law = CloudTail(ratios=ratios, postshock=True, bow_shock=True, cooling_fraction=.98)
cl = Clouds(0., 0., 1.e28, 8.e11, f_cool=1., f_mix=1., law=law)
cfg = rh.Medium(clouds=cl, slip_heat=1., interface_light="path")
net = rh.hydrogen([13.6, 54.4, 500.])
wind = rh.Wind([0., 1.e18, 2.e18], 1.e18, net, medium=cfg)
s = wind.initial(1., 1.e6, 5.e7, ions=[0., 1.],
                 clouds=rh.CloudSeed(1.e-25, temperature=1.e4))

local, rates = rh.cloud_rates(wind, s)
print(rates.grow - rates.loss)                       # g/s by stream and shell
print(cloud_ratios.hot_fraction(local, cl)[:, 0, 0]) # hot fraction in each blend
print(law.shares(local)[:, 0, 0])                    # fraction of captured mass
~~~

Here the blends with 1.1% and 1.9% hot mass account for 56% of capture. Both shells are losing cloud mass.

`local.inv_capture` gives inverse cooling times in s⁻¹. Zero means no return. With one mixture these arrays have no leading path axis. These are instantaneous rates before the solver limits donor supply and processes destruction or collisions. Use `wind.transfers(s)` for actual transfers. Supply the same law to [a dimensionless wind](cloud-growth.md) to use its piecewise power-law cooling integral.

## What changes at the head?

Let $v$ be the slip speed and $h_h,h_c$ the hot and cold translational enthalpies per unit mass. With `postshock=True`, the trial hot gas slows by the normal shock factor $b=1/4+3/(4\max[1,\mathcal M^2])$. Its thermal enthalpy increases to $h_2=h_h+(1-b^2)v^2/2$. This conserves hot stagnation enthalpy. Otherwise $b=1$. Separately, `bow_shock=True` changes the exposed area and pressure force. **Omit the shock adjustment if the incident state already includes the shock around the individual cloud.**

Divide the arriving wind and cloud supplies into shares $w_i$ and $c_i$. Each set sums to one. Use any positive fractions, for example `rh.MixingRatios(hot=(.2,.8), cold=(.7,.3))`. For two trial donors at a common pressure, define the hot mass fraction $x_i$ and initial thermal enthalpy $h_i$ of a mixture by

$$
x_i=\frac{f_{\rm cool}w_i}{f_{\rm cool}w_i+f_{\rm mix}c_i\sqrt{h_2/h_c}},\qquad
h_i=x_i h_2+(1-x_i)h_c+\tfrac12 x_i(1-x_i)(b v)^2.
$$

In a radiating wind `postshock=True` requires `slip_heat=1.`. For the equilibrium cooling calculation the mixed gas still carries kinetic energy $(x_i b v)^2/2$ per gram. At fixed $x_i$ the shock raises $h_i$ for supersonic slip. Capture can improve because the hotter donor gets a *smaller* fraction $x_i$. At Mach 6, with $h_h/h_c=100$ and equal weights and coefficients, the incident blend starts at $109.2 h_c$. The shocked donor gives $37.2 h_c$. This difference matters in [cloud calculations](https://arxiv.org/abs/1907.04771) that switch off losses above a specified temperature.

Using $h_2/h_c$ assumes the cloud can compress without heating. By default the mixture cools at ambient thermal pressure. Transmission of a shock into the cloud could alter the mass ratio and pressure. These are hypotheses about unresolved interfaces.

## What if the cloud is supported by turbulence?

The shear timescale argument of [Gronke & Oh (2018, §2)](https://arxiv.org/pdf/1806.02728#page=2) gives a density dependence for the mass supply. Their familiar geometric mean for the temperature follows at equal deposition efficiencies and thermal pressure with a common particle mass.

Random motions can hold the cloud up as it cools. Its thermal enthalpy can then drop by orders of magnitude with little change in its density. Choose which contrast sets the grams of cloud gas per gram of wind in each trial mixture.

| `CloudTail(donor_ratio=...)` | Replace $h_2/h_c$ in $x_i$ by |
|---|---|
| `"enthalpy"` (default) | $h_2/h_c$ |
| `"density"` | Mean cloud density divided by incident wind density |
| `"surface_density"` | Density of the outer cloud layer divided by incident wind density |

Equal ram pressures $\rho_c v_c^2=\rho_h v_h^2$ for two feeds through the same area would give a mass flux ratio $\sqrt{\rho_c/\rho_h}$. For a single cloud layer, equal **thermal** pressures and no shock, all three prescriptions agree. At equal **total** pressure let $p_c$ and $p_h$ be the thermal fractions of that pressure. The density prescription then multiplies the unshocked cloud supply per wind gram by $\sqrt{p_c/p_h}$. For $p_c=0.01$ and $p_h=1$, a mixture with 100 cloud grams per wind gram would have only 10. This can raise the temperature enough to destroy grains during [passage through the hot gas](grain-passage.md).

Both density options fix the supply **before** the optional shock. Each patch still uses its own downstream velocity and enthalpy. The chosen ratio enters the cooling time, ion and grain histories and spectrum of the trial mixture. It leaves the separate [cloud stirring rule](cloud-internal.md) and the resolved drag law unchanged. These are hypotheses about the fluid feeding the surface. The density contrast alone cannot tell us how frequently a parcel crosses it.

## What if the wind hits the cloud at an angle?

For a pressure-supported cooling layer using `EntropyDrive`, see
[the shocked face and the wake](windward-cloud.md). It uses different
areas for the head and tail and limits the mass intercepted by the head.
The following rules describe the ordinary parcel model.

A round head intercepts a range of normal velocities even in a uniform wind. To use geometry to set the spread of mixtures, replace the law in the example with

~~~python
law = CloudTail(postshock=True, bow_shock=True, annuli=8,
                cooling_fraction=.98, shock_pressure=True)
~~~

The fraction of projected area from the rim to incidence angle $\theta$ is $z=\cos^2\theta$. Both donor weights equal the corresponding area fraction. Each patch slows only the normal motion. With $q=\max(1,z\mathcal{M}^2)$, the squared speed ratio and pressure immediately behind the shock are

$$
b^2=1-z\left[1-(1/4+3/(4q))^2\right],\qquad P_2=P_h(5q-1)/4.
$$

With `shock_pressure=True` the trial mixture radiates at $P_2$. This affects its reaction time, density-sensitive lines and grain exposure. It leaves the wind's resolved pressure and the cloud force law unchanged. Try both pressures to measure sensitivity to decompression. Use `cloud_ratios.blends(local, cl)` to get the hot fraction, downstream speed ratio and cooling pressure, and `cloud_ratios.weights(local, law)` for the two donor weights.

For `annuli > 1`, one path accounts for all subsonic normal velocities and the others integrate over the shocked area by Gauss–Legendre quadrature. The default `annuli=1` gives a normal shock. Choose either several annuli or several donor ratios. The angular model treats the projected area distribution as representative of all contacts along the wake. It ignores deflection of the flow around the obstacle and variations in the shape of the bow shock. Sharp transitions in cooling or ion populations can require many more angles. Refine especially when comparing individual lines.

## What moves and radiates?

For each blend, find the [capture and stripping rates](cloud-growth.md#what-sets-the-rates) $G_i,D_i$ as if it occupied the entire surface. Then

$$
G=\sum_i w_iG_i,\qquad D=\sum_i c_i D_i.
$$

Apply the pressure force once using the total $G$. The actual transfer uses the unmodified energy and momentum of both donors. The shock adds no extra heat to the wind budget. Each stream retains one bulk velocity. [Detached gas](stripped-gas.md) can have distinct bulk velocities. `selective_capture` requires a single mixture here.

In `interface_light="path"`, divide the paid prompt heat by captured mass and give each blend its own [cooling spectrum](parcel-cooling.md). For `capture_dust=True` each donor's grains follow the blends that return. All blends in one stream share its resident mass, and all streams share a single diffuse reservoir. The amount in transit is the throughput times the cooling time. Limit that amount jointly and [count sputtering](grain-passage.md) once per sampled gram.

For `capture_nei>0`, the [time-dependent ion calculation](parcel-cooling.md#returning-the-cooled-ions) starts with the full heat of settling onto the cloud, including the final relative motion and any captured eddies, after subtracting internal stirring. The shock then changes the hot fraction only. This more expensive calculation reports the unsampled mass. Each path has its own charges, prompt light and erosion. The receiving cloud gets their total.

## How many blends?

There is no universal width. `MixingRatios.lognormal(sigma, groups)` bins the ratio $w/c$ with standard deviation `sigma` of its natural log. Weighted by cold mass the mean ratio is one. The mean log ratio is $-\sigma^2/2$ for the cold supply and $+\sigma^2/2$ for the wind. Compare one blend and several widths. Double `groups` at fixed width to check the quadrature, especially if some paths stall. Increasing the number of mixtures costs more cooling integrals but adds no advected columns.

A small fraction of the mass can supply most of the X-rays. To resolve those rare mixtures, try

~~~python
ratios = rh.MixingRatios.lognormal(sigma=1.3, groups=16, stretch=1.5)
~~~

The physical distribution stays fixed. With $n$ groups, the internal boundaries in $\ln(w/c)$ are $\sigma\,s\,\Phi^{-1}(i/n)$ for $0<i<n$. Here $\Phi$ is the standard normal cumulative distribution and $s$ is `stretch` (default 1). Both donor masses are integrated over each bin, including the tails to infinity. Increasing $s$ improves sampling of extreme ratios at the expense of resolution near the center. Check the line powers as well as the mass rates when refining. Values of $s$ must be positive and finite. The constructor rejects bins too small to represent in double precision.

A useful diagnostic is the wind fraction $F_w=\sum w_i$ in paths with positive inverse cooling time, and the corresponding cloud fraction $F_c=\sum c_i$. Write $S$ for the capture area, $A$ for the projected head area, $v_t$ for the cloud-scale stirring speed and $\chi=\rho_c/\rho_h$. The law caps the influx speed at the diffuse sound speed $c_h$. When some paths stall and $v_t>0$, this bounds the instantaneous ratio of gross transfers by

$$
\frac{G}{D} \le \frac{S}{4 A}\frac{f_{\rm cool}c_h}{f_{\rm mix}\sqrt{\chi}\,v_t}\,
                    \frac{F_w}{1-F_c}.
$$

A value below one requires net loss at that instant. Growth later is possible as the slip, temperature and surface evolve. If gradual dissipation of the relative motion could reopen some paths, check the [shortest possible cooling time](cooling-bounds.md).
