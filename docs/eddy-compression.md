[Cooling layers](layer-entropy.md) · [Windward clouds](windward-cloud.md) · [Tests](../tests/test_eddy_compression.py)

# Can cloud eddies retain the work of compression?

A shock in the wind raises the pressure on part of a cloud. The cooling layer may encounter a compressed surface long before the bulk of the cloud adjusts. The default `EntropyDrive()` caps the random velocity variance at the value in the uncompressed face. If compression takes less than an eddy decay time, work can increase the random motions. Test this case by setting

~~~python
from rincewind import radhydro as rh

drive = rh.EntropyDrive(reversible_compression=True)
~~~

Pass `shear_drive=drive` to the same `rh.Medium` as in the [windward example](windward-cloud.md). The option changes the cold boundary of the supported layer. **It assumes a reservoir already compressed to the local pressure.** The wind still pays for random enthalpy carried into the cloud by newly captured gas. Work on the original cloud material needs a separate estimate.

## Pressure at the cloud face

Take the original participating face density $\rho_0$, thermal pressure per mass $\theta_0$ and one-dimensional velocity variance $S_0$. For total layer pressure $P$, write $p=P/\rho_0$. If $p\le\theta_0+S_0$, keep the default prescription. Otherwise hold the temperature and charge distribution fixed at the two ends of compression. Treat the random motions as isotropic, with adiabatic index $5/3$. The density ratio $y$ and required variance $S_a$ satisfy
$$
\theta_0 y+S_0 y^{5/3}=p,\qquad S_a=S_0 y^{2/3}.
$$
The left side increases with density. The solver interpolates between the pure thermal and pure random pressure limits and takes three Newton steps in $y^{1/3}$. It recovers the density from the final pressure. The equilibrium cooling table may give a different particle count at the same gas temperature. Its boundary density then differs from $y\rho_0$.

The hot wind can deliver a finite random enthalpy $5S_h/2$ per gram. **If $S_a>S_h$, that patch takes up no wind.** Clipping the required variance would imply a sink of random energy during compression. For $S_h\ge S_0>0$ the largest allowed pressure is
$$
P_{\max}=\rho_0(\theta_0+S_h)(S_h/S_0)^{3/2}.
$$
If $S_h<S_0$, every increase above the original total pressure fails this test. Both threshold comparisons have a relative tolerance of $10^{-12}$. Even with stronger random motions in the layer, the original face limits the circulation of gas in both directions. If only some of the shocked patches pass, increase the number of annuli to check sensitivity to the sharp pressure cutoff.

## How much work is needed?

For a wind `w` and a state `state`, compare the reversible estimate with the wind's actual uptake on each patch.

~~~python
import numpy as np
from rincewind import cloud_ratios
from rincewind.radhydro import entropy_drive

cfg = w.options.medium
s, rates = rh.cloud_rates(w, state)
blend = cloud_ratios.blends(s, cfg.clouds)
P, Sc, Sh = entropy_drive.edges(cfg, s, blend)
p = P / s.cold_pressure * s.temperature
cost = entropy_drive.compression_work(p, s.temperature, s.face_variance, Sh)
mass = rates.grow
if cfg.clouds.law.n_paths > 1:
    mass = mass * cfg.clouds.law.shares(s)
fraction = np.where(blend.hot > 0., blend.hot, 1.)
resident = mass * (1. / fraction - 1.)
fresh_power = resident * cost["piston"]
~~~

Use positive donor fractions `blend.hot` for this calculation. The arrays have axes stream and cell, with a leading patch axis for multiple paths. `allowed` tests the wind variance ceiling during compression. The diagnostic returns the **required** state even if that test fails or the option is off. With no pressure rise it returns unit density ratio, the original variance and zero work. Other conditions can prevent uptake on an allowed patch.

| Field | Meaning per gram of resident cloud material |
|---|---|
| `ratio`, `variance` | $y$ and $S_a$ |
| `stored` | Increase in random kinetic energy $\Delta K=3(S_a-S_0)/2$ |
| `slow` | Work during slow compression with isothermal gas, $\theta_0\ln y+\Delta K$ |
| `piston` | Work at constant final pressure, $p(1-1/y)$ |
| `directed` | Bulk kinetic energy behind a transmitted shock, $(p-\theta_0-S_0)(1-1/y)/2$ |
| `loss` | Piston work less directed energy and stored random energy |

Work and energy are in erg/g. For a steady radiative shock, momentum conservation gives the incident speed squared $(p-\theta_0-S_0)/(1-1/y)$. The shock interpretation requires supersonic entry and time to cool to the assumed final state. The predicted loss is at least $\theta_0\ln y$. Indeed, pressure is convex in specific volume, so the trapezoid with the two endpoint pressures overestimates the slow work. Subtract $\Delta K$ from both sides.

For example, set $\theta_0=S_0=10^{12}$ erg/g and $p=40\theta_0$. Then $y=8$ and $S_a=4S_0$. Per gram of compressed gas the piston supplies $35S_0$, of which $16.625S_0$ is directed motion, $4.5S_0$ remains in eddies and $13.875S_0$ must leave as heat.

**Choose the mass that actually undergoes compression.** A resident pool of mass $M$ costs $M$ times the specific work once, provided it remains under pressure. If fresh uncompressed material replaces it on every crossing, `fresh_power` gives the corresponding piston work rate in erg/s. Check the available mass, normal impulse, power and age of the pressurized region. The live calculation neither evolves its formation nor deducts this work from wind drag. It also omits this shock's cooling radiation. Closure of the wind's energy accounts alone cannot establish that the reservoir exists or that repeated compression is affordable.

## Bounds on other head shapes

The [windward bounds](windward-cloud.md) still apply at fixed projected and exposed area. The original face limits the return flux, and the hot donor still bounds shear stress. The incident wind and sound speed limits are unchanged. On permitted patches the assigned cold variance cannot decrease with external pressure. Before compression it grows up to the original variance or the wind ceiling. During compression it rises with $y$. If the ceiling is exceeded, that patch contributes zero. The net mechanical energy per captured gram,
$$
\tfrac52(\theta_h-\theta_0+S_h-S_c)+\tfrac12 u^2,
$$
uses the incident wind's $\theta_h$ and slip $u$ and is at most its ambient value. Multiplying that value by the uptake bound therefore also bounds incoming mechanical power. This power excludes chemical binding and work on the resident reservoir.
