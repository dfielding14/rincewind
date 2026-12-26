[Manual](README.md) · [Flow tubes](geometry.md) · [Cold clouds](multiphase.md)

# Which spectra can I predict from a flow tube?

The area $A(r)$ sets a cell's volume $V=\int A\,dr$ and center $r_i=\int rA\,dr/V$. This is enough to calculate intrinsic emission and local flow rates. For a sightline, we also need to know where the gas lies on the sky and which way it moves. Even a constant solid angle smaller than $4\pi$ could describe one cone or two opposite cones.

| Observable | Full sphere | Flow tube |
| --- | --- | --- |
| [Intrinsic emission](emission.md) per cell | `shell_luminosity` | `shell_luminosity` |
| Emission in annuli and velocity bins | `emission` | Requires a spatial model and viewing angle |
| [Ionizing starlight](radiation-axis.md) | Point source or [distributed light](radiation-clouds.md) | Direct light along the central ray from a point source |
| [Absorption](absorption.md) | Central or offset ray, or centered disk, with optional far side | Central near-side ray with `view="axis"` |
| [Local and inferred rates](inference.md) | `snapshot_rates`, optionally for a sector | `snapshot_rates` with `view="axis"` and an explicit `omega` |

`view="axis"` assumes a point source and a straight ray toward the observer that stays inside the flow. The ray samples each cell's mean concentration of clouds over a path of length $\Delta r$. Bulk velocities are aligned with the ray, so an outward speed $u$ gives a Doppler shift $-u$. The model assumes clouds are small compared with the local tube width. An offset ray, a source disk or a far-side contribution would require more information. The code rejects those choices for tubes.

## Compare the power, column and rate

```python
import numpy as np
from rincewind.absorption import SI_II_1260, absorption
from rincewind.clouds import Clouds
from rincewind.emission import shell_luminosity
from rincewind.geometry import Flared
from rincewind.inference import snapshot_rates, thin_shell_rates
from rincewind.observables import Units
from rincewind.wind import simulate

tube = Flared(.04, .2, omega=2.)
clouds = Clouds(.002, .3, 1.e-7, .0025)
run = simulate(geometry=tube, clouds=clouds, rho0=.01, n=32, end=.006, frames=2)
units = Units(length_kpc=1., velocity_kms=230., mass_msun=1.e7)
v = np.arange(-3000., 301., 10.)

L = shell_luminosity(run, units=units)
a = absorption(run, v, units=units, line=SI_II_1260, ion_per_h=3.e-6, view="axis")
print("Total instantaneous mixing power in erg/s", L[0].sum())
print("Hydrogen column in cm^-2", a["nh"])

R0 = .05  # kpc
r0 = R0 / units.length_kpc
omega = tube.area(r0) / r0**2
bulk = snapshot_rates(run, units=units, radius_kpc=R0, omega=omega, view="axis")
estimate = thin_shell_rates(v, a["dnh_dv"], radius_kpc=R0, omega=omega)
print("Local solar masses per year", bulk["local"]["mdot_msun_yr"])
print("Ideal axial estimate", bulk["projected"]["mdot_msun_yr"])
print("From the binned, broadened column", estimate["mdot_msun_yr"])
```

These scales and the ion abundance are illustrative. The rows of `L` give mixing, hot and cold power in erg/s. The defaults select only mixing. See [emission](emission.md) for line fractions and cold emissivity. All powers are totals within the simulated volume.

## What angle goes into the rate?

The example assigns the thin shell the actual tube area at the assumed radius $R_0$. Another choice of solid angle $\Omega_{\rm est}$ scales both column-based estimates in direct proportion. It leaves the local rates of the tube unchanged. No single choice of angle accounts for the radial variation of $A(r)/r^2$.

For cell $i$ and cloud class $k$, let $\rho_{ik}=M_{ik}/V_i$ and $u_{ik}=\max(v_{ik},0)$. In consistent physical units the local mass, momentum and kinetic energy rates and the ideal central-ray estimate are

$$
\mathbf F_i=A(r_i)\sum_k\rho_{ik}(u_{ik},u_{ik}^2,u_{ik}^3/2),
\qquad
\widehat{\mathbf F}=\Omega_{\rm est}R_0\sum_i\mathbf F_i\frac{\Delta r_i}{A(r_i)} .
$$

The second sum follows by integrating the mass density along the ray. It is exact for constant density and speed per class within each cell and excludes broadening. In a spherical run `omega` selects a sector for both outputs, giving $A(r_i)=\Omega_{\rm est} r_i^2$ and the familiar weight $R_0\Delta r_i/r_i^2$.

## Multiple cloud classes

Two equal masses moving at equal speeds in opposite directions have zero total momentum. They still contribute at different Doppler shifts and give a positive outward mass flux. The spectral and rate functions read `cold_classes` when present. They use the current mass, count and speed of each [launch class](cloud-sizes.md) with no additional weighting by its launch fraction.

- Absorption adds column and expected encounters from all classes. It sums their effective optical depths **on each ray**, computes the transmitted fraction, then averages over the source.
- Emission computes mixing power and cloud speed separately for each class. It counts the diffuse hot power only once.
- The rate calculation selects outward velocities before summing their moments.

At a common cloud density, cross section per cloud scales as $m^{2/3}$. This function is concave. Replacing all individual masses $m$ by their number-weighted mean therefore overestimates the encounter count when sizes differ, even though it preserves the total hydrogen column.

To inspect one frame, use `s = snapshot(run, cloud_class="all")` from `rincewind.observables`. Then `s.radius` and `s.vc` have shape `(class, cell)` in code units. For one class use a zero-based index, e.g. `snapshot(run, cloud_class=0)`. You can supply `ion_per_h`, `mix_fraction`, `mix_velocity` and `cold_emissivity` as scalars, cell arrays or arrays of shape `(class, cell)`.

[Analytic checks](../tests/test_projections.py) include counterflow in a flared tube, saturated absorption across a disk and the emission spectrum of two cloud speeds.
