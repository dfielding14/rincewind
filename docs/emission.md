[Manual](README.md) · [Cloud dynamics](multiphase.md) · [Absorption](absorption.md)

# Emission from a spherical wind

What part of a line comes from gas condensing onto clouds, and where would that light fall on the sky? [`emission`](../rincewind/emission.py) maps one saved frame to annuli and line-of-sight velocity bins. It assumes optically thin, isotropic emission. By default it projects the full cooling power of the mixing layers at the cloud speed. To predict a particular line, supply its share of the cooling power.

For intrinsic power per component and cell, call `shell_luminosity(run, units=units)` from the same module. This works for both spherical winds and flow tubes. Both functions account for multiple cloud classes. See [projection assumptions and examples](projections.md).

```python
import numpy as np
from rincewind.clouds import Clouds
from rincewind.wind import simulate
from rincewind.emission import emission
from rincewind.observables import Units

clouds = Clouds(.002, .3, 1.e-7, .0025)
run = simulate(clouds=clouds, rho0=.01, n=32, end=.006, frames=2)
units = Units(length_kpc=1., velocity_kms=230., mass_msun=1.e7)
b = np.r_[0., np.geomspace(.01, 3., 20)]
v = np.linspace(-800., 800., 81)
out = emission(run, b, v, units=units, mix_fraction=.01, sigma_kms=20.)
print("Captured luminosity in erg/s", out["luminosity"].sum())
print("Luminosity outside the velocity window", out["outside_velocity"].sum())
```

The 1% fraction and dispersion illustrate the inputs. They carry no calibration for a specific ion. The same call accepts an archive opened with `np.load`. Select a stored time with `frame` (default `-1`). Built-in [cloud prescriptions](cloud-api.md) are read from the archive. For a custom prescription, pass the original `Clouds` object as `model=clouds`.

## Set the power and velocity of each component

`Units` gives the length $\ell_0$, speed $u_0$ and mass $M_0$ of **one code unit**. In cgs the power unit is $L_0=M_0u_0^3/\ell_0$. In [halo runs](physics.md), $\ell_0=R_\star$, $u_0=v_{\rm circ}$ and $M_0=\ell_0^2u_0^3/\Lambda(T_{\rm vir})$ when the physical cooling coefficient multiplies **mass** density squared.

Take gas density $\rho$, thermal pressure $P$, shell volume $V$, bulk speeds $v_h,v_c$, cold mass $M$ and cloud temperature $T_c$ from the selected frame in code units. Set $T_h=P/\rho$ and let $G$ be the gross condensation rate from the chosen law. The component powers in erg/s are

$$
\begin{aligned}
L_{\rm mix} &= f_m L_0 G\left[\frac{\gamma}{\gamma-1}(T_h-T_c)+\frac{(v_h-v_c)^2}{2}+k\right],\\
L_{\rm hot} &= f_h L_0 V\rho^2\Lambda(T_h),\\
L_{\rm cold} &= j_c \ell_0^3 M T_c/P_c .
\end{aligned}
$$

Normally $k=0$ and $P_c=P$. In [winds with turbulent pressure](cascade.md), condensation radiates the specific turbulent energy $k$ carried by the condensing gas. The calculation of $G$ uses any saved wake parameters. With turbulent confinement enabled the cloud pressure is $P_c=P+2\rho k/3$.

- `mix_fraction` ($f_m$, default 1) selects a share of the instantaneous mixing loss of [Fielding & Bryan (2022), §3](https://doi.org/10.3847/1538-4357/ac2f41). It can be positive even where condensation balances shredding. The archived `mix_radiated` is the time integral over all shells.
- `hot_fraction` ($f_h$, default 0) selects a share of the diffuse cooling loss. It vanishes without cooling or at and below the table cutoff, with a relative tolerance of $10^{-10}$.
- `cold_emissivity` ($j_c$, default 0) is power per **occupied cloud volume** in erg/s/cm³, integrated over all directions. For an emissivity proportional to density squared, evaluate it at internal cloud density $(P_c/T_c) M_0/\ell_0^3$. This is an additional source, such as photoionization. Fixed-temperature clouds have no separate radiative loss in the solver. Avoid counting mixing power again here.

Both fractions are in $[0,1]$ and refer to independent reservoirs. For several lines, keep their summed fractions within each reservoir below or equal to one. [Chen et al., §2 and Appendix A](https://arxiv.org/abs/2510.02443) illustrate how line fractions can depend on gas properties. For a worked example, use [ionized cloud surfaces](radiation-clouds.md) to [predict Hβ](balmer.md).

The diffuse and cold components move with their respective phases. The mixing speed is $(1-w)v_c+w v_h$ with `mix_velocity` $w\in[0,1]$ (default 0). These power and speed parameters accept a scalar or one value per shell.

`sigma_kms` is a Gaussian standard deviation in km/s (default 0). Supply one value, one per shell, or an array of shape `(3, n)` in the order **mix, hot, cold**. To match the [absorption calculation](absorption.md) for a cold line, add the variances $b_{\rm Doppler}^2/2+\sigma_{\rm cl}^2+\sigma_{\rm inst}^2$ and take the square root. The Doppler parameter `b_kms` includes the thermal width. Both the mixing speed and the widths are modeling choices.

## Read the spectrum and spatial profile

Pass increasing edges `impact_edges` in physical kpc and `velocity_edges` in km/s relative to systemic velocity. The result includes both edge arrays and the ordered `components` names.

| Key | Meaning |
| --- | --- |
| `luminosity` | erg/s in each (annulus, velocity) bin |
| `surface_brightness` | Mean in each bin, erg/s/cm²/arcsec² per km/s |
| `spectrum` | erg/s per km/s, summed over the selected annuli |
| `profile` | Mean brightness in each annulus, erg/s/cm²/arcsec², including **all** velocities |
| `shell_luminosity` | Intrinsic erg/s per (component, shell) |
| `component_luminosity` | Captured erg/s per (component, annulus, velocity) |
| `outside_aperture`, `outside_velocity` | Missed erg/s per component, first outside the annuli, then outside the velocity window within the annuli |

Brightness divides luminosity by $4\pi$ times projected area in cm² and converts steradians to square arcseconds. Set `redshift=z` to include $(1+z)^{-4}$ dimming (default $z=0$). For a restricted velocity window, use `out["surface_brightness"] @ np.diff(v)` for the brightness in that window. Check the power budget with

```python
np.testing.assert_allclose(
    out["component_luminosity"].sum(axis=(1, 2))
    + out["outside_aperture"] + out["outside_velocity"],
    out["shell_luminosity"].sum(axis=1),
)
```

## Geometry and limits

Emission is uniform within each shell. At radius $r$ outside a cylinder of projected radius $b$, the fraction of solid angle with $|\cos\theta|<m$ and projected radius greater than $b$ is $\min(m,\sqrt{1-b^2/r^2})$. The code integrates this against $r^2\,dr$ through the shell, convolves with the optional Gaussian and differences the cumulative fractions at the bin edges. Gaussian convolution uses analytic integrals on the linear and constant segments and quadrature on the curved segment.

Both hemispheres contribute symmetrically. Without broadening, a whole shell of speed $u$ has a flat spectrum from $-u$ to $+u$. Near its limb the projected speed tends to zero. A stationary line exactly on a velocity edge splits equally across the edge. [Tests](../tests/test_emission.py) check these limits and compare broadened annuli with independent integration over angle.

[The absorption model](absorption.md) uses the same snapshots and units to study column profiles in the spirit of [Xu, Fielding et al.](https://arxiv.org/abs/2605.01105). The role of velocity dispersion in [Li et al.](https://arxiv.org/abs/2603.06546) motivates varying the line width. This emission calculation omits scattering, extinction, occultation and transfer between sightlines. It cannot produce P-Cygni profiles or distinguish radial inflow from outflow on its own.
