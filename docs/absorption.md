[Rincewind](../README.md) · [Manual](README.md) · [Cold clouds](multiphase.md)

# Absorption by cold wind clouds

How much column lies at each velocity, and how dark is the line? Those questions have different answers when individual clouds are opaque. [`absorption`](../rincewind/absorption.py) returns both the true velocity-resolved column and the expected transmitted continuum. It uses each shell's current mass, cloud count, velocity, pressure and face positions.

## Compare two lines of Si II

```python
import numpy as np
from rincewind.absorption import SI_II_1260, SI_II_1526, absorption
from rincewind.clouds import Clouds
from rincewind.observables import Units
from rincewind.wind import simulate

model = Clouds(mdot=.002, velocity=.3, mass=1.e-7, temperature=.0025)
run = simulate(clouds=model, rho0=.01, n=32, end=.006, frames=2)
units = Units(length_kpc=1., velocity_kms=230., mass_msun=1.e7)
edges = np.arange(-3000., 301., 10.)
for line in (SI_II_1260, SI_II_1526):
    a = absorption(run, edges, frame=-1, units=units, line=line, ion_per_h=3.e-6,
                   source_radius_kpc=.04, b_turb_kms=10., sigma_cl_kms=30.,
                   sigma_inst_kms=15.)
    print(line.wavelength_angstrom, a["nh"], a["covering"], a["ew_angstrom"])
    print("Fraction of column in window", np.dot(a["dnh_dv"], np.diff(edges))/a["nh"])
```

The scales give the length, speed and mass of **one code unit**. They put these clouds at about $10^4$ K. Choose scales consistent with your cooling normalization and source rates. `ion_per_h` is the number of absorbers in the lower level per H nucleus, including abundance, depletion, ionization and excitation. Supply a scalar or one value per shell. Neither this ratio nor the two random velocity widths is inferred from the solution. The example values are illustrative.

Use `Transition(wavelength_angstrom, oscillator_strength, atomic_mass)` for other isolated lines. Wavelengths are in vacuum and masses in atomic mass units. The presets adopt $f=1.22$ for [1260.42 Å](https://arxiv.org/html/2603.06546v1) and $f=0.133$ for [1526.707 Å](https://academic.oup.com/mnras/article/512/1/811/6536921).

In this short run, $N_{\rm H}\simeq 2.7\times10^{17}$ cm$^{-2}$ and only $0.74\%$ of rays hit a cloud. The equivalent widths are about 1.2 and 0.92 mÅ, respectively. Their ratio is 1.3, well below the optically thin ratio of 6.3 from $f\lambda_0^2$. Even a shallow line can contain saturated clouds.

## Sightlines and outputs

In a sphere the default is a pencil ray from the center toward the observer. `impact_kpc` offsets it in the sky plane. Alternatively, `source_radius_kpc` averages parallel rays over a centered, uniformly bright disk in that plane. `background=True` places the source behind the wind so rays cross both hemispheres. Outgoing gas on the near side has **negative** observed velocity. Only the simulated shells contribute. An open `np.load(...)` archive works in place of `run`.

For a flow tube, specify `view="axis"` for a central near-side ray. Multiple cloud classes contribute at their own speeds. You can also specify `ion_per_h` per class and cell. See [projection assumptions and examples](projections.md).

| Key | Meaning |
| --- | --- |
| `velocity_kms`, `flux` | Bin centers and mean continuum-normalized flux after instrumental smoothing |
| `nh`, `nion` | H nuclei and absorbing ions per cm², averaged over the source and integrated over **all** velocities |
| `dnh_dv`, `dnion_dv` | Intrinsic column per cm² per km/s, averaged in each bin using the **tracer's** line width for both |
| `radius_kpc`, `radius_std_kpc` | Mean and standard deviation of radius weighted by H column in each intrinsic velocity bin, NaN in empty bins |
| `mean_hits`, `covering` | Mean number of clouds intercepted and probability of hitting any cloud, including ion-free ones |
| `b_kms`, `ew_angstrom` | Internal Doppler parameter and rest equivalent width over the supplied velocity window |

## From the snapshot to the spectrum

[Xu, Fielding et al. (2026), Eq. 2](https://arxiv.org/abs/2605.01105) map a monotonic radial flow to column per velocity via $n_{\rm H}/|du/dr|$. Here each path element $dz$ contributes $dN_{\rm H}=X(M/V)dz/m_p$ in physical units, with hydrogen mass fraction `X=.75`. Its velocity is $-uz/r$, where $z$ increases toward the observer. Adding contributions directly handles coasting and reversals. A large `radius_std_kpc` signals that a velocity bin samples many radii.

Xu et al. integrate **blueshifted** H column. For this convention, include zero as a bin edge and sum `(a["dnh_dv"] * np.diff(edges))[edges[1:] <= 0]`. The output `nh` also includes the red side and any column outside the window. Random velocities can put an outgoing cloud on the red side.

[Li et al. (2026), Eq. 6 and Section V.1](https://arxiv.org/abs/2603.06546) use the mean encounter count and distinguish internal and cloud-to-cloud velocities. Here the expected counts along a ray add as $d\lambda=(N/V)\pi R_c^2 dz$, with cloud radius $R_c$ from [pressure balance](multiphase.md). We assume independent Poisson counts and uniform spheres. A random chord has length $2R_c x$ with probability density $2x$ on $[0,1]$. Its mean H column times $d\lambda$ gives exactly $dN_{\rm H}$.

On a single ray, Li et al.'s covering factor is `mean_hits` $=\lambda$, which can exceed one. Here `covering` is the probability $1-e^{-\lambda}$ of at least one hit. Across a disk we area-average these quantities separately.

For a chord with ionic column $N_i$, the Doppler optical depth at velocity offset $w$ is

$$
\tau(w) = \pi r_e c f\lambda_0 N_i\,\frac{e^{-w^2/b^2}}{\sqrt{\pi}\,b},\qquad
b^2 = 2\mu m_p(P/\rho_c)/m_i + b_{\rm turb}^2 .
$$

Here $r_e$ is the classical electron radius, $P/\rho_c$ is in physical speed squared, $m_i$ is the ion mass and `mu=.62` is the mean particle mass in proton masses. The direct transmission averaged over Poisson counts is

$$
F(v) = \exp\left[-\int d\lambda\,\left\langle
1-e^{-\tau(v+uz/r-\delta v)}
\right\rangle_{x,\delta v}\right].
$$

We use isotropic random motions with Gaussian line-of-sight dispersion `sigma_cl_kms`. This differs from Li et al.'s radial random motions off axis. Internal broadening acts on $\tau$, cloud-to-cloud broadening on $1-e^{-\tau}$, and the Gaussian instrument response (`sigma_inst_kms`) on the source-averaged flux. The intrinsic column profiles use Gaussian variance $b^2/2+\sigma_{\rm cl}^2$. For opaque clouds at one projected velocity, the central flux before instrument smoothing approaches `1 - covering`. Across a disk, the uncovered fraction is the **area average** of $e^{-\lambda}$.

## Limits and checks

This calculation is an ensemble mean for dilute, small clouds. Check `cloud_filling` and cloud size relative to radial gradients. It omits diffuse absorbers, cloud clustering, dust, line overlap, damping wings and photons scattered or re-emitted into the aperture. It cannot model Lyα emission or scattering that fills in a resonance line.

Check convergence by doubling `ray_order` (default 8 per disk interval) and `samples_per_b` (default 16 on the internal velocity grid). Disk intervals split at cloud-bearing shell tangencies and refine where projected velocity changes rapidly. Widen the velocity window to check for lost column or equivalent width. The [tests](../tests/test_absorption.py) cover the thin and opaque limits, a projected fast shell, co-moving and reversing flows, and a moving wind grid.
