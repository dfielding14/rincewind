[Rincewind](../README.md) · [Manual](README.md)

# What rate does a blue absorption wing measure?

A cloud pulse can leave the launch region and still produce a blue wing. Even with a perfect column measurement, the inferred rate then stays positive while the current launch rate can be zero. In a spherical wind the ideal central sightline combines the instantaneous outflow at **all** radii, with weight $R_0\,dr/r^2$.

This page derives the spherical estimate for one cloud population. For a changing area or multiple cloud speeds, see [projection assumptions and examples](projections.md).

[Xu, Fielding et al. (2026), §II.3](https://arxiv.org/html/2605.01105v1#S2.SS3) fit three summaries of the cool hydrogen column profile in a steady wind model. Their Eq. 1 estimates outflow rates from the full profile. Use [inference.py](../rincewind/inference.py) to make both measurements in a time-dependent [cloud run](multiphase.md) and compare with its actual radial flow.

## Compare the same snapshot and spectrum

Given a coupled run, choose the physical scales, a velocity window and an assumed radius. The numbers here illustrate the interface. Replace them with values appropriate to the wind and tracer.

~~~python
import numpy as np
from rincewind.absorption import SI_II_1260, absorption
from rincewind.inference import profile_summary, snapshot_rates, thin_shell_rates
from rincewind.observables import Units

units = Units(length_kpc=10., velocity_kms=300., mass_msun=1.e9)
edges = np.arange(-1500., 501., 2.)
R0 = .2  # kpc
frame = -1
spec = absorption(run, edges, units=units, frame=frame, line=SI_II_1260,
                  ion_per_h=1.e-6, sigma_cl_kms=30.)
y = spec["dnh_dv"]
print(profile_summary(edges, y))
estimate = thin_shell_rates(edges, y, radius_kpc=R0)
truth = snapshot_rates(run, units=units, frame=frame, radius_kpc=R0)
print("From the column", estimate)
print("Ideal central ray", truth["projected"])
print("Radius in kpc", truth["radius_kpc"])
print("Local mass flux in solar masses per year", truth["local"]["mdot_msun_yr"])
~~~

Supply ascending velocity edges in km/s and one finite, nonnegative bin average $y=dN_{\rm H}/dv$ in cm$^{-2}$ per km/s. Observations require an independent determination of total hydrogen column, including ionization, abundance, covering and saturation corrections as appropriate. The [absorption model](absorption.md) supplies the true column with the tracer's thermal and turbulent broadening before instrumental smoothing. Do not pass normalized flux or an ionic column as $y$.

## Measure the blue wing

Only the portion of the supplied window with $v<0$ contributes. A bin straddling zero keeps its height and is clipped at zero. Place an edge at zero when possible. `profile_summary` returns the following.

| Key | Meaning |
|---|---|
| `nh_blue` | Integral of the histogram in cm$^{-2}$ |
| `mode_kms` | Signed midpoint of the tallest bin or contiguous plateau of tallest bins |
| `hwhm_kms` | Positive distance from the mode to the first half-height crossing toward more negative velocities, linearly interpolated between bin centers |
| `n_peaks` | Number of local maxima, including one-sided maxima at the window edges |
| `n_modes` | Number of separate peaks tied for tallest within a relative tolerance of $10^{-12}$ |
| `n_halfmax` | Number of disjoint groups of bins strictly above half the maximum |
| `mode_at_edge` | A tallest bin touches either end of the selected interval, including a cut at systemic velocity |
| `blue_truncated` | The bluest bin is still above half the global maximum |

With no blue column or multiple tied modes, both velocities are `NaN`. With a unique peak but no blue crossing, only the width is `NaN`. A separate fast component can set `blue_truncated` while the dominant peak still has a measurable width. The width excludes such detached components. The column and rate integrals include them. Peak counts have no noise threshold. A wing below half-height outside the window can contribute substantially to the kinetic rate without triggering a flag. Widen the window and refine the bins to check convergence.

## From column to rates

Write $u=-v$ on the blue side. `thin_shell_rates` implements

$$
(\widehat{\dot M},\,\widehat{\dot p},\,\widehat{\dot E}_k)
=\Omega R_0\,\frac{m_p}{X}
\int_{v<0} (u,\,u^2,\,u^3/2)\,\frac{dN_{\rm H}}{dv}\,dv .
$$

This assigns gas at speed $u$ the area $\Omega R_0^2$ and flow time $R_0/u$. The polynomial moments are exact for a constant column density per unit velocity within each bin. A coarse bin can therefore introduce a spurious velocity spread. The three profile summaries alone do not determine these moments.

The keys are `mdot_msun_yr` (solar masses per Julian year), `pdot_dyn` (dyn) and `edot_erg_s` (erg/s). Supply `radius_kpc` explicitly. Xu et al. take $R_0=2r_{50}$, twice the UV half-light radius. `omega` defaults to $4\pi$ sr. A smaller solid angle selects a sector at the same density. The sightline column must represent that sector, including any uncovered part of the source. Multiplying the area-averaged column by the sightline covering fraction again counts that reduction twice.

The hydrogen mass fraction `X=.75` matches the absorption default. For a gas mass per H nucleus of $1.4m_p$, use `X=1/1.4` in both functions. The thermal mean particle mass in the absorption calculation is a separate parameter.

## What to compare with the model

`snapshot_rates` uses the shell-averaged cold density $\rho_c=M_c/V$ and $u=\max(v_c,0)$. Its `local` arrays give the advective rates $\mathbf F(r)=\Omega r^2\rho_c(u,u^2,u^3/2)$ at the mesh centers. They represent flow through stationary spheres at the instant of the snapshot. Infall, enthalpy, pressure forces, gravity and hot gas are excluded.

For a central near-side ray with radial bulk velocities, no broadening and complete velocity coverage, $dN_{\rm H}=X\rho_c\,dr/m_p$. Substitution gives the scalar rates in `projected`,

$$
\widehat{\mathbf F}_{\rm ideal}
=R_0\int_{\rm mesh}\mathbf F(r)\,\frac{dr}{r^2}
= R_0\sum_i \mathbf F(r_i)\frac{\Delta r_i}{r_i^2}.
$$

The $r^2$ cancels analytically inside each cell for piecewise constant density and speed. The sum stays finite for a mesh starting at zero. `radius_kpc` sets $R_0$ and never cuts off the integral. No monotonic relation between radius and velocity is required. The integral is unnormalized.

- For a constant rate $\mathbf F_*$ between $R_{\rm in}>0$ and $R_{\rm out}$ and zero elsewhere, the estimate is $\mathbf F_* R_0(1/R_{\rm in}-1/R_{\rm out})$. At $R_0=R_{\rm in}$ it approaches $\mathbf F_*$ as $R_{\rm out}$ increases.
- For a detached thin pulse of fixed mass $M$ in the selected solid angle, radius $r_p$ and speed $u_p$, the inferred mass rate is approximately $R_0 M u_p/r_p^2$. It decreases as the pulse moves out even at constant speed.

[Li et al. (2026)](https://arxiv.org/abs/2603.06546) find that random cloud motions substantially affect UV profiles. For one fast component at $u$ with Gaussian broadening of variance $\sigma^2\ll u^2$, negligible column crosses zero. The first moment is unchanged, the second gains $\sigma^2$ and the third gains $3u\sigma^2$. With slow or infalling gas, some column can cross zero and bias even the mass estimate. An offset ray or extended source also changes the path length and projected speeds. These effects can separate `estimate` from `projected`. Agreement between the two still leaves the radial distribution of the flux undetermined.

[Analytic tests](../tests/test_inference.py) check the finite radial extent of a steady wind, a detached pulse, the effect of dispersion and ambiguous blue wings.
