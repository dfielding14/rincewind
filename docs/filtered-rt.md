[Turbulent heat transport](turbulence.md) · [Implementation](../rincewind/filtered_rt.py) · [Analytic tests](../tests/test_filtered_rt.py)

# Rayleigh–Taylor growth at a prescribed scale

The default local growth rate can increase as the mesh sharpens a density jump or a numerical pressure dip. To estimate the acceleration and density contrast over a fixed fraction of the radius, set `Turbulence(rt_scale=0.003)` in Python or add `--rt-scale 0.003` to `--turbulence`. Zero selects the original local estimate. This option changes only the production rate of turbulent Mach number squared $X$. It does not smooth the gas state, change the shock guard or prescribe a minimum diffusivity.

## Physical choice

[Duffell (2016), equations 23–26](https://arxiv.org/pdf/1504.02200#page=4) estimates a growth frequency from the acceleration, Atwood number and width of a mixing layer. Replacing that width by the thickness of a numerically broadened contact can make the frequency depend on grid spacing. Here we prescribe a sampling length $\ell=f r$, where $f$ is `rt_scale`, independently of the eddy length used for transport and the acoustic cap.

Let $s=\ln(r/r_0)$ for any reference radius $r_0$. For $U=\rho$ or $P$, define inner and outer means

$$
 U_\pm(s)=\int_0^\infty e^{-z}U(s\pm f z)\,dz,\qquad
 \bar U=(U_++U_-)/2,\qquad
 \partial_r\bar U=\frac{U_+-U_-}{2\ell}.
$$

The weighting is per unit log radius. The e-folding distances in radius are approximately $\ell$ for small $f$. The signed Atwood number $\mathcal A_f$ and outward pressure acceleration $g_f$ give the uncapped frequency

$$
\mathcal A_f=\frac{\rho_+-\rho_-}{\rho_++\rho_-},\qquad
g_f=-\frac{\partial_r\bar P}{\bar\rho},\qquad
\Gamma_f=\sqrt{\max(0,g_f\mathcal A_f/\ell)}
=\frac{\sqrt{\max(0,-\partial_r\bar P\,\partial_r\bar\rho)}}{\bar\rho}.
$$

Both gradients retain their signs during averaging. A pressure dip narrower than $\ell$ contributes two opposing slopes. An isobaric jump gives zero, and the formula approaches the local continuum estimate for slowly varying fields far from a guard. The code applies the same acoustic cap and pressure roundoff threshold as the local model. The capped result is `turbulent_growth_rate`.

## Mesh and boundaries

Interpolate each field linearly in $s$ between eligible cell centers. At either end of a connected interval, continue the endpoint value as a constant. The gradient contribution from beyond that end is zero. A single blocked cell isolates the two sides completely. This prescription attenuates both gradients in short intervals.

For the inner log-radius slope $q_i^-=(U_i-U_{-,i})/f$ the exact update is

$$
q_i^-=a\,q_{i-1}^-+(1-a)\frac{U_i-U_{i-1}}{s_i-s_{i-1}},\qquad
a=\exp[-(s_i-s_{i-1})/f].
$$

Reverse the sweep for $q_i^+=(U_{+,i}-U_i)/f$, keeping the same outward difference. Reset the slope to zero at a blocked face. Two parallel prefix sums evaluate these recurrences with linear work and memory. The calculation uses actual center spacings, including on the moving grid. For $f$ much smaller than a cell spacing it averages the two signed slopes before forming their product. This can differ from the default discrete average of two frequencies.

## Controlled refinement tests

The [contact test](../tests/test_filtered_rt.py) uses a density ramp from 1 to 4 centered on $r_c=2$, with half-width $h$ in log radius. The pressure is continuous with $dP/ds=-g r_c\rho_{\rm side}$ on each side, with $g=0.5$. For $f=0.01$, the limiting central frequency is $\sqrt{g(4-1)/[(4+1)f r_c]}=\sqrt{15}$. Both $X$ and the seed are zero to expose the uncapped frequencies. Only the cells bracketing the center move.

| $h/f$ | Local $\Gamma(r_c)$ | Filtered $\Gamma_f(r_c)$ |
| ---: | ---: | ---: |
| 0.1000 | 11.617 | 3.778 |
| 0.0500 | 16.430 | 3.825 |
| 0.0250 | 23.237 | 3.849 |
| 0.0125 | 32.863 | 3.861 |

In a second test, a one-cell density spike from 1 to 2 coincides with a pressure dip from 3 to 2. Halving its log-radius half-width from $0.02f$ to $0.01f$ reduces the peak filtered frequency from 0.971 to 0.493. The local peak rises from 2500 to 5000. These tests isolate the driver on prescribed profiles.

## Interpreting a wind run

**The filter and its width are uncalibrated.** A trial $f=0.003$ is close to $\sqrt{\mathrm{seed}}$ at the default seed. Hold $f$ fixed during mesh refinement, then vary it independently. Compare $f r$ with the center spacing, the thickness of the cold gas and the width of the eligible region. Check the integrated heat and radiative losses as well as the local frequency.

Filtering may suppress a real density inversion in a very thin shell. It can also combine pressure and density gradients at different radii, giving growth where the local gradients alone would give none. The result remains sensitive to which parts of the layer the guard admits. Convergence of the prescribed-profile tests does not establish convergence or physical accuracy of the coupled wind. [Müller et al. (2018)](https://arxiv.org/abs/1803.03388) found limitations of a mixing-length description even in multidimensional supernova calculations.
