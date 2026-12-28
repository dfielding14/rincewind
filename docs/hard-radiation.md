[Starburst winds](sarkar.md) · [Radiation transport](radiation.md)

# Where was the light measured?

The hot wind in [Sarkar, Sternberg & Gnat (2022), Figure 3](https://inspirehep.net/files/374e81a7f0f17baa8a4df8145ab785fb#page=7) emits X-rays. At 10 kpc, Rincewind and the published wind with evolving ions give almost identical photon intensities above 739 eV. At the labeled distance of 200 pc, the published intensity is **2.15 times** as large. Try moving the observer through a transparent source while leaving its luminosity fixed.

## Two ways to count photons

An ion can absorb photons from every direction. If $I$ is the photon intensity and $\mu$ is the cosine of the angle with the outward radial direction, define

$$
J=\frac{1}{4\pi}\int I\,d\Omega,\qquad
H=\frac{1}{4\pi}\int \mu I\,d\Omega .
$$

For photon groups $b$ with cross sections $\sigma_b$, the photoionization rate per ion is $4\pi\sum_b J_b\sigma_b$. The net outward photon flux is $4\pi H$. Opposite rays cancel in $H$ at the center. They add in $J$. An isotropic sky in a transparent wind adds only to $J$.

## Start with a uniform ball

Give every unit of volume the same emissivity. Use a radius $R$ of 200 pc and a total photon rate $L$. Each ray reaching the center has crossed a length $R$ of emitting gas. At the surface, one hemisphere is dark. A ray in the other hemisphere has traversed $2R\mu$. Its mean over the full sky is $R/2$.

~~~python
import numpy as np
from rincewind.radiation import thin_moments

pc = 3.08567758149e18
R = 200*pc
L = 1e49                     # photons per second, all directions
r = np.array([0, R, 50*R])
J, H = thin_moments([0, R], [L], r)
unit = L/(4*np.pi*R)**2
print(J/unit)                # about 3, 1.5, 0.00040003
print(H/unit)                # 0, 1, 0.0004
print(J[:2]/(2500*J[-1]))    # about 3.00 and 1.50
~~~

The factor 2500 is $(10\,\mathrm{kpc}/200\,\mathrm{pc})^2$. Keep it fixed even when trying other near radii. The resulting ratio $g$ measures the concentration of the light for a given distant intensity. Far from a compact source, $J$ approaches $H=L/(4\pi r)^2$.

**Try a hollow source.** Replace the edges by `[0.9*R, R]` and leave `[L]` unchanged. Which of the two near observers now sees the brighter sky? Inspect rays nearly tangent to the emitting shell.

## Use an emitting wind

Supply increasing shell edges in cm and one photon rate per shell. For several groups, use an array of shape `(shells, groups)`. The returned moments have units photons cm⁻² s⁻¹ sr⁻¹. Each rate is spread uniformly over the shell volume. A cavity transmits light.

For an isotropic volume emissivity $j(s)$ per steradian at source radius $s$, the function integrates

$$
J(r) = \int_0^\infty j(s)\frac{s}{2r}
       \ln\!\left(\frac{s+r}{|s-r|}\right)ds,
\qquad H(r)=\frac{1}{r^2}\int_0^r j(s)s^2 ds.
$$

At the center, $J=\int j(s)ds$ and $H=0$. Although the logarithm diverges at $s=r$, its integral across a cell is finite. The function integrates through that point analytically. For an absorbing wind, use the [ray calculation](radhydro.md) and keep the attenuated background when computing reaction rates.

## Check the published wind

Sum the five photon groups from 739.21 to 2499.76 eV. Divide each group's integrated energy intensity by its midpoint photon energy. Subtract the incident sky in the same band before computing $g$. The table gives the excess intensity for the [28 Myr comparison wind](sarkar.md). The published numbers were read from the vector curves.

| Calculation with evolving ions and wind light | Near radius [pc] | Near intensity | Intensity at 10 kpc | $g$ |
|---|---:|---:|---:|---:|
| Figure 3 | 200, as labeled | 627,554 | 82.41 | 3.046 |
| Rincewind, 246 shells, resolved rays | 200 | 292,566 | 82.71 | 1.415 |
| Same wind, transparent | 200 | 292,691 | 83.52 | 1.402 |
| Same wind, transparent | 0 | 639,465 | 83.52 | 3.062 |

The published equilibrium wind gives $g=1.354$. In the wind with evolving ions, $g$ jumps from 1.359 to 3.120 between consecutive plotted spectra near 16 Myr, while the distant hard intensity changes by only 0.45%. Here the time comparison ends at 2000 eV because the plotted intermediate spectra lack the last group. The stellar colors give approximate ages.

Three checks help distinguish a change of sample from a change of gas.

- **Turn off wind light.** Six stellar bands centered between 54 and 84 eV are about 1.929 times brighter in the near spectrum with evolving ions than in equilibrium. The stars have the same luminosity. The [authors' public transfer calculation](https://gitlab.com/kartickchsarkar/pluto-neq-radiation/-/blob/d91d76b4a11453e2d781ff25670aef29c702631c/MINEq/selfrad.c) gives 1.929 for the ratio of an inner boundary cell to the cell nearest 200 pc.
- **Hold the gas fixed.** Using the public sweep at 16 Myr, change only the sample from 199.63 to 8.17 pc. The predicted change in $g$ agrees with the published jump to 2.6% root mean square fractional error across 22 consecutive groups. The inner sample is a numerical boundary cell on the inferred grid.
- **[Allow charge exchange to emit](thermal-capture.md).** The wind already includes reactions with neutral H and He. Even assigning all the energy available for prompt radiation from these reactions to hard photons can add at most 0.21 to the near intensity on the reference wind. This bound concerns thermal reactions in the hot gas. Capture at a cold cloud surface requires a separate supply of neutrals.

The evidence favors **different near samples in different energy groups and at different times**. It explains the factor of two without rescaling the luminosity. The [wind with an additional absorber](https://inspirehep.net/files/374e81a7f0f17baa8a4df8145ab785fb#page=14) still shows the surface in several bands. The original recording routine and full density-dependent emission tables remain unverified. A match in $g$ alone does not establish the absolute spectrum or the actual ionizing field everywhere. Save each sample's physical radius and both moments to check these separately.

## What does the distant light rule out?

Across the jump the two excess intensities rise by 257,717 and 0.2634. If a new source supplied both increases, its own contrast would be **391**. Try placing *all* the new emission in the most favorable cell of the proposed grid.

~~~python
import numpy as np
from rincewind.radiation import thin_moments

pc = 3.08567758149e18
R, D = 200*pc, 10000*pc
edge = np.linspace(10*pc, D, 8193)
peak = np.searchsorted(edge, R)-1
Q = np.zeros(edge.size-1)
Q[peak] = 1.e49
J, H = thin_moments(edge, Q, [R, D])
print(J[0]/(2500*J[1]))          # about 3.65
print((4*np.pi*D)**2*H[1])        # 1.e49 photons/s
~~~

Even at the center of this shell $g<3.8$. Move the emitting cell a few parsecs in either direction. The contrast falls. Any superposition of transparent shells has a contrast between the smallest and largest single-shell values. At 10 kpc, conservation requires the entire luminosity to pass through the sphere.

With a diameter column up to $2\times10^{21}$ hydrogen nuclei cm⁻² and the [photoabsorption cross sections](https://www.pa.uky.edu/~verner/photo.html), even the most absorbing ions at fixed opacity leave a distant rise at least 80 times the measured one. A physical change would require other emitters to fade as well. Conservation alone cannot exclude such a redistribution.

The intensity at the surface also matters less for oxygen than one might infer from the jump. At 200 pc, electron collisions ionize O VII about 45 times faster than the reported photon field. At 2 kpc the gas is cooler and photons dominate. In a replay on the published wind profiles, replacing the inner hard intensity by the inferred surface value lowers the O VIII column at 2 kpc by only 1.6% if the near enhancement fades as it does for a finite spherical source. Spreading the enhancement over several kiloparsecs changes the prediction much more. Measure the intermediate field and follow the ion populations with the gas.
