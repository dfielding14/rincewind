[Manual](README.md) · [Hydrogen recombination](hydrogen-lines.md) · [Fine-structure lines](line-trapping.md)

# Does an opaque cloud heat its grains with Lyα?

A photon at the center of the hydrogen Lyα line can scatter millions of
times. Each encounter changes its frequency. In a wing of the line the
photon can travel much farther before it scatters again. The total
distance through the dust determines the chance of grain absorption.

## Follow a photon born inside a cloud

```python
from rincewind.radiation.lyman import sphere

light = sphere(column=1.e20, temperature=1.e4, absorption=.03)
print(light.escape, light.absorbed.sum(), light.converted.sum())
print(light.path.sum(), light.encounters.sum())
```

Supply H I column in cm⁻², temperature in K and **true absorption**
optical depth at 1216 Å, all for a path from the center to the surface.
The source is isotropic and uniform in volume. About 83% of the
photons escape and 17% go into the continuum absorbers. The mean path
is 5.6 cloud radii over 2.7 million resonant interactions.

Multiply the fractions by the intrinsic line power to get erg/s.
For example, at 10,000 K in [low-density case B](https://arxiv.org/pdf/1406.7292#page=6),
roughly 0.68 Lyα photons of 10.2 eV are produced per recombination to
an excited state. [Electron impacts](https://arxiv.org/pdf/2111.13721#page=24)
can add a separate source in warm, partly ionized gas.
If a wind already transports that light in a broad group, **remove
the corresponding power from the group before transferring the line**.
This calculation changes where energy goes. It does not add to gas cooling.

## Move the source to the surface

```python
cloud = dict(column=[2.e21, 7.e19], temperature=[200., 8000.],
             absorption=[.25, .02], edges=[0., .9, 1.], dispersion=3.e5)

for source in ([1., 0.], [0., 1.]):
    light = sphere(**cloud, source=source)
    print(light.escape, light.absorbed)
```

The core extends to 90% of the radius. Give the **increment** in each
column and depth across that layer. Scalars repeat in every layer.
The dispersion is a microscopic one-dimensional rms speed in cm/s.
The cloud's bulk velocity belongs in the subsequent wind transfer.
Supply relative photon rates per layer or set `central=True` for a
point source. The default rate in each layer is proportional to its volume.

| Birthplace | Escape | Absorbed in core | Absorbed in skin |
|---|---:|---:|---:|
| Core | 0.083 | 0.887 | 0.030 |
| Skin | 0.656 | 0.122 | 0.221 |

Sum over **receiving** layers to check the photon budget. Divide each
layer's absorbed power among grains and other continuum absorbers in
proportion to their opacities. Only the portion retained by grains
powers their infrared emission. If there is a small probability
`conversion` of losing Lyα at each hydrogen interaction, the
corresponding power appears in `converted`. For example, collisional
mixing followed by a [two-photon decay](https://arxiv.org/html/2409.19288v2#S2.SS4)
produces other light.

## Would the same cloud be visible at 21 cm?

Consider a uniform sphere with a supplied hydrogen spin temperature
$T_s$ and negligible radio background. A [21 cm measurement](https://arxiv.org/pdf/1807.11497#page=2)
interpreted as optically thin can underestimate its atomic mass.
The ratio of inferred to true mass is the ordinary [sphere escape
probability](radiation-clouds.md) averaged over the intrinsic line
profile. For a radial column $N$ and Doppler width $b$ in km/s, the
radial line depth at velocity $v=bx$ is

$$
\tau_{21}(x)=\frac{N\exp(-x^2)}{1.823\times10^{18}\,T_s\,b\sqrt{\pi}} .
$$

Compare two cloud sizes at fixed density, dust abundance and internal
velocity dispersion. Gauss–Hermite weights integrate the Gaussian
profile. The 21 cm helper takes a **diameter** depth.

```python
import numpy as np
from rincewind.radiation.atoms import K_B, M_H
from rincewind.radiation.clouds import sphere_shielding
from rincewind.radiation.lyman import sphere

T, T_spin, sigma = 210., 210., 3.5e5   # K, K, cm/s
b = np.sqrt(2 * (K_B * T / M_H + sigma**2)) / 1.e5
x, w = np.polynomial.hermite.hermgauss(48)
for size in (1., .1):
    N = 8.8e21 * size
    tau = N * np.exp(-x**2) / (1.823e18 * T_spin * b * np.sqrt(np.pi))
    visible = w @ sphere_shielding(2 * tau) / np.sqrt(np.pi)
    light = sphere(N, T, 6. * size, dispersion=sigma)
    print(size, visible, light.absorbed.sum())
```

At one-tenth the radius, the inferred mass fraction rises from about
41% to 88%. The smaller sphere still absorbs about 90% of its own Lyα.
At fixed total mass, splitting each cloud into 1,000 such spheres
multiplies their total cross section by ten. Foreground gas, overlap
between spheres and the radio background can further reduce the signal.
Relative motion between clouds broadens the observed line without
reducing the optical depth within any one cloud.

## Which photons escape?

The returned `spectrum` gives escaping probabilities per bin of
absolute velocity offset. The two wings are symmetric. To plot one,
divide by twice the bin width and use the midpoints of `speed`
in your chosen velocity units. Integrating both wings gives `escape`.
For intrinsic luminosity $L$ and radius $R$, the steady energy stored
in layer $i$ is $L R\,\mathtt{path}[i]/c$.

The [solver](../rincewind/radiation/lyman.py) uses the
[Eddington and Fokker–Planck approximations](https://arxiv.org/html/2409.19288v2#A1).
Let $r$ be radius in units of $R$ and $x$ the velocity offset in units
of the smallest Doppler width. In a layer of radial thickness $\Delta r$,
write $w=b/b_{\min}$ for the relative Doppler width and
$k=\tau_0 H(a,x/w)/\Delta r$ for the [Voigt line opacity](https://arxiv.org/pdf/1406.7292#page=8).
Set $d=\tau_{\rm abs}/\Delta r$ and $p=\mathtt{conversion}$.
The steady photon density $J$ for a Doppler-broadened source $S$
satisfies

$$
-\frac{1}{r^2}\partial_r\left[\frac{r^2}{3(k+d)}\partial_r J\right]
-\partial_x\left[\frac{(1-p)w^2 k}{2}\partial_x J\right]
+ (d+p k)J = S.
$$

The outward surface flux is $J/2$ in units with $c=1$.
The same face current leaves one cell and enters its neighbor.
There is no current at the center, line center or far edge of the
frequency grid. Check that the last few bins carry negligible light
and repeat with twice as many radial and frequency cells, for example
`samples=(64, 168)`.

## When to use it

Use this as a **static, very opaque cloud** calculation.
Inspect `light.a_tau`, the product of the Voigt parameter and radial
line depth in each layer. Wing diffusion works best well above
$10^3$. Thin emitting skins, strong dust absorption, abrupt changes
in opacity and large velocity gradients can invalidate diffusion even
at large total column. Grid convergence alone cannot test that.
The core and skin example has numerical resolution and photon budget
checks only.
For a transparent line, use [ordinary continuum transfer](radiation-clouds.md).

The [tests](../tests/test_radiation_lyman.py) compare uniform spheres
with [Monte Carlo calculations](https://arxiv.org/pdf/1104.5586#page=16).
At a radial line depth of $10^7$ and absorption depth of 0.05 the
predicted escape is 0.721, compared with 0.720 in the simulations.
At line depth $10^6$ the estimates are 0.817 and 0.803. Relative
errors can be large when almost no light escapes. Other checks use
the dust-free [mean path, scattering count and spectral peaks](https://arxiv.org/pdf/2005.09692#page=8)
and [conversion without dust](https://arxiv.org/pdf/2409.19288#page=9).

The model neglects [atomic recoil](https://arxiv.org/html/2409.19288v2#S2.SS3.SSS3),
which can affect very cold, opaque gas. It omits dust scattering, bulk motion and
external illumination. Photons leaving one cloud can hit another.
[Surface reflection and relative velocities](https://arxiv.org/pdf/astro-ph/0507586#page=10)
can change how much of that incident light reaches the grains.
**Cloud escape alone does not predict wind escape.**
