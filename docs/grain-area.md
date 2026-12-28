[Dust](dust.md) · [Size transport](../rincewind/dust/grain_area.py) · [Optics](../rincewind/dust/area_optics.py)

# Keeping track of grain area

Two clouds can contain equal masses and numbers of grains yet present different areas to gas and radiation. This matters for hydrogen molecule formation, accretion, collisional cooling and shielding. Reconstructing the area from the mass and count in each bin can also produce a jump in opacity when a population crosses a bin boundary.

```python
from rincewind import dust

model = dust.mixture(net, sizes=8, mixing=True, track_area=True)
gas, grains = dust.seed(model, net, ions)
radius, area = dust.surface(model, grains)
absorption, scattering, transport = dust.opacities(model, grains)
```

Use `Medium(dust=model)` in a [wind](radhydro.md). With this option, `wind.phases(state)["grain_area"]` gives the **geometric projected area** in cm² per cell, phase and size bin. The three optical areas in the example are summed over size and resolved in photon energy. The default model still carries just mass and count.

## Injection

For integer `sizes=K`, each material has $K$ populated bins. The shared boundaries lie at the geometric midpoints of the original log-radius quadrature nodes. The outer limits of the fresh population are 5 and 250 nm. The model adds an empty bin from zero to 5 nm to receive eroded grains. Set `small_bins=2` or larger to subdivide that interval. Read `model.edges` in cm. The last interval also accepts grains that grow beyond 250 nm.

The [MRN size law](https://articles.adsabs.harvard.edu/pdf/1977ApJ...217..425M) gives a simple integral for a bin $[l,h]$ within the populated range,

$$
I_p=\int_l^h a^{p-3.5}\,da=\frac{h^{p-2.5}-l^{p-2.5}}{p-2.5}.
$$

For a material of density $\rho_s$, the count $N$, projected area $A$ and mass $M$ in each bin are proportional to $I_0$, $\pi I_2$ and $4\pi\rho_s I_3/3$. Normalize all three by the same factor to match the available mass of that material. This gives the **same elemental depletion** as the default point samples. It changes the relative weights and the spread of sizes in each bin. To inject grains of definite sizes instead, pass an increasing vector of radii [cm] to `sizes`. Each entry then receives equal mass and lies at its bin's upper edge. This choice requires at least two bins including any optional empty ones.

`dust.grains(model, mass)` uses the seed distribution within each bin. If you supply a third argument of explicit radii, each must lie in its assigned interval. With area tracking, `model.size` contains the upper edge for each cohort. Get the current volume-mean radii from `dust.radius` and the area-weighted radii from `dust.surface`. When reading raw arrays inside the wind solver, pass the grain model to `matter.unpack(net, row, model)` so it can identify the three fields.

## Check a single erosion step

Suppose every grain loses 50 nm of radius. How much dust survives, and how much area can still intercept gas particles? This exercise prescribes a common radius loss for both materials. A thermal or drift history generally gives them different losses.

Use any plasma network with carbon or the constituents of silicate. Start with one gram of a neutral mixture at the network abundances. Enable double precision in JAX to check the elemental budget.

~~~python
import jax
import numpy as np
from rincewind import dust

jax.config.update("jax_enable_x64", True)
model = dust.mixture(net, sizes=8, mixing=True, track_area=True)
ions = np.asarray(net.electrons == 0, dtype=float)
gas, fresh = dust.seed(model, net, ions)
gas, eroded = dust.erode(model, net, gas, fresh, 5.e-6)  # cm

for field in ("mass", "area", "number"):
    fraction = getattr(eroded, field).sum() / getattr(fresh, field).sum()
    print(field, float(fraction))

total = gas @ net.members + dust.solid(model, net, eroded)
np.testing.assert_allclose(total, ions @ net.members, rtol=1.e-12)
~~~

For the injected MRN law, the exact surviving fraction of moment $p$ is

$$
f_p=\frac{\int_{50}^{250}(a-50)^p a^{-3.5}\,da}
          {\int_{5}^{250}a^{p-3.5}\,da},
$$

with radii in nm. The numerator counts only grains initially larger than 50 nm.

| Fraction of initial inventory | Eight populated bins | Exact integral |
| --- | ---: | ---: |
| Mass ($p=3$) | 0.15208 | 0.15201 |
| Projected area ($p=2$) | 0.05241 | 0.05236 |
| Grain count ($p=0$) | 0.003035 | 0.003106 |

The few grains large enough to survive retain 15% of the mass and 5% of the area. The count is sensitive to the distribution of radii near the destruction threshold. The mass and area of grains at that threshold approach zero. To find how much light the survivors absorb, use their wavelength-dependent cross-sections from `dust.opacities(model, eroded)`. Neither geometric area nor mass alone gives the absorption spectrum.

## Changing the grain radii

In a populated bin define the number averages $s=A/(\pi N)$ and $v=3M/(4\pi\rho_s N)$. At fixed $v$ the area is largest when all grains have the same radius, and smallest when the grains are split between the two edges. In particular,

$$
l^2 + (h^2-l^2)\frac{v-l^3}{h^3-l^3} \le s \le v^{2/3}.
$$

Advection of grain mass in the diffuse wind uses its usual limited slope. The mass flux carries the same count and area **per gram of grains in each bin** as the donor cell. This gives first-order transport of the two ratios. Both the outgoing grains and the grains left behind satisfy the inequality. Cloud transport, phase exchange and dissolution also move all three fields together.

For growth and erosion the code needs a distribution of radii within each bin. It fits a quadratic number density to $N$, $s$ and $v$. If that density becomes negative, use the following construction.

1. Start with the [linear reconstruction](dust-evolution.md#mixing-fresh-and-eroded-grains) at the specified $N$ and $v$.
2. Adjust the area by blending with one of the extremal populations in the inequality. Both preserve $N$ and $v$.
3. Blend back some of the quadratic while requiring nonnegative Bernstein coefficients of the smooth component. This keeps its density nonnegative throughout the interval.

In the lowest bin a point at zero radius would disappear even for an infinitesimal negative shift. Redistribute that point and a fraction of the other grains between two radii with the same moments. If grains outgrow the last bin, expand its upper boundary to the smallest radius compatible with the moments. The lower and expanded upper edges then represent the population.

The first radius moment $\langle a\rangle$ of this reconstruction sets the amount of material needed for a radius increase $d$,

$$
\Delta M=\frac{4\pi\rho_s}{3}N
\left(3s d+3\langle a\rangle d^2+d^3\right).
$$

The code limits growth to the available nuclei. It shifts the same distribution by $d$, and integrates the count, area and volume in each receiving bin. Grains reaching zero radius disappear. The gas receives the eroded nuclei as neutrals. Reconstructing the distribution again after each step can alter its shape, especially near complete destruction. Check convergence in both step size and number of bins.

## Light and heat

At setup, fit each single-grain optical cross-section with a linear combination of $1$, $a^2$ and $a^3$. The cross-section of a population then follows from its three additive moments. Require the fit to be positive and reproduce the optical table at shared bin edges. Changing the assignment of grains exactly on a boundary leaves the total optical cross-section unchanged, even in a mixture with other sizes.

The three positive channels are absorption, half the transport scattering and the rest of the scattering. This guarantees $0\le C_{\rm tr}\le 2C_{\rm sca}$, including for backward scattering. In the expanded last bin sample the table at the two endpoint radii. The lowest interval uses constant mass opacity. This can overestimate Rayleigh scattering by very small grains. Increase `small_bins` if those grains matter.

The [charge-dependent model](grain-charge.md) also integrates the cross-section for impacts of positive ions. At a given temperature, ion composition and light field, let $f(a)$ be the enhancement of the impact rate over its geometric value. Fit $a^2 f(a)$ at each interior bin's shared edges and geometric midpoint. Clip the middle coefficient at zero to keep the rate nonnegative. The two outer intervals each have only one shared edge. Use grains at that edge and at a second radius chosen to reproduce their count, area and mass. Adding grains at the edge leaves the second radius and its grain area unchanged. The total ion encounter rate is thus continuous across bin edges. This uses the same charge physics as the ordinary grain model. Increase the number of bins when light strongly suppresses ion capture over a narrow range of radii.

Photoelectric heating and the stopping of energetic electrons still use the area-weighted radius $v/s$ in each bin. These rates can change as grains join a different population. The accuracy of the [underlying optical data](dust-optics.md) and of the charge, sticking and thermal prescriptions remains important.

## Scope and checks

Use this option with transport, layered absorption, scattering, molecular chemistry, carbon uptake, [erosion during capture](grain-passage.md) and [collisions between grains](grain-collisions.md#tracking-grain-area). A wind and its checkpoint must use the same grain model. The [standalone cooling parcel](../rincewind/radhydro/parcel.py) supports fixed area populations and rejects `sputter=True`.

The [transport tests](../tests/test_grain_area.py) check analytic distributions, growth, erosion and elemental return. The [optics tests](../tests/test_area_optics.py) move grains across boundaries and compare FUV absorption with a direct numerical integral. The [wind tests](../tests/test_area_coupled.py) compare H₂ formation in two layers with different areas at fixed mass and count, dissolve clouds, check absorption and scattering depths, and resume a checkpoint. [Capture tests](../tests/test_grain_passage.py) include two-way transfer and sputtering at the surface of a cloud.
