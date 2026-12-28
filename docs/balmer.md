[Manual](README.md) · [Emission](emission.md) · [Hydrogen ionization](radiation-clouds.md) · [Example code](../examples/balmer.py)

# How much of a wind can we see in Hβ?

A wind can contain a lot of cool gas and little Hβ light. Stellar photons have to reach the clouds and ionize them. A finite aperture can miss much of the emitting gas. In the [DUVET survey](https://doi.org/10.1093/mnras/stae2705) the width and brightness of a broad Hβ component help estimate the outflow speed and mass flux. Let’s predict the light before inferring a mass from it.

Run the example from the repository root.

~~~sh
python examples/balmer.py
~~~

It holds the dynamics fixed. A source of stellar radiation with a 40,000 K blackbody spectrum fills the hot injection region. Increase its ionizing photon rate tenfold. Look through a circular aperture of radius 750 pc and keep velocities within 500 km/s of line center.

| Stellar ionizing photons per second | Total cloud Hβ luminosity | Captured fraction |
|---|---:|---:|
| $10^{53}$ | $2.72\times10^{39}$ erg/s | 54% |
| $10^{54}$ | $1.66\times10^{40}$ erg/s | 41% |

Why does the fraction decrease? The smaller photon supply mainly illuminates the nearer clouds. At the higher rate, more light comes from the outer clouds, which project a smaller fraction of their light inside the aperture. Compare the profile and spectrum returned by the example. Increase the aperture to see which velocities come back.

## Close the photon budget

Use [low-density case B](https://pages.astro.umd.edu/~jpha/Lect-2.pdf#page=7) at 10,000 K. In this approximation ionizing photons from recombination are absorbed locally. Count one electron per ionized hydrogen atom. At internal hydrogen density $n_{\rm H}$ and ionized fraction $x$, light per unit occupied volume is

$$
j_\beta=\gamma_\beta n_{\rm H}^2\langle x^2\rangle,\qquad
\gamma_\beta=1.24\times10^{-25}\ {\rm erg\,cm^3\,s^{-1}}.
$$

An opaque cloud can have an ionized skin and a neutral core. Using $\langle x\rangle^2$ underestimates its luminosity. Each class has its own $\langle x^2\rangle$.

What if the gas cools while it is still ionized? The [hydrogen recombination calculation](hydrogen-lines.md) gives temperature-dependent Lyα, Hα, Hβ and Hγ coefficients, with optional proton collisions.

In stationary balance the sum of photoionizations and electron impacts equals the recombination rate. Multiply that sum by $\gamma_\beta/\alpha_B$, where $\alpha_B=2.59\times10^{-13}$ cm³/s. The example verifies that this equals the captured light plus the light missed in position or velocity.

This example changes the recombination coefficient in the clouds only. It ignores dust, Hβ absorption, and light from the disk and hot gas. It assumes a local velocity dispersion of 20 km/s. To compare with data, add the disk spectrum, apply the instrument response and use the observers’ spatial selection and velocity estimator.
