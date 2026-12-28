# How bright can a cold wind be in [C II]?

A carbon ion can lose its excitation energy in a collision before it radiates.
At high density the power per ion saturates. Compressing a pressure-confined
cloud then increases its luminosity more slowly than a cooling coefficient
per pair of particles would predict.

## Solve one ion first

The 158 μm line of singly ionized carbon connects levels separated by
$E/k_B=91.2$ K. The upper level has twice the statistical weight of the
lower level. With total downward collision rate $D=\sum_a n_a q^a_{10}$,
the upward rate is $U=2\exp[-E/(k_B T)]D$. If only a fraction $\beta$
of locally emitted photons escape, balance gives

$$
f_1=\frac{U}{U+D+\beta A},\qquad
L=N_{\rm C^+} f_1\beta A E.
$$

Here $N_{\rm C^+}$ counts ions and $A=2.29\times10^{-6}$ s⁻¹. The approximation
assumes uniform excitation, fast level equilibration and no incoming line
radiation. It permits the number of carbon ions to vary out of equilibrium.

```python
from rincewind.radhydro import cii

T = 100.                          # K
down = cii.collisions(T, ne=.03, nHI=1000., nH2=0.)  # densities in cm^-3
thin = cii.emission(T, down)
cloud = cii.emission(T, down, column=1.e18, sigma=1.e5)
print(thin.power, cloud.power)     # 4.84e-21, 4.03e-21 erg/s per C+
print(cloud.tau, cloud.escape)     # 1.87, 0.65
```

The column is the C⁺ diameter column through a uniform sphere [cm⁻²].
Supply the internal, nonthermal, one-dimensional dispersion in cm/s.
The thermal width is added in quadrature. The solver averages
`sphere_weights` over a Gaussian line profile and solves for the
optical depth and level population together. Trapping increases $f_1$.
In dilute gas almost every collisional excitation still yields an escaping
photon. In dense gas $f_1$ approaches its thermal value and trapping can
greatly reduce the power. Overlapping clouds, velocity gradients, far-IR
pumping, dust absorption of the line and foreground absorption require
more transfer physics.

`collisions` uses the electron and H I fits in
[Goldsmith et al. (2012)](https://arxiv.org/pdf/1209.4536#page=22)
and the two H₂ spin states from
[Wiesenfeld & Goldsmith (2014)](https://arxiv.org/pdf/1312.0282#page=3).
Each rate clamps at its fit limits, respectively 100–20,000 K, 20–2,000 K
and 20–400 K. H₂ counts **molecules**. When testing a molecular fraction,
remove two H nuclei from H I per molecule. The wind's hydrogen network
is atomic. A molecular interpretation needs separate chemistry, heating,
cooling and particle counts.

## Follow the ions in a wind

Use the occupied phase density. A shell-averaged density can underestimate
the cloud collision rate by orders of magnitude. In a wind with a `Medium`
and the elements H, He, C first, C⁺ has ion index 6.

```python
p = wind.phases(state)
net = wind.inputs.plasma
nHI = p["nH"] * p["fractions"][..., 0]
down = cii.collisions(p["temperature"], p["ne"], nHI)
line = cii.emission(p["temperature"], down)
carbon = p["ions"][..., 6] * net.weight[6]      # C+ count after grain depletion
L = carbon * line.power                         # erg/s by shell and phase
```

Inspect temperatures and the fraction of C⁺ outside the collision data's
range. For an unresolved, optically thin source, the beam-averaged column
of excited C⁺ is $W/\mathrm{cii.K\_KMS}=3.07\times10^{15}W$ cm⁻² for
integrated brightness $W$ in K km/s. Since $\beta f_1\le f_1(\beta=1)
\le 2/3$, the required C⁺ column is at least $4.60\times10^{15}W$ cm⁻²
in this model. Apply the same sky beam and velocity cut to data and model.
For a conservative upper bound on the emission in a velocity window,
include every model velocity. [Levy et al. (2023), Appendix A](https://arxiv.org/pdf/2309.15906#page=21)
apply a related estimate to the southern M82 wind.

## Include density effects during evolution

`radhydro.plasma(rates, emission, fine_structure=data)` adds an opt-in,
optically thin correction. Each ion has two or three levels in equilibrium
with electrons, H I and He I. The evolving ion abundances include depletion.
Uniform and layered clouds can also include [line trapping and grain absorption](line-trapping.md)
in their level populations and energy budgets.
The single-ion calculation above is a diagnostic. Its power must **never**
be added to this corrected thermal loss.

Supply temperature-dependent plasma rates and powers down to the lowest
temperature of interest. A 1,000 K table stays clamped below 1,000 K.
Adding excited levels alone cannot extend the recombination or other
cooling rates. See the [small synthetic plasma](../tests/test_radhydro_fine.py)
for a runnable input. In `data`, order transitions as 10, 20, 21, ordered
from the lowest level 0. Order the colliders as electron, H I, He I.

| Array | Shape | Contents |
|---|---|---|
| `T` | temperatures | Initial knots of the plasma grid, in K |
| `index` | ions | Indices into the full ion vector |
| `A`, `dE`, `g` | ions × 3 | Decay rates [s⁻¹], emitted energies [erg], upper/lower weight ratios |
| `k` | temperatures × ions × 3 × 3 | Downward rates per transition and collider [cm³/s] |
| `reference` | temperatures × ions × 3 | Power already in the plasma per ion and collider [erg cm³/s] |

For a two-level ion, zero all entries involving level 2 except $A_{20}=1$ s⁻¹.
That unused level then has zero population. At every step
`fine.radiation` returns the power per ion in each transition and the
reference power per ion. Multiply their difference by the local ion
density to correct the loss per volume. If the plasma table extends
hotter, the correction fades to zero over the last line interval.
A separate CIE cooling curve bypasses the per-ion loss.
Tables per mass density squared for cloud collisions and cooling-flow
initial conditions retain the dilute approximation.
Use [`Medium(capture_lines=True)`](parcel-cooling.md#when-do-collisions-limit-cooling)
to include density-dependent line power in the time it takes mixed gas
to cool back to the cloud temperature.

The supplied references must describe **only these lines**, all below the
first transported band edge. The code checks that enough power remains
for capture binding energy and the transported spectrum. Only the producer
of the original table can identify which part is direct line emission.
For H I and He I, include the matching `cool_H0` and `cool_He0` coefficients.
New downward collision data can improve the emitted powers, but the
subtracted powers must always match the original input. In particular,
[updated O I collision data](https://home.strw.leidenuniv.nl/~moldata/O.html)
can change the [O I] cooling rate appreciably below 1,000 K.
