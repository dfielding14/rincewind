[Clouds in a wind](radiating-clouds.md) · [Live H₂](molecular-wind.md)

# Resolve a cloud's illuminated surface

One well-mixed cloud can keep dissociating molecules that would
survive in a shielded core. A thick outer layer can absorb almost
all the ionizing light yet place the emitting gas far too deep.
Check both molecular mass and the *depth* of the emission you care
about when increasing the number of layers.

In `Medium(layers=n)` the outer cloud layers have smaller masses.
Alternatively, supply a tuple of mass fractions from **center to
surface**. The functions in [focus](../rincewind/radhydro/focus.py)
help choose these fractions and move the boundaries between calls
to `advance`. All cells and cloud mass classes share one grid.

## Estimate the initial front depths

Use the number of photons entering a unit of cloud surface per
second. For an isotropic intensity $I$, this is $\pi I$ or one
quarter of the angle-integrated field. The estimate takes the
ionizing and 11.2–13.6 eV fluxes separately.

~~~python
from rincewind.radhydro import focus

fronts = focus.estimate(
    nH=1.07e3, ion_flux=1.59e11, lw_flux=2.15e11,
    alpha_b=6.94e-12, formation=2.44e-17, ion_dust=7.09e-22, lw_dust=7.48e-22,
)
weights = focus.layers(fronts, column=1.2e22, count=12)
~~~

These illustrative rates assume cold gas throughout. The estimated
ionized column is $2.1\times10^{19}$ H nuclei/cm² and the molecular
front is at $8.0\times10^{21}$ H nuclei/cm². Pass `layers=weights`
to `Medium`. Use the **radial** column of the representative
cloud, from surface to center. The conversion to enclosed mass
assumes a uniform sphere. For a plane slab, `focus.cuts(fronts,
column, count)` returns depths in H nuclei/cm² from the face.

For a well-mixed exchange layer of mass fraction $d$, specify both
`skin=d` in `focus.layers` and `exchange_depth=d` in `Medium`.
The last of the requested layers is then the skin. Increasing the
layer count refines only the interior. If the ionization front is
inside the skin, its depth remains unresolved. Changing $d$ also
changes the physical model of exchange.

The estimate treats a thick, one-sided, uniform H slab in equilibrium.
The dusty ionized column is

$$N_+ = \frac{1}{s_i}\ln\left(1 + \frac{s_i F_i}{\alpha_B n_{\rm H}}\right).$$

Here $s_i$ is the flux-weighted dust absorption per H nucleus in
cm², $F_i$ is the ionizing photon flux in cm⁻² s⁻¹ and $\alpha_B$
is the recombination coefficient in cm³/s, excluding recombinations
to the ground state. For a grain formation coefficient $R$ in cm³/s,
the additional atomic column is

$$N_0 = \frac{1}{s}\ln\left(1+
\frac{0.12 F_{\rm LW} e^{-s N_+}}{R n_{\rm H}}
\sum_g w_g \frac{\sigma_g}{\sigma_g+2s}\right).$$

This uses the [thick slab solution](https://arxiv.org/abs/1404.5042)
with the wind's [LW line groups](molecular-wind.md#share-lw-photons).
Here $s$ is the LW dust absorption per H nucleus and $\sigma_g$
is the cross section per molecule. The sum omits transparent groups.
The calculation assumes unfiltered LW light and neglects internal
emission, helium and collisions. These approximations choose the
grid only. The wind still solves its own transfer and chemistry.

Construct `focus.Fronts(ionized, molecular, width)` directly when
a different estimate applies. All values are radial columns in
H nuclei/cm². The estimate above gives $(N_+,N_++N_0,1/s)$.
The grid uses an arctangent and logarithmic tail centered near the
ionization front, plus a smooth step near the molecular transition.
This spacing is empirical. Infinite width or molecular depth
disables the latter term. The default minimum mass per layer is
$10^{-6}$ of the cloud, which limits how shallow a front can be
resolved.

## Move the layers of a live wind

After the [two-shell example](molecular-wind.md#illuminate-a-molecular-cloud),
the following first splits the uniform clouds into eight layers.

~~~python
from rincewind.radhydro import focus

w, s = focus.remap(w, s, 8)
s = w.advance(s, 600*yr)
w, s = focus.adapt(w, s, cell=0, stream=0, width=1.e18)
s = w.advance(s, 700*yr)
print(w.options.medium.layers)
print(w.residuals(s)["h2"]/w.transfers(s)["h2_initial"].sum())
~~~

Choose an occupied cell and cloud stream, indexed from zero.
`adapt` uses its current density profile, integrating H II and
H I + H II along a radius. These give the two front depths for
sharp, ordered fronts. In a partly molecular cloud, integrated
columns can differ greatly from the actual locations. The radial
width of the molecular transition is a required input. To impose
your own mass grid, call `remap(w, s, weights)`.
If you use [line trapping](line-trapping.md) and plan to split
a uniform cloud later, set `line_samples` at construction so
the wind can transfer line photons across multiple layers.

Both functions return a **new wind and state**. They mix each
old layer uniformly in enclosed mass, transferring the overlap
to each new layer. They conserve every ion, molecule and grain
inventory, total cloud enthalpy, internal turbulent energy and,
when it evolves independently, volume. The diffuse gas, bulk
momentum, cumulative budgets and any prescribed skin stay in
place. The instantaneous temperature, pressure and line luminosity
can change when material is mixed. The stored layer photon flux
and reaction rates are interpolated until the next accepted step.
Splitting a layer cannot recover unrecorded structure.

Use `focus.adapt(w, s, cell, width=..., refine=True)` to insert
the proposed boundaries and **keep all the old ones**. This
preserves the thermodynamic and chemical state of each parcel
at that instant. An eight-layer cloud may have up to fifteen
layers after one update. New edges too close to an old boundary
are skipped. This is the safer choice when an overlap would
combine cold material with luminous ionized gas.

Each distinct grid triggers a JAX compilation. Update at chosen
physical times, compare with a fixed grid and try another
representative mass before using the results. To resume, use the
returned wind or rebuild one with its exact
`w.options.medium.layers` and otherwise identical inputs.
To model physical transport within the cloud, specify
[turbulent mixing](cloud-interior.md) separately.

[Tests](../tests/test_focus_grid.py) check transfer, skin isolation,
conservation and restart through an ionizing pulse.

## How many layers?

In a transient test, dust-free H₂ clouds of 0.01, 0.1 and 1 solar
mass started at 100 K and $n_{\rm H}=300$ cm⁻³. They received
$3\times10^9$ ionizing and $5\times10^9$ LW photons/cm²/s
for 100 years. Use the middle cloud's column, a width of 5% of
that column and an initial front estimate from the first 25 years
of light. Three ionizing photons can convert one H₂ into two
protons in this chemistry, giving $N_+=2 F_i t/3$ before losses.
Allow an additional $0.24 F_{\rm LW}t$ atomic nuclei/cm².
These estimates apply only to choosing this test's initial grid.

Largest differences at 100 years across the three masses, relative
to a 96-layer wind with the default spacing, are shown below.

| Grid | Paired H [percentage points] | Hα power [%] | Half-light depth [%] | Time per step [ms] |
|---|---:|---:|---:|---:|
| 12 default | 1.89 | 15.3 | 15.5 | 28 |
| 12 placed initially | 3.50 | 14.2 | 14.1 | 27 |
| 12 repositioned at 50 yr | 0.56 | 5.2 | 5.2 | 28 |
| 8 split into 15 at 50 yr | 0.67 | 9.3 | 9.3 | 23 |
| 64 placed initially | 0.17 | 5.4 | 5.0 | 765 |

Hα includes [case B recombination](https://doi.org/10.1093/mnras/272.1.41)
and [collisional excitation](https://db.chiantidatabase.org/h/h_1.html)
with Lyman-line trapping. The half-light depth is the radial column
inward from the cloud surface enclosing half the Hα power.
Even the two finest grids differ by about 5% in Hα. Repositioning
12 layers changes the largest cloud's Hα abruptly by 18%. Splitting
preserves it to roundoff, but the smallest cloud's Hα is already
24% low just before the split. Using either extreme mass as the
reference for repositioning raises the largest final H₂ error to
1.9 or 4.4 percentage points.

On one CPU the first compilation took about 30 s and a grid
update required another 30 s. Per-layer state storage grows
linearly. The cost of radiation transfer grows roughly as the
**square** of the number of layers because more rays cross more
shells. Check the default grid first. Compare it with a grid
aimed at the relevant fronts, and check intermediate times as
well as the final state. A layer count that resolves a small
transient cloud can miss the molecular interior of a more opaque
cloud entirely.
