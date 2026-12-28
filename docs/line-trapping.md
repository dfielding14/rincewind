# Where does the energy of an opaque cooling line go?

A trapped photon can excite another ion in the same cloud. A subsequent
collision returns its energy to the gas. A grain can also absorb the
photon and reradiate its energy in the infrared. **Escaping line
luminosity alone can therefore underestimate gas cooling.**

## Use in a wind

Supply [paired fine-structure data](cold-lines.md) for the original plasma
and enable trapping on a `Medium` with clouds. For example,
`line_width=1.e5` adds 1 km/s of internal one-dimensional rms speed.
At `line_width=0.` the width still includes thermal broadening and
any [evolved internal motions](cloud-internal.md). A dispersion in the
velocities of cloud centers broadens the observed spectrum and should
be applied after computing escape. The default `None` keeps the
optically thin thermal treatment. Use non-equilibrium or photoionized
gas. For multiple layers also set `line_samples` as described below.

```python
# Use the actual index of C+ in the network. Here H, He and C come first.
p = wind.phases(state)
ions = list(wind.inputs.plasma.fine_structure.index)
j = ions.index(6)
Lcii = p["line_escaped"][:, 1:, j, 0].sum()        # erg/s reaching cloud surfaces
Lgrains = p["line_destroyed"][:, 1:, j, 0].sum()   # erg/s going into grains
```

The axes are shell, phase, ground term and transition (10, 20, 21).
Phase zero is the optically thin diffuse gas. `line_depth` and
`line_continuum` give diameter optical depths at line center.
The powers count the actual gas-phase ions after depletion and share
the taper at the upper edge of the ground-term data. Hotter gas uses
the original cooling table. Add no further cooling for these lines.
An [independent plasma example](../tests/test_radhydro_trapping.py)
needs no external atomic files.

The line option supplies no new collision data. Use a plasma covering
the cloud temperature range and inspect the range of the downward rate
coefficients as well. Pressures, losses and depletion can all change
if a coefficient is held fixed outside its range. The density and
velocity used for transfer are local to an individual cloud.

## A uniform cloud

Treat each cloud as a static sphere with uniform level populations,
uniformly mixed dust and complete frequency redistribution. For
a line of rest wavelength $\lambda$, statistical-weight ratio $g$,
upper and lower fractions $p_u,p_l$, ion diameter column $N$ and
rms velocity width $s$, set the line-center depth to

$$\tau_0=\frac{A\lambda^3N(gp_l-p_u)}{8\pi\sqrt{2\pi}\,s}.$$

At velocity offset $v$, the diameter depth is
$t=\tau_d+\tau_0\exp[-v^2/(2s^2)]$. Compute $\tau_d$ from the
local grain mass column and the [infrared opacity](dust-infrared.md).
Let $b(t)$ be the [uniform-sphere escape factor](https://home.strw.leidenuniv.nl/~moldata/radex_manual.pdf#page=10).
Average over the normalized intrinsic Gaussian profile to obtain

$$\beta=\langle b(t)\rangle,\qquad
  D=\tau_d\langle(1-b(t))/t\rangle.$$

Solve the two or three coupled level equations with radiative
decay $A(\beta+D)$. For each ion, $h\nu A p_u\beta$ reaches
the surface and $h\nu A p_u D$ heats the grains. Summed over
transitions these powers equal the net collisional excitation.
The first replaces the original sub-band line power. The second
enters grain equilibrium and reduces the net transfer `dust_heat`
to the gas. Both leave the transported photon groups unchanged.
The symmetric internal field gives no net recoil.

## A core and an illuminated skin

```python
from rincewind.radhydro import Medium

medium = Medium(clouds=source, layers=(.8, .2), exchange_depth=.2,
                implicit=True, line_width=1.e5, line_samples=(3, 16))
```

Here the inner 80% and outer 20% of each cloud's mass have their own
ions, grains, pressure, temperature and line width. Their volumes set
the shell radii. The relative bulk velocity is zero. The sample counts
give rays per projected annulus and positive velocity offsets. Negative
offsets contribute equally. The one-layer calculation above ignores the
sample counts.

**Sum `line_cooling` over transitions for the signed gas loss per
ion species in each layer.** Cascades can exchange energy between
transitions.
A warm skin can excite ions in a cold core, which then heat the gas by
collisions. A layer with no emitting ions can still absorb line power
on its grains. `line_escaped` labels the last emitter and
`line_destroyed` labels the receiving grains. To find the actual
depth along a diameter, multiply each reported depth by the layer's
radial thickness divided by the cloud radius and sum over layers.
In the final temperature interval of a truncated table, only the
tapered fraction of each layer's ions participates in both emission
and line opacity. All its grains can absorb. The uniform model
applies the taper to power after computing escape.

For one transition let $S_i=h\nu A N_{u,i}$ be the spontaneous power
of the upper-level ions in layer $i$. For light born there,
$\beta_i$ measures escape, $D_{ij}$ absorption by dust in layer $j$,
and $P_{ij}$ net absorption by ions there, including stimulated emission.
The [chord integrals](../rincewind/radhydro/shell_transfer.py) weight
these fractions by the emitting layer's Gaussian velocity profile.
Each ray crosses the innermost layer it reaches once and all layers
farther out twice. Reversing the ray gives the same path between two
layers. This lets us reuse the integral of the product of their line
profiles, even when their widths differ.
The [level solver](../rincewind/radhydro/shell_lines.py) balances
collisions and radiation in all layers together. The resulting
gas loss $Q_i$ and grain heating $G_i$ are

$$Q_i=S_i\beta_i+S_i\sum_jD_{ij}
          +\sum_j(S_iP_{ij}-S_jP_{ji}),\qquad
  G_i=\sum_j S_j D_{ji}.$$

Sum $Q_i$ over transitions to obtain the net collisional cooling in
layer $i$. Transfers between ions cancel in the cloud sum, so
$\sum_i Q_i=\sum_i(S_i\beta_i+G_i)$. The wind replaces the original
sub-band power by $Q_i-G_i$ and sends $G_i$ through the receiving
layer's grain balance. See [coupled escape probabilities in slabs](https://arxiv.org/abs/astro-ph/0510616)
and [the spherical construction](https://pages.astro.umd.edu/~jpha/sp_notes.pdf).

Start with two layers. Check angular and spectral convergence by
repeating with `line_samples=(6, 48)`, especially for unequal widths
or very opaque lines. To speed up longer runs, try `(3, 12)` and
compare all three powers at representative cloud states with the
finer calculation. Then vary the number and masses of the layers.
Budget closure alone cannot test either resolution. The calculation
couples every pair of layers in each wind chemistry sweep.
It uses a [quasi-Newton iteration](../rincewind/radhydro/shell_lines.py)
starting at optically thin equilibrium. Failure to converge or a
local line-center depth below $-0.826(1+\tau_d)$ invalidates the step.
The [layer tests](../tests/test_radhydro_shell_lines.py) include a cold
absorber and an ion-free dusty surface.

## Limits

Trapping matters most for opaque gas with frequent collisions.
In dilute gas a trapped photon may scatter until it escapes.
See the [two-level discussion of Goldsmith et al.](https://arxiv.org/abs/1209.4536)
and [tests of uniform excitation in oxygen lines](https://arxiv.org/pdf/astro-ph/0510616#page=9).
An opaque line can sample a very different temperature from the cloud
interior. The model omits incident line radiation, grain emission
back into the lines, velocity gradients, foreground absorption,
self-gravity and molecular chemistry. The grain continuum escapes
freely after reprocessing. At large continuum depth inspect the
grain temperature and repeated absorption before interpreting a
local line loss or an infrared spectrum.
The reported line powers are integrated over frequency. For a
resolved spectrum, weight each layer's intrinsic profile by its
frequency-dependent escape fraction before projection. Long
entrainment tails may radiate outside the assumed spherical volume.

The [one-layer transfer weights](../rincewind/radhydro/line_transfer.py) are
tabulated internally by Gaussian quadrature. A regression test compares
both loss channels with direct integration to 0.1% over sampled line
depths up to $10^5$ and continuum depths up to 50.
The [level solver](../rincewind/radhydro/trapping.py)
iterates on the populations and checks their final balance.
It permits weak population inversion, where negative line opacity
amplifies light. An unconverged state or a line depth divided by
$1+\tau_d$ outside $[-0.826,4.85\times10^8]$ gives invalid powers.
The wind then retries with a shorter step. Strong masers require
a different treatment.

For concentric layers, a nominal depth uses the full cloud diameter.
A thin layer may amplify the line only slightly along its longest
chord. Let $a=1-e^{-1.75}\simeq0.826$ and define
$g_i=\max(0,-\tau_i-a\tau_{d,i})$ for each layer at line center.
This bounds the gain per diameter even away from line center.
Write $w_i=(R_i^2-R_{i-1}^2)/R^2$ for the projected annulus area
relative to the full disk. The [layer solver](../rincewind/radhydro/shell_lines.py)
requires
$$
\sqrt{\max_i g_i\,\sum_i w_i g_i}\ \le a.
$$

To see the bound, measure radii in units of $R$ and path lengths
in diameters. On a ray with impact parameter $b$, the weight per
$d(r^2)$ is $1/(2\sqrt{r^2-b^2})$. The largest possible integral
puts all of $\sum_i w_i g_i$ next to the tangent point at the
maximum value of $g$. This also bounds every shorter path.
The test recovers the uniform limit and is unchanged if a layer
is split into identical parts. It can reject some widely separated
weakly amplifying layers. This is a bound for the continuous Gaussian
profile. Vary both ray and frequency sampling to check the numerical fluxes.
