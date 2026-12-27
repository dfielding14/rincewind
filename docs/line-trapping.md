# Where does the energy of an opaque cooling line go?

A trapped photon can excite another ion in the same cloud. A subsequent
collision returns its energy to the gas. A grain can also absorb the
photon and reradiate its energy in the infrared. **Escaping line
luminosity alone can therefore underestimate gas cooling.**

## Use in a wind

Supply [paired fine-structure data](cold-lines.md) for the original plasma
and enable trapping on a `Medium` with uniform clouds. For example,
`line_width=1.e5` adds 1 km/s of internal one-dimensional rms speed.
At `line_width=0.` the width still includes thermal broadening and
any [evolved internal motions](cloud-internal.md). A dispersion in the
velocities of cloud centers broadens the observed spectrum and should
be applied after computing escape. The default `None` keeps the
optically thin thermal treatment. Use non-equilibrium or photoionized
gas and one layer per cloud.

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

## Transfer inside a cloud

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

The [transfer weights](../rincewind/radhydro/line_transfer.py) are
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
