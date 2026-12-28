[Clouds in a wind](radiating-clouds.md) · [Closed reacting cloud](molecular.md) · [Formation bounds](h2-bounds.md)

# Follow H₂ in a radiating wind

Use `Medium(molecular=Molecular(), implicit=True, clouds=...)` to
evolve H₂ in every cloud layer and in the diffuse gas. The atomic
network stays active. The wind transports molecules, including their
negative binding energy, across shell and phase boundaries. Formation
removes two H atoms and adds one pressure-bearing particle. The
changing temperature, cloud volume and opacity feed back on capture,
heating and acceleration.

The default remains atomic. This reduced chemistry requires implicit
NEI, cloud streams and instantaneous radiation transfer. It excludes
radiative cloud sticking and `capture_nei`.
Add `dust=grains, scattering=True` for [dust scattering](dust-scattering.md)
within each molecular opacity group. With `interface_cx=table`,
[oxygen captures electrons](interface-cx.md#molecules-in-the-skin)
from H I in the outer layer. Dissociation can supply these donors.
Direct capture from H₂ is omitted. Both options can run together,
as in the [flared wind test](../tests/test_molecular_cx.py).

## Illuminate a molecular cloud

This two-shell experiment isolates ionizing light. It starts with 80%
of the cloud H nuclei in molecules, no grains and no Lyman–Werner
(LW) photons. Turn off drag and mass exchange to retain the seed gas.

~~~python
from rincewind import radhydro as rh
from rincewind.clouds import Clouds
from rincewind.radiation.atoms import K_B, M_H

pc, yr = 3.086e18, 3.15576e7
net = rh.hydrogen([16., 22.])
clouds = Clouds(0., 0., 1.e28, .6*K_B*100./M_H, f_mix=0., f_cool=0., c_drag=0.)
medium = rh.Medium(clouds=clouds, implicit=True, molecular=rh.Molecular(fraction=.8))
w = rh.Wind([0., pc, 2*pc], pc, net, photons=1.e45, medium=medium, change=.02)
s = w.initial(.01, 1.e6, ions=[0., 1.], clouds=rh.CloudSeed(1.e-26, temperature=100.))
s = w.advance(s, 500*yr)
q = w.phases(s)
print(2*q["nH2"][:, 1]/q["nH"][:, 1])
print(q["temperature"][:, 1])
print(w.transfers(s)["h2_euv"], w.residuals(s)["energy"]/s.initial[2])
~~~

At 500 years the two cloud populations are **49% and 77% molecular**
by H nuclei and reach about **2,879 and 511 K**. The model counts
$1.97\times10^{53}$ breakups by ionizing light. This result assumes
immediate destruction of H₂⁺ and ignores molecular heat capacity.
It illustrates the coupling and has limited predictive value for real
ionization fronts.

## Specify the launch and read the result

See [cloud fronts](cloud-fronts.md) for a choice of initial layers
and a way to refine them while the wind evolves. For the transport
of molecules among existing layers, see [cloud mixing](cloud-interior.md).

`Molecular(fraction=f)` pairs a fraction $f$ of **all** H nuclei
in new clouds and in `CloudSeed`. It subtracts $f$ from H I in
`cloud_ions`, which still uses the original atomic table. Hot injection
and any reservoir supply atomic gas. For diffuse seed molecules,
append their nuclei fraction to the `ions` passed to `initial` and
subtract it from H I.

`CloudSeed.temperature` is in K. **`Clouds.temperature` is $P/\rho$.**
For neutral pure H at launch temperature $T$, set it to
$(1-f/2)k_BT/m_{\rm H}$. Keeping the specific enthalpy of an atomic
launch would make the new molecular gas hotter. Include the other
gas-phase particles and electrons when using a metal plasma.

Build each wind with the original atomic plasma. Use
`w.inputs.plasma` for array dimensions. It has all original ions
at their original indices and a final H₂ entry. Its final `members`
row counts paired H nuclei, and the corresponding `weight` counts
half as many particles. Use `w.inputs.plasma.atomic_numbers` when
grouping the atomic stages by element. Simply counting all entries
would mistake H₂ for another charge of H. The photon grid is unchanged.

~~~python
n = q["density"][..., None]*q["fractions"]*w.inputs.plasma.weight
nHI, nHII, nH2 = n[..., 0], n[..., 1], n[..., -1]
paired = 2*nH2/(nHI+nHII+2*nH2)
number = q["mass"]*q["nH2"]/q["density"]
~~~

Select occupied phases with `q["mass"] > 0`. The first phase is diffuse.
Cloud phases run from center to surface within each stream. The ratio
above also works for enriched gas. The final entry of
`rh.columns(w, s, ...)` counts molecules per cm². `rh.intensity`
includes molecular attenuation. When combining two lobes with aligned
LW lines, request `intensity(..., transmission=True, subgroups=True)`.
Multiply the far-side spectrum by the near-side transmission before
summing by `w.inputs.medium.molecular.parent`. The default LW band
transmission applies to light entering with an unfiltered spectrum.

| Suffix of `h2_*` | Quantity |
|---|---|
| `formed`, `lw`, `euv`, `collisional` | Formations and breakups by each channel |
| `pumped`, `ionized` | LW and ionizing photons intercepted by H₂ |
| `absorbed`, `emitted`, `cooling`, `lw_work` | Absorbed energy, total molecular loss, its line cooling component and work by LW photons |
| `initial`, `source`, `export`, `transfer` | Initial count, injection, net boundary export and signed net receipt from the other phase |

`w.transfers(s)` reports totals in molecules, photons or erg.
Each entry has two values, diffuse first and all clouds second.
`w.phases(s)` includes the first three rows as rates per second
for each shell and phase from the last implicit update.
With several layers, [check the mixing time and the last step
in the skin](cloud-interior.md#check-the-interior-resolution).
The primary absorptions are also included in `s.photons`.
`w.residuals(s)["h2"]` compares the remaining inventories with
initial + source − export + transfer + formed − lw − euv − collisional.
The energy residual includes binding, any additional heat supplied to
enforce a temperature floor, and the momentum work of radiation.

## Formation, breakup and thermal energy

The [grain formation law](h2-bounds.md) gives
$R=\tfrac12 A_{\rm gr}\langle v_{\rm H}\rangle S\epsilon$.
Here $A_{\rm gr}$ is the current projected grain area per H nucleus,
$S$ the [sticking probability](https://www.aanda.org/articles/aa/pdf/2009/11/aa11302-08.pdf#page=6),
and $\epsilon$ the user-supplied `efficiency`. Use
`Molecular(efficiency=.3, grain_temperature=20.)` for a yield of
30% on grains at 20 K. This prescribed temperature applies only to
sticking. The separate [grain heat equation](dust-thermal.md) uses
one H₂ impact at the molecular thermal speed per molecule, with the
same accommodation as an H atom. Zero grain area gives zero formation.

The implicit solve orders the H nuclei in the chain H₂ ↔ H I ↔ H II.
At fixed rates it is a positive backward Euler step. The first link
obeys

$$\frac{d n_2}{dt}= R n_{\rm H} n_{\rm HI}
 - n_2(0.12\,\zeta_{\rm LW}+\zeta_{\rm ion}+\zeta_{\rm coll}),$$

where $n_2$ counts molecules and the $\zeta$ are rates per molecule.
Cosmic rays, gas-phase formation and exchange with
other molecular species are omitted. The radiation, charges and
temperature iterate together. Compare the actual photon counts with
the independent reaction totals through
`h2_lw = .12*h2_pumped` and `h2_euv = h2_ionized`. These equalities
hold to the implicit solve tolerance, with reduced weight for trace
streams if `cloud_trace` is nonzero.

Take separated neutral atoms as the zero of binding. Each H₂ stores
$-D=-4.47807$ eV. The following changes to gas heat exclude bulk
recoil and line cooling.

| Event | Gas heat | Energy leaving the gas |
|---|---|---|
| Grain formation | `formation_heat` (default 0.2 eV, supply in erg) | $D-E_{\rm form}$ |
| Absorb a LW photon | 0.4 eV per breakup | $h\nu-0.12(D+0.4\,{\rm eV})$ on average |
| Absorb an ionizing photon in H₂ | $h\nu-15.4\,{\rm eV}$ | $15.4\,{\rm eV}-D$ |
| Collisional breakup | $-D$ | 0 |

In moving gas, subtract the work of LW photons from the escaping
fluorescence. This keeps the assumed breakup heat fixed in the
gas frame. Work by ionizing photons reduces the photoelectron heat.
All these losses escape in the bolometric budget. The calculation
omits subsequent absorption of the cascade or formation light and
collisional quenching of excited molecules. See
[Kim et al. (2023), §§3.1 and 4.4–4.5](https://arxiv.org/pdf/2210.08024#page=11)
for the heat yields and the approximation of prompt dissociative
recombination after H₂ ionization. This reaction has no net electron
yield. In neutral gas [H₂⁺ can recycle H₂ or form H₃⁺](https://arxiv.org/pdf/1610.09023#page=21).
The wind omits both channels and secondary ionizations.

Ionization uses [Baczynski et al., Table 1](https://doi.org/10.1093/mnras/stv1906)
near threshold and the [corrected Yan et al. fit](https://doi.org/10.1086/322775)
above 18 eV. There is no molecular absorption from 13.6 to 15.4 eV.
Use groups that separate the H I and H₂ edges. Collisions with
H I, H₂ and electrons break pairs using
[Glover & Abel (2008), equations 13–16 and reactions 8–10](https://arxiv.org/pdf/0803.1768#page=4).
Above $10^5$ K the coefficients stay fixed. This gives a breakup time
of about 551 years for trace H₂ in ionized gas with $n_e=0.01$ cm⁻³.
It is an extrapolation. Proton charge transfer, especially relevant
to warm ionized gas, is omitted.

## Share LW photons

Each supplied group at 11.2–13.6 eV is split internally into 33 groups
with different molecular cross sections and the same continuum opacity.
Transport these groups through all shells and cloud layers. Grains and
atoms can absorb between saturated lines, and an intervening cloud
shields material farther away. Internal and external light use the
same initial distribution. This costs 32 extra transfer groups per LW
band. No LW photons are inferred from the ionizing luminosity.

The distribution follows by integrating the
[Draine & Bertoldi (1996) shielding fit](https://arxiv.org/pdf/astro-ph/9603032#page=12)
with the [Sternberg et al. (2014) field and yield](https://arxiv.org/pdf/1404.5042#page=5).
At Doppler width $b=2$ km/s the resulting transmission has the form

$$U(x)=1-C-W+\frac{Cb}{b+x}
+ W\exp\!\left[a(1-\sqrt{1+x})\right],$$

where $x=N_2/(5\times10^{14}\,{\rm cm^{-2}})$ and $a=8.5\times10^{-4}$.
The integrated strengths $C$ and $W$ follow from the two terms of
the fit. [The implementation](../rincewind/radhydro/lyman_werner.py)
samples the positive inverse Laplace transform in log cross section,
matching the thin dissociation rate and the saturation limit. For a
uniform sphere, [tests](../tests/test_radhydro_lyman_werner.py) compare
both external and internal absorption with direct path integration.

The 1.68% transparent fraction at infinite H₂ column is an artifact
of this calibration. All phases use aligned lines of fixed width.
Velocity differences, turbulent broadening, nonthermal level
populations and narrow emission lines can change the shielding.
`w.inputs.plasma.sigma` contains only atomic absorption. The additional
H₂ cross sections reside in `w.inputs.medium.molecular`.

## Cooling, pressure and exchange

The optically thin H₂ power per molecule is $L/(1+L/U)$. The dilute
limit $L$ sums excitation by H I, H₂, He I, protons and electrons.
Use [Glover & Abel (2008)](https://arxiv.org/pdf/0803.1768#page=8)
with [revised charged-particle rates](https://arxiv.org/pdf/1501.05960#page=13).
The thermalized limit $U$ uses the [rotational ladder](molecular.md)
through 300 K, blending over 300–400 K into a
[rotational and vibrational fit](https://arxiv.org/pdf/1504.00514#page=14).
Hold the neutral coefficients above 6,000 K and the line power
coefficients outside 10–10,000 K at their endpoints. The model
assumes three ortho molecules per para molecule and omits trapping
and dust extinction of their lines.

When the atomic table includes the ground terms of
[C II](https://arxiv.org/pdf/1312.0282#page=3) and
[O I](https://home.strw.leidenuniv.nl/~moldata/O.html),
H₂ also excites those levels with the same spin mixture.
The O I interpolation uses eight rounded spin averages of the
[corrected Lique et al. rates](https://home.strw.leidenuniv.nl/~moldata/datafiles/oatom@lique.dat).
Its largest error at the 19 tabulated temperatures is below 1.7%.
Other atomic terms omit H₂ excitation. The usual
[trapping and grain absorption](line-trapping.md) apply to these
atomic lines. The wind does not follow carbon into CO.

The gas has translational pressure $k_BT\sum n_i$ and fixed
$\gamma=5/3$. **It omits storage of rotational and vibrational energy.**
At fixed spin ratio and thermalized rotational levels, the omitted
rotational heat capacity relative to translation is 14% at 100 K
and 65% at 300 K, multiplied by the fraction of gas particles in H₂.
Compare against the [closed sphere](molecular.md) when this matters.
Check [internal support](cloud-internal.md) and self-gravity before
assuming a dense cloud can remain pressure confined.

Stripping, dissolution and accretion move molecules with their
donor material. The recipient can lose them through radiation or
collisions in the subsequent implicit update. The unresolved
interface holds H₂ intact, includes its pressure and assigns the
remaining gas atomic equilibrium charges. The default estimate at the
geometric mean temperature uses H I and H₂ separately where their
collision rates are available. Along a [cooling path](parcel-cooling.md),
the molecular binding cancels from the energy difference. On this
path alone, the pretabulated joint H and He neutral collision rates
scale with total H nuclei. Both interface estimates omit H₂ line
emission and chemistry. This approximation can fail for a long
residence time in hot mixed gas.

[Tests with dust and two layers](../tests/test_molecular_wind.py)
check heating, photon yields and shielding of the interior.
[Transport tests](../tests/test_molecular_transport.py) follow
intact molecules through disruption, hot breakup and recapture
in a turbulent flared tube.
