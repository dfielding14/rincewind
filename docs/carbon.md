# Does molecular hydrogen imply bright CO?

Try a parcel at 50 K behind an external column of dust and H₂. Start with
atomic hydrogen and singly ionized carbon. Raise the cosmic-ray ionization
rate while keeping density and illumination fixed.

~~~python
from rincewind.radhydro import carbon as c, h2, cii

x = c.State()
R = h2.formation(50., 20., 1.e-21)  # gas and grain K, projected area cm²/H
uv = c.draine(100., Av=8., NH2=6.e21)
for zeta in (2.e-16, 3.e-15):
    g = c.Gas(50., 1000., R, zeta)
    q = c.follow(x, [0., 3.15576e13, 3.15576e14], lambda t, y: (g, uv))
    down = cii.collisions(g.T, g.nH*q.electrons, g.nH*q.H, g.nH*q.H2)
    power = q.Cp*cii.emission(g.T, down).power
    print(2*q.H2[-1], q.CO[-1]/x.Cp, power[-1])
~~~

After 10 Myr, the model gives the following results. The [C II] power
assumes free escape. The initially atomic parcel emits $3.35\times10^{-25}$
erg/s per H.

| Primary rate per H atom [s⁻¹] | H nuclei in H₂ | C nuclei in C⁺ | C⁰ | CO | [C II] [erg/s/H] |
|---|---:|---:|---:|---:|---:|
| $2\times10^{-16}$ | 99% | 0.14% | 2.7% | 97% | $2.12\times10^{-28}$ |
| $3\times10^{-15}$ | 87% | 6.7% | 74% | 19% | $1.19\times10^{-26}$ |

Cosmic rays initiate molecular reactions through H₃⁺. They also make He⁺,
which breaks CO into C⁺ and O. Ion recombination can then leave much of
the gas-phase carbon neutral. In the high-rate experiment, CO has only
13% of the carbon after 1 Myr. A measurement of [C I] alongside CO
and [C II] could help distinguish this state from gas with more carbon
in solids. CO intensity also depends on excitation and line trapping.

## Specify a trajectory

`sources(t, state)` supplies `Gas` and `Light` even on intermediate
trial steps. Use seconds, K and cm⁻³. Every species counts particles
per H nucleus. `q.nuclei` reports H, He, C, O and Si totals and
`q.electrons` sums the positive charges. To start fully molecular
with carbon in CO, use `c.State(H=0., H2=.5, Cp=0., CO=1.6e-4, O=1.6e-4)`.
Set initial inventories to account for refractory depletion. To follow
reversible CO ice formation, supply `Gas.freeze` and `Gas.release`
in s⁻¹ per gas and adsorbed molecule respectively. For example, adsorption
at unit sticking has rate $n_\mathrm H A\sqrt{8k_BT/(\pi m_\mathrm{CO})}$
for projected grain area $A$ per H. Test the [strong dependence of
desorption on grain temperature and surface composition](https://arxiv.org/pdf/1512.06865#page=4).

- [Grain H₂ formation](h2-bounds.md) has its own coefficient in cm³/s.
  `Gas.grains` scales ion recombination on small grains independently.
  Set it to zero to disable that channel. These encounters return neutral
  atoms. Do not add them again to a [grain charge model](grain-charge.md).
- Supply the **primary** ionization rate per H atom as `zeta`. In purely
  molecular gas H₂ ionizes at $2.3\zeta$ per molecule. The rate of
  secondary UV reactions scales with the molecular nuclei fraction.
- `c.draine` takes an incident field in Draine units, dust extinction
  in magnitudes, and foreground columns `NH2`, `NC`, `NCO` in
  particles/cm² along one ray. The screen in the example is static and
  external to the parcel. To resolve a cloud, integrate columns from
  its illuminated boundary. Compute the rates on each ray before averaging.
- With a measured spectrum use `Light` directly. Multiply the three
  dust-attenuated rates for H₂, C and CO by `c.shielding(NH2, NC, NCO)`
  once. The factors approximate unresolved lines for an interstellar
  spectrum. The [CO table](https://arxiv.org/pdf/0906.3699#page=11)
  assumes excitation at 5 K and Doppler width 0.3 km/s. Interpolation
  is logarithmic except in column below the first nonzero node.
  If a cell spans an H₂ front, replace its endpoint factor by
  `lyman_werner.shielding(NH2, b=3., step=dN)` from `rincewind.radhydro`.
  Here `NH2` is the foreground column and `dN` is the molecular column
  inside the cell, both in molecules/cm². This average integrates the
  line fit exactly for constant continuum intensity. Subdivide the cell
  if dust absorption varies appreciably across it. Check the
  [photon budget](molecular.md).

## Which reactions and approximations matter?

The network follows [Gong, Ostriker & Wolfire (2017), Tables 1 and 2](https://arxiv.org/pdf/1610.09023#page=21)
for predominantly neutral 10–300 K gas. `rates(x, gas, light)`
returns local derivatives with respect to seconds. It accepts NumPy
arrays. An implicit integrator in `follow` evolves one parcel including
the ionic intermediates. CH and OH each represent a family of molecules
and count as neutral with one H. Competition between H₂ and electrons
for H₂O⁺ enters through their relative reaction rates. HCO⁺ recombines
to CO. The model omits the primary ionization of CO followed by prompt
return through HCO⁺, electron destruction of H₂⁺, thermal dissociation,
high ion stages, and formation of complex molecules and ices.

We use the existing [H₂ shielding fit](molecular.md) normalized at
zero column, a thin rate of $5.8\times10^{-11}$ s⁻¹ and the paper's
secondary UV coefficients for carbon and CO. The grain rates have a
factor 0.6. As in [Hunter et al., Appendix A](https://arxiv.org/pdf/2109.06195#page=18),
evaluate the grain charge parameter $G_0\sqrt T/n_e$ at 100 if smaller.
The grain fit is uncertain above $10^6$. The model omits small-grain
charge storage and silicate or graphite growth.

## How accurate is the carbon transition?

In a check at prescribed local temperatures and photorates, the
[Gong example at 1,000 H/cm³](https://github.com/munan/pdr/tree/master/out_example_simple)
reaches half of its carbon in CO at $A_V=1.08$. We get 1.07.
An independent [photodissociation-region comparison](https://arxiv.org/pdf/astro-ph/0702231#page=8)
uses 50 K with grain-assisted recombination turned off. Prescribe
the Leiden rates for H₂, C and CO, approximate CH and OH photorates
with `draine` at half the external intensity and use
$\zeta=5\times10^{-17}/1.5$ s⁻¹. The half-carbon extinction is 2.04 vs
2.15 in [F1](https://raw.githubusercontent.com/markusroellig/pdr-benchmark/main/benchmark_data/json/F1/Leiden.json)
and 3.17 vs 3.14 in [F4](https://raw.githubusercontent.com/markusroellig/pdr-benchmark/main/benchmark_data/json/F4/Leiden.json).
The F1 transition is too abrupt. The local CO fraction differs by
up to 0.52. These comparisons isolate chemistry from the transfer of light.

[Hu et al., Appendix A](https://arxiv.org/pdf/2103.03889#page=28) find
a factor of 3–5 increase in the time to convert 63% of C to CO when
the cosmic-ray rate falls tenfold. With no external light, 30 K,
initially 90% molecular hydrogen, $R=3\times10^{-17}$ cm³/s and
$1.4\times10^{-4}$ C per H, changing $2.3\zeta$ from $10^{-16}$
to $10^{-17}$ s⁻¹ gives factors of 7.3 and 6.1 at 1,000 and
10,000 H/cm³. With zero ionization the reduced network stalls
after neutralizing C⁺. It lacks the slower pathways that convert
neutral C into CO in their larger network.

The default [wind](radhydro.md) evolves atomic gas and grains.
[Live H₂](molecular-wind.md) accounts for paired hydrogen. Carbon
reactions that form or destroy CO still require a separate calculation.
The parcel experiment prescribes temperature, density and radiation throughout.
A change in particle count, heat from [H₂ formation](molecular.md),
ionization, [line cooling](cold-lines.md) or mass exchange can alter
the wind trajectory itself. Recalculate excitation with the actual H I,
H₂ and electron densities. Use cloud columns for transfer and projected
beam columns for comparison to observations.
