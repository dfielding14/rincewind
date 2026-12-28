# Does molecule formation heat a cold cloud?

Start with the [formation time and photon limit](h2-bounds.md). If the
formation time is short, a small molecular fraction can change the
temperature even before the composition changes appreciably. Follow one
uniform sphere to test that possibility. This experiment is independent
of the wind solver.
For exchange with the diffuse gas and feedback on the flow, use the
[molecular wind model](molecular-wind.md). It omits the rotational
energy storage included in this closed-cloud calculation.

~~~python
from rincewind.radhydro import molecular as m

yr = 31557600.

def sources(t, gas):
    area = 1.e-21                     # cm² of projected grain area per H
    uv = m.light(gas, flux=1.5e11, opacity=1.45e-21)
    return m.Sources(area, 24., uv)   # grains at 24 K

q = m.follow(100., 1.e5, 1.3e24, [0., 100*yr], sources)
print(q["molecular"][-1], q["temperature"][-1])  # 0.0266 and 119.1 K
~~~

The example starts at 100 K with $10^5$ H nuclei per cm³ and a
diameter column of $1.3\times10^{24}$ cm⁻². It isolates molecular
processes in a cloud like the densest ones in a thermally confined
wind. At fixed density it warms by 19 K in 100 years. Test
`efficiency=.3` to reduce the probability that a sticking H atom
returns in H₂. Use `isobaric=True` to let the cloud expand at fixed
thermal pressure and mass. The latter assumes pressure balance is
restored faster than the temperature changes.

## Specify the environment

The function `sources(t, gas)` receives seconds, temperature, intrinsic
H density, diameter column and nuclei fractions in H I and H₂. It is
called for trial states as well as accepted steps. For evolving grains
supply their current projected area and temperature. Use
[`h2.grain_area`](h2-bounds.md#use-a-wind-snapshot) for wind snapshots.
In `m.light`, supply the **outside** scalar Lyman–Werner (LW) photon flux
in cm⁻² s⁻¹ and the true absorption area of grains plus atoms in cm²/H.
These areas need not equal the geometric grain area.

The optional fourth entry of `m.Sources`, `other_heat`, is a signed net
heating power in erg/s per H. For atomic cooling replace the H I collider
density by `gas.atomic*gas.nH`. The H₂ density is
`0.5*gas.molecular*gas.nH`. Compute dust and atomic absorption from
`uv.continuum`, in photons/H/s, divided in proportion to the two
opacities. Supply any gas heating or cooling from grains in
`other_heat`. The example holds the grains fixed and omits these
additional thermal processes. A caller evolving the charges or the grain
inventory separately can use `m.rates(gas, source)` for instantaneous
molecular rates.

## Include the thermal response of an M82 cloud

Consider the $10^5$ solar-mass cloud class at 294 pc in a model of M82's
southern wind at 1 Myr, with a 200 pc launch radius and a 1 km/s
nonthermal width for atomic lines. The atomic gas starts nearly in thermal balance. To
reproduce the first 100 years without an atomic rate table, linearize
the net nonmolecular power around that state.

~~~python
T0, n0, N0 = 103.5, 1.0943e5, 1.266e24

def local(t, gas):
    uv = m.light(gas, flux=1.47e11, opacity=1.45e-21, born=5.4e-14)
    power = 4.e-26*(T0-gas.temperature) + 1.08e-24*(1.-gas.nH/n0)
    return m.Sources(1.02e-21, 23.84, uv, power)

for fixed_pressure in (False, True):
    q = m.follow(T0, n0, N0, [0., 100*yr], local, ion=.00037,
                 other=.084, isobaric=fixed_pressure)
    print(q["temperature"][-1], q["molecular"][-1])
~~~

At fixed density this gives **120.1 K and 2.97%** of nuclei in H₂.
At fixed pressure it gives **114.8 K and 2.82%**. Setting
`efficiency=0.` leaves the gas at 103.5 K.

The slopes come from perturbing gas temperature and density separately
at fixed charge and cloud mass, including [trapped atomic line
cooling](line-trapping.md), photoheating and [gas–grain
exchange](dust-thermal.md). A local comparison evolving the charges,
grain growth and these powers gave 119.7 and 114.7 K, respectively.
Its initial atomic line and grain collision losses totaled
$1.50\times10^{-24}$ erg/s per H, almost exactly the direct heat from
formation at unit efficiency. This balance and the slopes are specific
to the model cloud. They are unsuitable for extrapolation. Sound takes
over a million years to cross its radius, and thermal pressure alone
cannot support it against gravity.

## Account for energy and hydrogen

Let $m$ count molecules per H nucleus, $p$ the fixed fraction of H⁺ and
$y$ the number of other particles per H, including electrons from other
elements. The pressure is $n_{\rm H} k_B T(1+p+y-m)$. The reported
`thermal` energy per H is

$$ u=C k_B T(1+p+y-m)+m\langle E_J\rangle, $$

with $C=3/2$ at fixed density. At fixed pressure evolve enthalpy with
$C=5/2$ and diameter column proportional to $n_{\rm H}^{2/3}$. The
chemical energy `binding` is $-4.47807\,m$ eV per H.

Count gross formations $F=R n_{\rm H}(1-p-2m)$ and breakups
$D=0.12 A$ per H per second, where $A$ counts molecular LW absorptions.
Then $\dot m=F-D$. The [direct heat
yields](https://arxiv.org/pdf/2210.08024#page=15) are 0.2 eV per
formation and 0.4 eV per breakup. Change `formation_heat` in erg to
test the [uncertain partition](https://arxiv.org/abs/2105.06843).
The code omits vibrational quenching and secondary photons.

The following quantities stay constant through the integration.

~~~python
hydrogen = q["molecular"] + q["atomic"]  # 1 - ion
initial_pairs = q["molecular"]/2 - q["formed"] + q["broken"]
energy = q["thermal"] + q["binding"] + q["emitted"] - q["absorbed"] - q["other_heat"]
unused = q["incident"] - q["pumped"] - q["continuum"] - q["escaped"]  # zero
~~~

`absorbed` counts primary energy deposited in molecules. `emitted`
counts all energy leaving the molecular gas for radiation **or grains**,
including rotational `cooling`. It cannot be read as a luminosity at the
cloud surface. These energies are integrals in erg per H. The code
integrates $u$ and $m$ with an implicit Radau method and inverts $u(T,m)$
for $T$. It retains small numerical errors in trace fractions to allow
budget checks. Reduce `tol` to check convergence.

## Share the dissociating light

The [Draine & Bertoldi shielding
fit](https://arxiv.org/pdf/astro-ph/9603032#page=12) gives the local
dissociation rate relative to its thin value, $S(N_2)$, after a column
$N_2$ of molecules. We infer transmission across the *whole* LW band by
integrating molecular absorption along the ray,

$$ U(N_2)=1-\frac{5.8\times10^{-11}}{0.12\,(2.07\times10^7)}
\int_0^{N_2} S(N')\,dN'. $$

Multiply by continuum transmission and average along chords. External
illumination supplies $3F_{\rm LW}/(2N_{\rm H})$ photons per H per second.
The path length in diameters $x$ has density $2x$ for external beams and
$3(1-x^2)/2$ for uniform internal emission. Optional `born` photons/H/s
are included in `incident`. Debit their emission separately if the
cloud powers the light. For grouped illumination, pass arrays and specify
`photon` in erg. Each group uses the same unresolved line template.

This approximation assumes a Draine spectrum, fixed breakup probability
and Doppler width `b=2.` km/s. It leaves 1.68% transmission in a dust-free
sphere at infinite column. Widths above 3.49 km/s can give negative
transmission, which is rejected. The integrated shielding factor exceeds
the [Sternberg et al. line-transfer values](https://arxiv.org/pdf/1404.5042#page=18)
by 7–18% in four thick molecular tests. The cloud surface may be much
more atomic than the interior. Check the [photon supply](h2-bounds.md)
before interpreting the uniform mixture.

## Would this gas explain the rotational lines of M82?

[Rotational energies and decay rates](https://users.fuw.edu.pl/~krp/papers/H2AA19v3.pdf#page=4)
through $J=7$ give both thermal storage and optically thin cooling.
The default assumes equilibrium between the ortho and para spin states.
Try `ortho=.75` for a fixed ratio of three. The calculation retains the
energy of the lowest ortho state above the para ground state.
[Collision rates](https://doi.org/10.1051/0004-6361/202039790)
and [spin disequilibrium in M82](https://arxiv.org/abs/2605.19061)
motivate checking both the excitation density and the spin assumption.

In rotational equilibrium the energy-flux ratio of two **ortho** lines is
$S(3)/S(1)=57.2\,e^{-1488.7\,{\rm K}/T}$. The ortho fraction cancels.
Gas at or below 180 K has a ratio at most 0.015. In the 12 extractions
from [Spitzer maps of M82](https://arxiv.org/pdf/1505.04069#page=18)
the smallest central value is 0.212. At these nominal fluxes, even
assigning all observed S(1) to this cold component would explain at
most 7% of S(3). This comparison assumes optically thin thermal emission
and no preferential attenuation of S(1). It tests excitation and does
not identify any individual cloud.

Use this model only for dense 10–300 K gas. It omits nonthermal level
populations, trapping of H₂ lines, changes in ionization, dissociation
by ions or cosmic rays, carbon chemistry, gravity and exchange with the
wind. A long closed-cloud trajectory does not determine the molecular
fraction of an outflow.

For a longer calculation check three competing processes.

- H₂ photoionization begins near 15.4 eV. Include H₂⁺ reactions if
  its production or the resulting heat competes with the other sources.
  [Gong et al., Table 1](https://arxiv.org/pdf/1610.09023#page=21)
  give the competing reactions with atoms and molecules. At 100 K,
  transfer to H₂ to form H₃⁺ is faster than transfer to H I when
  $n_{\rm H_2}/n_{\rm HI}\gtrsim0.30$. Electrons can also destroy H₂⁺.
- Charge exchange with H⁺ produces O⁺, which can consume H₂ and
  initiate oxygen and CO chemistry. Compare the time integral of this
  rate with the proton and oxygen inventories as well as with H₂.
  Even a small loss of H₂ can change the electron density and [O I]
  cooling. Predicting [C II] or CO requires following carbon depletion
  and conversion into molecules. Test these pathways in a
  [cold parcel with carbon chemistry](carbon.md).
- UV cascades and formation in excited states can populate levels that
  are nearly empty in thermal equilibrium. Compare their rates with
  collisional relaxation and the production rate of each line. Include
  stimulated transitions if the infrared intensity approaches the
  Planck intensity at the gas temperature at the line frequency.
