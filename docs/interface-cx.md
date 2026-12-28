[Cloudy winds](radiating-clouds.md) · [Reaction tests](../tests/test_interface_cx.py)

# Charge exchange at a cloud surface

An oxygen nucleus in the diffuse wind can pass through neutral gas, capture electrons, and return to the wind. A bare nucleus must capture twice to emit an O VII line. Its next encounter depends on the charge it brought back and on how much it has since recombined or reionized.

This optional model follows O⁸⁺, O⁷⁺ and O⁶⁺ through one atomic H column per encounter. The products are O VIII, O VII and O VI, respectively. The donors are in the outermost layer of each cloud stream. Each capture ionizes one H there. All oxygen stays in the diffuse gas. Advection, injection, depletion onto grains, condensation and other atomic reactions continue to change the available populations. [Charge exchange within a single phase](radhydro.md) uses the local densities of both partners and is a separate reaction.

To follow momentum and energy exchange with the wind and let stopped ions enter the clouds, add [an ion beam](beam.md). Both models use the same capture table.

## Supply a capture table

Use `Wind(mode="nei", medium=...)` with independent cloud streams, implicit chemistry and a plasma containing oxygen. Sectional populations and separate stripped streams are unsupported. The default `interface_cx=None` leaves this process off.

```python
from rincewind.radhydro import InterfaceCX, Medium

cx = InterfaceCX(speed=speeds, sigma=cross_sections, energy=line_energies,
                 photons=line_yields, cascade=cascade_energies,
                 column=5.e14, area=1.)
medium = Medium(clouds=clouds, layers=3, exchange_depth=.1,
                implicit=True, interface_cx=cx)
```

| Input | Axes | Meaning |
|---|---|---|
| `speed` | speed | Increasing positive collision speeds in cm/s |
| `sigma` | speed, charge | Total single-electron capture cross section in cm² |
| `energy` | line | Line energy in eV |
| `photons` | speed, charge, line | Mean photons per capture, in the same line order |
| `cascade` | speed, charge | Total energy in all emitted photons per capture, in eV |
| `column` | scalar | Maximum column of gas-phase H nuclei traversed, in cm⁻² |
| `area` | scalar | Multiplier of the equivalent spherical surface, default 1 |

The charge axis is **6, 7, 8**, in order of incident charge. The line axis is yours to define. For example, include both O VI lines, the O VII forbidden, intercombination and resonance lines, and O VIII Lyα. The sum of their mean energies must fit within the bolometric cascade. A single speed specifies constant yields. The solver interpolates cross sections and their products with each yield linearly in log speed. It holds the endpoint values outside the table.

[AtomDB ACX2](https://acx2.readthedocs.io/en/latest/) provides H-donor cascades and velocity-dependent cross sections for many highly charged ions. Check which ions use approximate shell populations. In particular, the total [O⁶⁺ + H cross section](https://www.nifs.ac.jp/report/nifs_proc_91.pdf#page=137) alone does not fix the O VI doublet yield. The test tables are synthetic.

## How many ions encounter neutral H?

The exposed area $A$ is the total equivalent spherical surface times `area`. The incident flux uses its projected area $A/4$. The returning mass-equivalent rate is

$$
F = \max\left(0, \rho_h \langle|v|\rangle A/4 - \dot M_{\rm grow}\right).
$$

The solver subtracts **gross** growth into this stream during the same step. Condensing ions already leave the diffuse inventory and follow the cloud chemistry. If condensation exceeds geometric interception, this stream has no returning flux. Shedding does not cancel this subtraction.

The mean speed is that of an isotropic Gaussian shifted by the bulk slip. Its one-dimensional variance is $k_BT_h/m_{\rm O}+2k_h/3$, where $k_h$ is diffuse turbulent energy per unit mass. All encounters use this single speed. The model averages neither the cross sections nor the yields over the velocity distribution. It ignores cloud internal velocities, directional stresses and magnetic exclusion. The area multiplier is independent of any wrinkling or stretching used in the mixing law.

Take $N_0,N_+,N_2$ to be the numbers of H I atoms, protons and H₂ molecules in the skin. The effective **atomic donor** column is

$$
N_{\rm H}=N_0+N_++2N_2,\qquad
C = \frac{N_0}{N_{\rm H}}
    \min\left(\mathrm{column},\frac{N_{\rm H}}{A}\right).
$$

At fixed mass, increasing area can thin the column. The prescription replaces a distribution of paths through the skin by one path. Hold the outer layer mass fraction fixed when refining the interior. With integer `layers=L` and default `exchange_depth=1`, the outer fraction is $1/L^2$. A single layer uses the mean neutral fraction of the entire cloud.

## Returns and competing reactions

Order the beam by charges 5 through 8. The only nonzero entries in the column generator are $Q_{q-1,q}=\sigma_q$ and $Q_{q,q}=-\sigma_q$ for $q=6,7,8$. The return probability is $P=\exp(CQ)$. Charge 5 terminates this encounter. Further capture and ionization during passage are neglected. Subsequent reactions in the diffuse phase can connect all nine stages.

For one incident ion of charge $i\ge q$, the expected number of captures at $q$ is $\sum_{j<q}P_{ji}$. For bare oxygen at small $C$ the three yields of capture events, in order of occurrence, approach $\sigma_8 C$, $\sigma_8\sigma_7 C^2/2$ and $\sigma_8\sigma_7\sigma_6 C^3/6$. They each approach one for large $C$ if all three cross sections are positive.

Try a beam of bare oxygen with equal cross sections.

```python
import numpy as np
from rincewind.radhydro.cx_beam import captures, passage

for depth in (.01, 1., 100.):
    returns = passage(np.full(3, depth))
    print(depth, captures(returns)[:, -1])  # counts at q = 6, 7, 8
```

[The beam calculation](../rincewind/radhydro/cx_beam.py) evaluates the exponential without subtracting nearly equal probabilities. For $t_q=C\sigma_q$ and $t_5=0$, $P_{ji}$ is the product of $t_{j+1}$ through $t_i$ times the signed divided difference $(-1)^{i-j}\exp(-\cdot)[t_j,\ldots,t_i]$. This last factor is the integral of $\exp(-\sum_r u_r t_r)$ over the unit simplex. Sorting the nodes and integrating piecewise gives positive combinations of the moments in `_moments`. [Independent tests](../tests/test_cx_beam.py) include vanishing and coincident rates.

Each stream adds $(F/M_h)(P-I)$ to the diffuse oxygen rate matrix. A positive backward Euler solve includes impact, photoionization, Auger jumps, recombination and other enabled rates. Its endpoint populations set the event counts. The skin H balance uses those same counts and its ordinary ionization and recombination rates. The nonlinear iteration checks the incident light, the neutral column and thermal balance. Overdrawn donors cannot pass the step. Reduce `change` or `max_step` to check time resolution.

## Molecules in the skin

Add `molecular=Molecular(...)` to `Medium` to [follow H₂](molecular-wind.md). Breakup supplies donors in the same step. Each H I atom used for exchange can also reduce the formation of H₂ on grains. The solver evaluates both molecular event counts and heat **after** updating the donors.

To see the coupling, write $x_0,x_+,x_2$ for the fractions of skin H nuclei in H I, H II and H₂. Let $k_f$ be the pairing rate per H I and $k_b$ the breakup rate per molecule in s⁻¹. Forming one molecule consumes two atoms, so $k_f=2 R n_{\rm H}$ for the [grain formation coefficient](h2-bounds.md) $R$. Let $u,d$ be the ordinary ionization and recombination rates per H I and H II. At fixed rates the final molecular fraction is

$$
x_2'=\frac{x_2}{1+\Delta t\,k_b}+a x_0',\qquad
a=\frac{\Delta t\,k_f}{1+\Delta t\,k_b}.
$$

Compared with the implicit solution without surface exchange, $c$ captures per H nucleus change $(x_0',x_+',x_2')$ by

$$
\frac{c\,(-1,\,1+a,\,-a)}{1+\Delta t(u+d)+a(1+\Delta t\,d)}.
$$

The changes sum to zero. Use the positive expression for $x_2'$ even near donor exhaustion. [Tests](../tests/test_molecular_cx.py) compare this response with a three-state matrix solve, then illuminate an initially fully paired cloud.

**Oxygen takes no electrons directly from H₂ in this model.** Laboratory cross sections for net single capture on H₂ are $(4.24, 4.5, 5.3)\times10^{-15}$ cm² per molecule at total oxygen energies $7q$ keV for $q=6,7,8$ ([Machacek et al., Table III](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=916032#page=4)). An accessible column of $2\times10^{14}$ H₂ molecules per cm² can therefore matter. H₂ and H I would compete for the same ions. H₂ can also donate two electrons. An atomic capture table alone cannot predict the spectrum of a molecular target. A resolved, mostly atomic skin can screen a more molecular interior.

## Energy and observables

Local neutrality assumes a compensating free-electron current from diffuse gas to skin with negligible mass and work. The cloud receives the H ionization potential as binding energy. For a capture at $q$ the diffuse heat is $I_{q-1}-I_{\rm H}-E_{\rm cascade}$. A negative value cools the diffuse gas. The total radiated loss is $E_{\rm cascade}$.

Line photons enter the diffuse field isotropically, without an additional absorption step inside the parent cloud. Linear splitting between group centers preserves energy and photon number. Place centers on important lines, especially near ionization edges. A group across an edge can create spurious ionizations. Photons outside the range of centers and the rest of the cascade escape without feedback. Resonant trapping and immediate occultation by the parent cloud are omitted.

Photons placed in a Lyman–Werner band start with the same distribution of H₂ opacities as continuum photons. The [H₂ transitions near the O VI doublet](https://arxiv.org/pdf/astro-ph/0110515#page=28) can overlap either line depending on relative velocities and rotational populations. Use `cx_photons` for intrinsic line emission. Band transfer cannot predict the absorption of an individual O VI line.

`wind.phases(state)` reports rates from the last accepted step with leading axes **shell, stream**. `wind.transfers(state)` integrates the first five entries over time and the domain.

| Key | Last rate or property | Integrated quantity |
|---|---|---|
| `cx_captures` | captures/s by incident charge 6, 7, 8 | captures |
| `cx_photons` | photons/s in input line order, including out-of-grid lines | photons |
| `cx_radiated` | bolometric power in erg/s | erg |
| `cx_unresolved` | power outside the group representation in erg/s | erg |
| `cx_heat` | signed diffuse heating rate in erg/s | erg |
| `cx_speed`, `cx_column` | collision speed in cm/s and H I donor column in cm⁻² | |
| `cx_flux`, `cx_growth` | returning and condensing mass rates in g/s | |

These quantities start at zero. The spectral and bolometric entries describe the **same** emitted energy. The bolometric loss is already in `state.energy`. With `self_light=True`, the resolved lines enter `state.photons` once. With feedback off they still appear in `radhydro.intensity(...)["wind"]`. `Medium.interface_light` and `state.medium.interface` refer only to mixing emission. Ionic columns always follow the updated populations.

`wind.inputs.medium.interface_cx.energy` retains the line energies in erg. Its `groups` array gives the fraction of each line assigned to every photon group.
