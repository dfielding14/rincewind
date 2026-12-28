[Halo inflow](halo-accretion.md) · [Halo scales](halo-scales.md) · [Background spectra](halo-uvb.md)

# Project a spherical cooling flow

Can a halo with a large central O VI column cover much of the sky with strong absorption? In the following example the initial column at the sonic radius is $4.10\times10^{14}\ {\rm cm}^{-2}$. Yet only **0.15%** of the disk within 150 kpc exceeds $10^{14.3}\ {\rm cm}^{-2}$.

## Make a catalogue

From the repository root, use the [separate ten-element archive](sarkar.md#specify-the-wind) and new output directories. The gas starts in collisional ionization equilibrium. The second run lets the gas absorb its own light. The first lets all of that light escape. Both evolve the ions at finite reaction rates. Neither has an incident background or a wind source.

```sh
python -m study.halo_flow allpaper.npz halo-dark dark --clocks 0 .01
python -m study.halo_flow allpaper.npz halo-self self --clocks 0 .01
python -m study.halo_catalogue allpaper.npz measurements halo-dark halo-self
```

The [catalogue](../study/halo_catalogue.py) joins the following tables by run directory name and time $\tau=tV_{200c}/R_s$. Use the *initial* sonic radius $R_s$ throughout.

| Table | Quantities |
|---|---|
| `evolution.csv` | Physical parameters, instantaneous sink rate relative to initial supply, cumulative mass into the sink, cumulative floor heat, O VI inventory and covering fraction, instantaneous powers |
| `columns.csv.gz` | Impact parameter $b$ in kpc, $b/R_{200c}$ and $b/R_s$. H and O count all stages. Divide OVI by O for the column-weighted O VI fraction. |
| `shells.csv.gz` | Power per shell. Divide by `dlnr` for power per $\ln r$. |
| `groups.csv.gz` | Power integrated over each photon group, labeled by its representative energy in eV |

Columns count all velocities and have units of cm⁻². Powers in the last two tables are in erg/s. The default calculation has $M_{200c}=10^{12}\ M_\odot$, $z=0$, metal/H ratios 0.3 times those in the archive, $R_s=0.01 R_{200c}$, and 256 shells. At the initial time the area-mean O VI column inside $R_{200c}=211.55$ kpc is $2.94\times10^{13}\ {\rm cm}^{-2}$. The outermost 20% in radius contains 37% of these ions (`OVI_outer_fraction`). Changing the outer gas or its initial charges can matter even if the inner flow relaxes.

## Find where the ions lie

Work with the quantities in one snapshot. Here the last array has units of cm⁻² per shell.

```python
import numpy as np
from study.halo_observe import observe
from study.halo_scales import scaled_plasma

with np.load("halo-self/0.npz") as archive:
    s = dict(archive)
with np.load("allpaper.npz") as table:
    net = scaled_plasma(table, float(s["metallicity"]))
number = s["density"][:, None] * s["fractions"] * net.weight
b = [s["rs"], 0.5*s["r200"]]
q = observe(s["edge"], number, s["temperature"], s["ne"], net, s["background"],
            b, annuli=s["annuli"], self_light=True)
i, = np.flatnonzero((q["ion_Z"] == 8) & (q["ion_charge"] == 5))
dN = q["length_cm"] * number[:, i]
print(dN.sum(axis=1))  # [4.10e14, 3.69e13] to three significant figures
```

The contribution of a uniform shell of ion density $n_i$, inner radius $a$ and outer radius $c$ is

$$
dN_i(b)=2n_i\left[\sqrt{\max(c^2-b^2,0)}-\sqrt{\max(a^2-b^2,0)}\right].
$$

Both halves of the chord contribute. The inner cutout is empty. For absorption against a central point source, use half the central column. No material outside the computational domain contributes. The shape of this projected profile alone cannot determine the sign of the radial velocity.

## Compare extent and inventory

For gas truncated at $R=R_{200c}$, the area-mean column `OVI_mean` is exact for the cell averages,

$$
\langle N_i\rangle_R = \frac{\sum_j n_{ij}V_j}{\pi R^2}.
$$

If fraction $C$ of a disk of radius $B$ has column at least $N_t$, it contains at least $\pi B^2 C N_t$ ions. Even rearranging all the halo ions, one cannot exceed

$$
C \leq \min\!\left[1,\frac{R^2\,\langle N_i\rangle_R}{B^2 N_t}\right].
$$

For the example this bound is 29% at $B=150$ kpc and $N_t=10^{14.3}\ {\rm cm}^{-2}$. The actual area, 0.15%, comes from the spherical projection. `OVI_cover150_low` and `OVI_cover150_high` bracket that fraction to within $10^{-5}$ for the supplied grid. [`covering_bounds`](../study/halo_observe.py) splits the disk at every shell tangency. On each interval every individual shell contribution is monotonic. The sums of the smaller and larger endpoint values therefore bound the total column. Bisect ambiguous intervals until their combined area is small. Refine the **gas grid** separately to check convergence of the ionic densities.

For context, [Tchernyshyov et al. (2023)](https://arxiv.org/pdf/2211.06436#page=10) report a strong O VI incidence of roughly 90–100% around star-forming galaxies and 0–20% around passive galaxies within 150 kpc. Their matched samples include one with estimated halo masses of $10^{11.6}$–$10^{12.2}\ M_\odot$. Their fractions count selected sightlines. The model weights projected area uniformly and has no star formation indicator. Observational velocity windows can exclude fast gas and include material beyond $R_{200c}$. If the model halo is smaller than 150 kpc, the area outside it contributes zero. [Tchernyshyov et al. (2022), Table 5](https://arxiv.org/pdf/2110.13167#page=16) give disk means inferred from radial fits, grouped by **stellar** mass. See [Stern et al. (2019), §4.4](https://arxiv.org/pdf/1906.07737#page=16) for a cooling-flow comparison with a different potential, supply prescription and radial cutoff.

## How often would a change in ionization be visible?

A large difference on a central sightline can occupy very little of the halo. Use two [matched runs](halo-cooling.md) on the same grid. For example, find the area where coupling to gas light **halves** the H I column and the larger column reaches $10^{13}$ cm⁻². This cut excludes ratios of two negligible columns.

```python
import numpy as np
from study.halo_observe import column_increase_bounds

def neutral(filename):
    with np.load(filename) as s:
        return s["edge"], s["nH"] * s["fractions"][:, 0]

edge, sky = neutral("runs/uvb/10.npz")
other, both = neutral("runs/both/10.npz")
np.testing.assert_array_equal(edge, other)
lower = column_increase_bounds(edge, both, sky, 1.e13, factor=2.)
print(lower["area"], lower["outside"], lower["radius"])
```

The second density must give the **larger** column. Exchange `sky` and `both` to count increases. The output gives lower and upper bounds for each quantity. `area` is the fraction of the projected disk occupied by those sightlines, and `outside` counts only the contribution at $b\ge0.1R$. Both divide by $\pi R^2$ with $R$ the outermost radius. `radius` gives the largest qualifying $b/R$. For the default $10^{12}\,M_\odot$ halo after 145 Myr, the area for the H I decrease is about $1.7\times10^{-5}$ of the disk. All the qualifying sightlines are within $0.005R$.

To evaluate the area, write each shell as a difference of two uniform spheres. The column through each sphere decreases monotonically with $b^2$. Its two endpoint values bound it over an interval. Use the signs of the sphere weights to bound both the larger column and the difference between it and twice the smaller. Bisect uncertain intervals in $b^2/R^2$ until their total area falls below `atol + rtol * area`. The bounds assume constant densities in each shell and are subject to floating-point roundoff. A thin annulus can leave the largest qualifying radius uncertain even when the area is accurate. Vary the gas resolution, the column cut and the required factor separately.

## Separate gas and background light

The shell and group tables give powers from instantaneous transfer through the snapshot. They use the evolution's sky annuli. The powers satisfy

$$
L_{\rm bol,net}
=L_{\rm ungrouped}+L_{\rm escaping}-L_{\rm absorbed,background}
=L_{\rm intrinsic,bol}-L_{\rm absorbed,gas}-L_{\rm absorbed,background}.
$$

| Power key before `_erg_s` | Meaning |
|---|---|
| `emitted`, `escaping` | Gas photons in the modeled groups, assigned to the **emitting** shell, before and after attenuation |
| `absorbed_gas`, `absorbed_background` | Photons from the two origins, assigned to the **absorbing** shell |
| `incident`, `transmitted` | External background entering and leaving the sphere |
| `net` | Escaping gas light minus absorbed background, in the groups. It can be negative. |
| `ungrouped` | Part of the intrinsic bolometric power outside the photon groups. It escapes freely. |

At an isotropic boundary intensity $I_g$ the incident power in group $g$ is $4\pi^2R^2 I_g E_g$. Most of it may pass through the halo. Subtracting transmitted from incident then loses precision. We compute absorbed power directly from the opacity and integrated photon path. **Absorbed energy includes the cost of ionization.** The thermal energy change also depends on changes in binding and kinetic energy and on heat supplied by the temperature floor.

One transport solve with a unit isotropic sky gives the fraction of external light surviving at each shell. Reverse every path. The same fraction of isotropically emitted photons escapes from that shell. A second solve with gas sources gives the absorption of gas light. [Tests](../tests/test_halo_observe.py) compare the escaping power to a separate solve for each emitting shell. The arrays `flux_gas` and `flux_background` from `observe` are scalar photon fluxes per shell and group in cm⁻² s⁻¹. They need no further factor of $4\pi$.

When gas light is disabled, `escaping` equals `emitted` by assumption. To estimate attenuation without evolving the gas again, call `observe` with `self_light=True` and omit `annuli` to use all shell tangencies. In the adiabatic control all radiative powers are set to zero except `plasma_bolometric_erg_s`, the hypothetical loss from the assigned ions. A group power does not specify the brightness or profile of an individual spectral line.

The isolated halo driver disables charge exchange to match its dark
equilibrium initializer. When analyzing other atomic halos with `observe`,
pass the same plasma that supplied the reactions. It counts the entire
prompt [thermal charge exchange loss](thermal-capture.md) once and
transports just the energy assigned to photon groups.
