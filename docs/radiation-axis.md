[Manual](README.md) · [Flow tube spectra](projections.md) · [Cloud shielding](radiation-clouds.md)

# How much direct starlight gets through a flow tube?

Place an isotropic point source at the origin. Follow a straight ray inside the wind to the near outer face, taking any cavity inside the grid to be transparent. **The result describes one direction.** The tube area alone cannot determine the total ionizing light escaping a galaxy.

## Try a cloudy wind

Use a coupled wind archive or make a small flared tube for practice.

```sh
python -m rincewind.bubble .1 50 5 --flared 1.5 --n 32 --clouds .2 .3 1e-5 .0158 \
    --end .5 --frames 4 --out output/cloud-tube.npz
```

```python
import numpy as np
from rincewind.observables import Units
from rincewind.radiation import blackbody, groups
from rincewind.radiation.axis import axis_transmission, hydrogen_floor

units = Units(length_kpc=.5, velocity_kms=100., mass_msun=1.e7)
gas = units.to_radiation(X=1/1.4, mu=.61)
bins = groups(4)
stars = blackbody(bins, 4.e4, 1.e53)  # photons/s over all directions, 13.6 eV to 1 keV

with np.load("output/cloud-tube.npz") as wind:
    light = axis_transmission(wind, gas, bins, stars, ionization="hydrogen")
    print("Minimum allowed transmission", hydrogen_floor(wind, gas, bins, stars))

print("Chance the central ray hits a cloud", light["covering"])
print("Fraction of photons transmitted along the axis",
      light["transmitted_per_sr"].sum() / light["emitted_per_sr"].sum())
print("Largest fractional H balance error", light["ion_balance"])
```

With these illustrative scales and source, the last frame of the practice run gives about **3.6% covering** and **95.8% axial transmission**. Even rays that miss every cloud can lose photons to the diffuse gas. Transparent clouds count toward covering but absorb no light.

Use `frame=0` for the first snapshot. `energy` gives group energies in eV. `emitted_per_sr` and `transmitted_per_sr` give photons/s/sr per group. For a source emitting $Q_g$ photons/s in group $g$ and effective optical depth $\tau_g$ along the axis, they are $Q_g/(4\pi)$ and $Q_g e^{-\tau_g}/(4\pi)$. Divide the latter by the outer radius squared in cm² to obtain the photon flux there.

## Choose the ionization model

- `ionization="fixed"` (default) holds H and He fractions at their collisional equilibrium values. To prescribe either phase, supply `hot_fractions` or `cold_fractions` in the order H I, H II, He I, He II, He III. For example, `cold_fractions=[1, 0, 1, 0, 0]` makes every cloud neutral.
- `ionization="hydrogen"` solves stationary H balance in both phases. Helium contributes mass only. This **mean-field approximation** exposes every cloud in a cell to the same mean radial flux. It cannot distinguish illuminated clouds from those in shadow. See [ionization of cloud surfaces](radiation-clouds.md#ionization-of-cloud-surfaces) for assumptions, convergence checks and solver options.

## Why does the spherical solver work here?

The diffuse density and pressure in `q` already use the tube volume $V=\int A(r)\,dr$. In a temporary spherical shell of volume $V_s$, the code scales each class's cold mass and count by $V_s/V$. This preserves cloud size, number per volume and expected hits along $\Delta r$. The star's flux still dilutes as $1/r^2$ because the tube walls do not guide the photons.

For prescribed fractions this mapping is exact for the mean transmission of the [Poisson cloud model](radiation-clouds.md#how-cloud-size-enters). Clouds must be dilute and small compared with the local tube width. Changing the opening angle while keeping all local densities and cloud sizes fixed leaves this ray unchanged. Extended sources, diffuse cooling light and scattering require information about other rays and are excluded.

## A limit from covering and recombinations

How faint can the direct beam get, even if the sizes of the neutral cores are unknown? The function `hydrogen_floor` gives a **lower bound** on mean photon transmission integrated over the supplied bands. It assumes that hydrogen is the only absorber and source of free electrons and is in local stationary balance. It does not apply to arbitrary fixed ion fractions, an ionization front sweeping up neutral gas, or additional opacity from dust, helium or metals.

Consider one cell. Measure all photon rates per steradian as fractions of the initial stellar rate per steradian. Each absorbed photon ionizes one atom. Neither phase can absorb more photons than it would recombine if fully ionized. The maximum rates $R_h$ and $R_c$ follow by integrating $\alpha n_{\rm H}^2 r^2\,dr$ through the cell, with a factor of cloud volume fraction for $R_c$. Here $\alpha$ is the recombination coefficient and $n_{\rm H}$ is the hydrogen density **inside** the phase. Divide both integrals by the stellar rate per steradian.

Independently, let $g$ and $c$ bound transmission from below if only one of the two opacities were applied.

- For the hot gas, $g = \exp[-n_{\rm H}\,\sigma_{\max}\Delta r\,\alpha/(\alpha+C)]$. The neutral fraction cannot exceed its collisional equilibrium value. $C$ is the impact ionization coefficient and $\sigma_{\max}$ is the largest H I cross section anywhere within the illuminated groups, including their edges.
- Even opaque clouds leave a fraction $c = e^{-\lambda}$ of rays clear, where $\lambda$ is the expected number of hits. For each class the code also limits the absorbing area of a cloud by the sum of its hydrogen atoms' cross sections.

Start at the inner face with $b=1$. For each successive cell, set

$$
b_{\rm next}=\max(bgc,\ bg-R_c,\ bc-R_h,\ b-R_h-R_c).
$$

The first term follows from attenuation by the two opacities. For the second term, first account for the hot opacity alone. For the *same* hot opacity, adding clouds can only reduce the number of photons absorbed by hot gas. It removes at most $R_c$ photons. The third term exchanges the roles of the phases and the fourth uses both recombination limits. Each term increases with $b$, so inserting a lower bound at the inner face still gives a lower bound at the outer face.

At fixed mass, subdividing clouds increases the area they present to the beam. Their maximum recombination rate stays the same. If the starburst supplies many more photons than both phases can recombine, even complete coverage cannot make the wind opaque.

### What if clouds shadow one another?

The exponential clearance assumes independent Poisson encounters. If half the rays are blocked in each of two cells, independent screens let a quarter of the light through. Two screens blocking opposite halves let none through.

Set `hydrogen_floor(..., poisson=False)` to allow for correlations. Let $d$ be the sum of the clouds' maximum blocking areas per unit beam area in the cell. This is at most the expected number of hits. Even if all the clouds lie along previously clear rays, they can intercept at most $d$ times the **initial** beam. Replace $bc$ in the first and third terms of the recurrence by $\max(0,b-d)$.

Both bounds concern the **mean over representative rays** near the axis. The beam must sample each cell's tabulated densities, cloud areas and filling fractions. Clouds should be small compared with their distance from the source, the tube width and the scales on which the profiles vary. Neither bound is a guarantee for an individual sightline.
