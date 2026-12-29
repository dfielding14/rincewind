[Initial flow and boundaries](halo-accretion.md) · [Halo scales](halo-scales.md) · [Background spectra](halo-uvb.md) · [Columns and luminosity](halo-observing.md) · [Ion response times](halo-response.md) · [Study driver](../study/halo_flow.py)

# Can an accreting halo ionize itself?

Start with a steady, spherical cooling inflow. Let it radiate into a transparent universe, then let other parts of the halo absorb its light. Compare the gas temperature, supply to the center and ionic columns at the **same elapsed time**. The driver uses `radhydro.Wind` with zero mechanical input, zero stellar radiation and no clouds. The sonic radius $R_s$ sets the inner resolution and the clock. It describes the **initial** flow. The transition can move or disappear.

## Try two runs

From the repository root, use a compute environment with NumPy, SciPy and JAX. This short hydrogen exercise needs no external data.

```python
import numpy as np
from rincewind import radhydro
from study.halo_flow import build
from study.halo_scales import Halo

h = Halo(1.e11, redshift=0.)
gas = radhydro.hydrogen()
for case in ("dark", "self"):
    model, start, p = build(h, gas, .01, case, cells=48, annuli=12)
    end = model.advance(start, .1 * p["rs"] / h.v200)
    column = radhydro.columns(model, end, [.2 * p["rs"]])
    print(case, float(column[0, 0]), float(end.boundary[0, 0] / (p["mdot"] * end.time)))
```

The first number is H I per cm² through both halves of the sphere. The second is total mass through the sink divided by the nominal supply over the same interval. This gas was close to the center initially.

## Evolve ten elements

Use the separate [112-ion atomic archive](sarkar.md#specify-the-wind). Prepare grouped spectra as in [Illuminate a cooling flow](halo-uvb.md). Use a new directory for each run. Run the driver as a module from the checkout.

```bash
for case in adiabatic cie dark self; do
    python -m study.halo_flow allpaper.npz "runs/$case" "$case"
done
for case in uvb both; do
    python -m study.halo_flow allpaper.npz "runs/$case" "$case" --sky uvb/fg20.npz
done
python -m study.halo_catalogue allpaper.npz summary runs/{adiabatic,cie,dark,self,uvb,both}
```


| Case | Ion fractions | Radiative losses | Absorbed light |
|---|---|---|---|
| `adiabatic` | CIE | Zero | None |
| `cie` | CIE | All per-ion emission | None |
| `dark` | Time dependent | All per-ion emission | None |
| `self` | Time dependent | All per-ion emission | Gas |
| `uvb` | Time dependent | All per-ion emission | External background |
| `both` | Time dependent | All per-ion emission | Gas and background |

CIE is collisional ionization equilibrium. The dark and illuminated finite-rate runs advect the charge states, include photoionization when light is present, and pay the energy cost of changing the ionization inventory. CIE assigns this inventory separately. The zero-loss control starts with an entropy gradient left by cooling. It need not remain transonic. The optional `pie` case assigns instantaneous ionization equilibrium with both sources and also accounts for assigned binding energy separately.

## What does the clock measure?

To vary the force on the gas, try a [central galaxy inside an NFW halo](halo-potential.md).
The same initial sonic radius will generally require a different supply.

The default choices are $M_{200c}=10^{12}\,M_\odot$, $z=0$, $R_s/R_{200c}=0.01$ and metal/H number ratios 0.3 times those in the atomic archive. Hydrogen and helium keep their original number ratio. The potential is a singular isothermal sphere truncated at $R_{200c}$. The [transonic initializer](halo-accretion.md#what-does-the-initializer-solve) uses dark per-ion CIE losses and zero gas Bernoulli parameter at the truncation. Check [how much mass fits](halo-scales.md) for each new choice of `--mass`, `--redshift`, `--sonic` and `--metallicity`. In particular a large $R_s$ can require more baryons than the halo contains.

The default profiles give $R_s=2.12$ kpc, $V_{200c}=142.6$ km/s and a supply of $4.50\,M_\odot$ per year. The age of the final snapshot, $10 R_s/V_{200c}$, is 145 Myr. The initial travel time from $R_{200c}$ is 8.35 Gyr. Holding the potential and radiation field fixed over the latter time is a substantial idealization. Use `--clocks 0 .01 .1` for a short test or choose a longer series. The model includes neither rotation nor galactic feedback. Photons cross the empty inner cavity and the halo instantaneously.

The outer boundary supplies the original mass rate and entropy while the flow there is inward. The pressure can change. By default the initial and fresh gas both have dark CIE ions. With `--initial supply`, arriving ions balance the unattenuated background. With `--initial sky`, the initial shell fractions also balance the attenuated sky at their original densities and pressures. Compare these choices for dilute gas with long recombination times. Vary `--sky-redshift` alone to isolate the effect of changing the background at fixed halo structure.

To [let the background evolve](halo-uvb.md#let-the-background-evolve) during a run, use `--evolve-sky`. Incoming charges keep their initial prescription even as the incident spectrum changes.

## When can a change at the outer edge matter?

Compare the instantaneous inward rate `-flow[0, 0]` and the cumulative
mass `budget_boundary[0, 0]` delivered to the sink. If the two halos
receive the same cumulative supply at the edge, a shortfall at the
sink equals extra mass still inside the halo. A steady solution
requires the same rate everywhere. Matching the original sonic radius
in a new steady solution can require **changing the supply**.

An inward pressure signal travels at $v_r-c_s$. To check whether the
boundary could have influenced a feature, integrate $dr/dt=v_r-c_s$
from the outer edge using the saved profiles. Before interpreting a
late change, repeat with a different reservoir. Radiation in the
default transfer calculation responds immediately, even at radii the
sound wave has yet to reach.

## Read a snapshot

`0.npz` is the initial state, `10.npz` is the last default snapshot and `checkpoint.npz` allows `model.resume(path)` with the same setup. Snapshot fields use cgs units except `mass_msun`, temperature in K and dimensionless labels. `flow[:, 0]` is the instantaneous **outward** mass rate at each face. `budget_boundary[:, 0]` records signed cumulative **exports** at the inner and outer faces. `budget_energy[:2]` contains emitted and absorbed energies in erg. The flux stored in each shell belongs to the last accepted step. At time zero it is the initial guess, which may omit self-light.

The catalogue recomputes the instantaneous field from each saved state. `summary/columns.csv.gz` contains projected columns in cm⁻². `evolution.csv` includes intrinsic bolometric luminosity and the net power above the unperturbed sky. `groups.csv.gz` and `shells.csv.gz` separate emission, escape and absorption. In `self` and `both`, the same energy can be absorbed and radiated again.

Before interpreting a result, double `--cells`, double `--annuli` and try `--refine 2` separately. Check `residual_mass`, `residual_energy` and `budget_floor_heat`. Compare the width and radius of the temperature drop and the column on both sides of it. Repeat with a different central cutout (`--cut`, in units of $R_s$). The gas may form a thin cold core where the result is sensitive to omitted charge exchange, neutral excitation, molecular chemistry and dust.

## Resolve a small opaque core

Suppose an opaque sphere of radius $r$ covers only part of a sky annulus
whose outer radius is $b$. The transport calculation averages the path
through the gas over the annulus. Even the **average** optical depth can be
very large. In this limit the whole annulus appears opaque. The apparent
area of the sphere is then $\pi b^2$. The true area is $\pi r^2$. Photon
conservation can be excellent even while too many photons reach the core.

If an absorption front lies near $0.02R_s$ and the sink is at $0.01R_s$,
try the following options on a radiating halo.

| Trial | Options |
|---|---|
| Align rays with inner gas cells | `--cut 0.01 --align-rays 0.025 --annuli 40` |
| Double the angular resolution at fixed gas mesh | `--cut 0.01 --align-rays 0.025 --annuli 80 --rays-per-shell 2` |

With alignment on, `--annuli` counts **only the outer annuli**. The grid
adds one annulus per complete shell inside the chosen radius and four
across the empty cavity. `--rays-per-shell` multiplies both inner counts.
Use `align_rays=.025` and `rays_per_shell=2` in `build`. The actual grid
is in each snapshot's `annuli` array. The gas mesh stays the same.

Keep the entire moving front inside the aligned region. A partially
transparent shell can still have a range of optical depths across it.
Compare the H I mass in a fixed radial interval, the radius of the front
and the accretion rate. Repeat on a finer gas mesh. Without
`--align-rays`, the original sky grid and total annulus count are unchanged.
