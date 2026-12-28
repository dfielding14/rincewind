[Dust physics](dust.md) · [Cloud capture law](interface-law.md) · [Source](../rincewind/radhydro/grain_passage.py) · [Tests](../tests/test_grain_passage.py)

# Dust returned by a cooling interface

Gas can leave a cloud, mix with the wind, cool and return. Counting only net mass growth misses the thermal sputtering of grains in returning cloud gas. This distinction matters even when most of the original gas is cool at the time of observation, as [Hu & Gronke (2026)](https://arxiv.org/abs/2607.05524) show in cloud-crushing simulations.

The wind already erodes grains at the temperature of each resolved phase. **Use this option only when a successful capture also passes through an unresolved hot layer.** Given a medium with dust and independent cloud streams, enable it with

~~~python
from dataclasses import replace
from rincewind.cloud_laws import MixingParcel

law = MixingParcel(cooling_path=True, deterministic=True)
clouds = replace(medium.clouds, law=law)
medium = replace(medium, clouds=clouds, capture_dust=True)
~~~

Supply this medium to a new `Wind`. Capture requires a finite isobaric cooling time. This parcel law assumes a fixed descent time and a constant escape probability per unit time. Alternatively use the [head and tail model](cloud-growth.md) with, for example, `CloudTail(cooling_fraction=.98)`. Enabling grain processing leaves the mixing law and its prompt radiation unchanged. A different depletion can affect subsequent rates.

## Which grains participate?

For a whole cloud with hot capture $G$, stripping $L$, and initial and final masses $M$ and $M'$, let $A=M'+\sqrt{M M'}$. The [transfer solver](../rincewind/cloud_sources.py) leaves $G'=GA/(A+L)$ of the hot donor and $M'-G'$ of the original cold donor in the cloud. Using the full gross $G$ here would process material stripped again during the same substep.

When `exchange_depth < 1`, the [surface transfer solver](../rincewind/cloud_skin.py) finds these amounts separately. It transports a label for the hot boundary and one for each original layer under the same mass fluxes. Only the captured boundary material and the surviving **original outer layer** can pass through the mixing region. The clock uses that layer's temperature and composition. Material transported outward from the interior joins the exposed reservoir on the next substep. Surviving grains and released gas go to the same layers as their donor.

In the default blend the capture clock assigns $r$ grams of resident gas per gram of hot gas, where

$$
r = \frac{f_\mathrm{mix}}{f_\mathrm{cool}}
   \left(\frac{(P/\rho)_h}{(P/\rho)_c}\right)^{1/2}.
$$

Both temperatures in this ratio are thermal. Zero hot feed gives no erosion by capture. In `MixingParcel` the two feed rates determine this ratio. In `CloudTail`, the head loses material and the tail also collects it. **Applying the clock's trial composition to all the collected gas is an extra assumption.** The supply of resident gas from the head alone can be much lower.

With a [shocked wind or several blends](cloud-mixtures.md), use $r_i=(1-x_i)/x_i$ for hot fraction $x_i$ in each returning blend. The [choice of `donor_ratio`](cloud-mixtures.md#what-if-the-cloud-is-supported-by-turbulence) can change grain survival through this ratio. Its share of the captured wind, cooling time and radius decrement can all differ from those of the other blends.

For a single blend the operator samples grains in $G'$ and $r G'$. Each sampled mass flux times its cooling time gives the mass in transit. Sum the resident mass in transit over all blends and limit it to the surviving resident mass available in each stream. Sum the hot mass in transit over all blends and streams and limit it to the diffuse mass in that cell. If necessary, reduce both donor samples by the same factor, first per stream and then across the cell. Material outside these bounds transfers normally with no extra erosion.

The operator processes each donor and each layer separately before combining the survivors. The cycled cold mass is capped at the available amount. The wind retries the step if the requested fraction exceeds the cloud step limit. Over many steps, the same grains can participate repeatedly. Histories are mixed within each size bin. Use the [size grid](dust-evolution.md) for a population with a range of exposure times.

In the output of `wind.transfers(state)`, `dust_capture_processed` counts grain mass selected for these passages, even when the available cooling energy is zero. `dust_capture_eroded` counts the amount removed. Both are grams, with rows for the hot and resident donors and columns for graphite and silicate. The hot donor can include material shed by clouds in the same substep. Repeated exposure can make the first sum exceed the inventory. **Both erosion rows are already included in the cloud row of `dust_eroded`.** Gross exchanges in `dust_received` retain their usual meaning.

## What does a passage cost?

By default use the same initial specific energy, kinetic temperature of the cold donor and cooling table as the [capture clock](../rincewind/radhydro/capture.py). The initial energy includes any configured `slip_heat` and `capture_eddy_heat`. In a wind with time-dependent ion populations it also includes the actual donor ionization energy. The interior of the path uses collisional ionization equilibrium (CIE) at fixed gas abundances and pressure. For material $j$ the radius decrement is

$$
\Delta a_j = \int_{h_c}^{h_m}\frac{n_{\rm H}\,Y_j(T)}{\mathcal L(h)}\,dh.
$$

Here $h$ is specific enthalpy including any ionization contribution, $\mathcal L=-dh/dt$ is the positive cooling power per mass and $Y_j$ is the [default thermal erosion coefficient](dust-evolution.md) or the one selected in the mixture. If both rates scale with density, a completed passage is independent of pressure. The *probability* of completion still depends on pressure. Collisional de-excitation can break the cancellation.

The carrier receives sputtered nuclei as neutral gas. Its mass, momentum, total energy and ionization potential are unchanged by this step. For a tail with `cooling_fraction` $p$, stop at $h_c+(1-p)(h_m-h_c)$, where the gas meets its capture criterion. Let $q$ be the thermal enthalpy and relative kinetic energy lost per gram of captured hot material, after reserving any stirring work and `skin_heat`. If the trajectory costs more, stop earlier at $h_m-q/(1+r)$. Include the chosen fraction of the energy lost by the captured wind eddies in $q$. Exclude losses of escaping parcels. **Do not add the CIE energy drop to the radiated energy.**

For a [time-dependent ion calculation](parcel-cooling.md#returning-the-cooled-ions), set `capture_nei > 0`. Grains then erode at the evolving temperature and hydrogen density of each returning blend. The capture test measures the loss of excess thermal enthalpy. A successful path continues toward the cold donor's thermal enthalpy for the charge, photon and grain calculations. Sputtered nuclei enter their own layer as neutrals after the integration. Check `capture_unsampled` for captured gas that could not complete this treatment.

## A prescribed path

Run [`python examples/grain_passage.py`](../examples/grain_passage.py) to cool gas to $10^5$ K along the bundled [solar loss curve](radhydro.md), with a fixed heat capacity for fully ionized H and He. At $P/k_B=10^5$ K cm⁻³ a parcel starting at $5\times10^5$ K takes 0.197 Myr and removes about 1 nm of radius from either material. Starting at $2\times10^6$ K takes 7.72 Myr. The decrements are 60 nm for graphite and 117 nm for silicate. A 100 nm graphite grain retains only 6.2% of its mass. A 100 nm silicate grain disappears. These results require the parcel to complete the entire descent.

For separate calculations `grain_passage.exposure` accepts a 1D temperature grid and arrays indexed by temperature along their last axis. For example, take a fully ionized gas with constant mean particle mass and a constant cooling coefficient per H nucleus pair.

~~~python
import numpy as np
from rincewind import dust
from rincewind.radhydro import grain_passage

T = np.geomspace(1.e5, 3.e6, 121)                 # K
nH = 1.e5 / T                                      # cm^-3
h = 2.5 * 1.380649e-16 * T / (0.62 * 1.673e-24)   # erg/g
power = nH * 1.e-22 / (1.4 * 1.673e-24)           # erg/g/s
t, paid, da = grain_passage.exposure(
    model, T, nH, h, power, h[-1], h[0], limit=1.e13)
ions, grains = dust.erode(model, net, ions, grains, da)
~~~

`ions` and `grains` are the inventories supplied to this example. Outputs are seconds, erg/g and cm per size bin. Pass `None` in place of `model` to `exposure` to get just the default graphite and silicate decrements, in that order. Omit `limit` to require a completed path. A stalled or unsupported complete descent gives infinite elapsed time, zero release and zero decrement. A finite residence can include time spent at a stall. Samples of both power and erosion speed are linear in $h$. The code integrates that interpolant analytically and clips the final interval to the time available.

## Limits

* Processing a fraction of a cloud and returning it immediately is a first-order approximation in time. Check the results against a smaller step and finer grain grid. No material is stored in transit. Escape, breakup, entrainment and drift can interrupt a passage. An escaping donor gets no additional erosion here and evolves at its new resolved temperature.
* Use a `CloudTail` or deterministic `MixingParcel` path. A separate stripped-gas carrier is unsupported. Each returning blend has one thermal history shared by its participating layers. With a [sectional population](../rincewind/radhydro/events.py), donor exchange and ash return occur between the two half steps for splits, mergers and bin changes. [Unequal capture](selective-capture.md#which-grains-are-exposed) in one blend and one uniform layer limits both samples to the donors available in each group of clouds. Surviving grains and released nuclei move with their own stream.
* The path uses the gas abundances of both donors. Collisional losses to grains and line emission from atoms sputtered during the same passage are omitted. Both can shorten hot passages substantially. The unmeasured hot-to-cold feed ratio often matters more than the numerical accuracy of the integral. This calculation does not calibrate that ratio or predict the number of excursions of individual grains.
* The energy allowance excludes heat reserved for the cloud even if the cloud dissolves immediately after capture and radiates the reserve. This can underestimate erosion on its last passage.
