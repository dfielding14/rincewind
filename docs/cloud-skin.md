[Coupled wind](radhydro.md) · [Mixed parcels](interface-law.md) · [Numerical tests](../tests/test_cloud_skin.py)

# Which part of a cloud mixes with the wind?

[Try turbulent transport between cloud layers](cloud-interior.md) if the surface exchanges heat or material with a sheltered core.

An ionized surface and a sheltered interior can have different heat content and depletion of metals into grains. By default `Medium(exchange_depth=1.)` uses a cloud average for the interface and exchanges material throughout the cloud. To restrict growth and shedding to a single stirred outer layer, choose its **fraction of the cloud mass**. This is a model parameter. It is independent of the optical depth and the number of interior layers.

## Compare two donors on the same grid

```python
from rincewind.cloud_laws import MixingParcel
from rincewind.clouds import Clouds
from rincewind.radhydro import CloudSeed, Medium, Wind, hydrogen

clouds = Clouds(0., 0., 1.e30, 8.e11, law=MixingParcel(cooling_path=True))
for depth in (1., .1):
    medium = Medium(clouds=clouds, layers=(.6, .3, .1), exchange_depth=depth)
    wind = Wind([0., 3.e18, 6.e18], 3.e18, hydrogen([15., 20.]),
                photons=1.e46, medium=medium, max_step=5.e8)
    start = wind.initial(1., 1.e6, 1.e7, ions=[0., 1.], clouds=CloudSeed(3.e-25))
    end = wind.advance(start, 2.e9)
    ionized = wind.phases(end)["fractions"][0, 1:, 1]
    budget = wind.transfers(end)
    print(depth, ionized, budget["growth"], budget["shedding"])
    print(wind.residuals(end)["energy"]/start.initial[2])
```

The first shell's H II fractions run from the center of a cloud to its surface. The two masses are gross transfers in grams. With the whole cloud participating, the central ionized fraction reaches $3.9\times10^{-4}$. With the surface donor it stays near $3.8\times10^{-7}$. Both surfaces reach about 14% ionization. Shedding exceeds growth in both cases. Check the relative energy residual on the second line of output. This short two-shell calculation illustrates the local exchange law.

With explicit layer masses the normalized last fraction must equal the chosen depth. With `layers=4, exchange_depth=.1` the code splits the inner 90% into three layers and reserves the outer 10% for exchange. Try `layers=8` at the same depth to refine the interior. A depth below one requires clouds and at least two layers. Small depths can shorten the timestep because the solver resolves turnover of the skin.

For 3, 5 and 9 automatically spaced layers at depth 0.1, the first shell's mass-weighted ionized fraction stays near 0.01496. Its central value falls by several orders of magnitude as shielding improves. At 9 layers reducing `max_step` to $10^8$ s decreases the shed mass by 3.3%. Refine both the cloud grid and timestep before using these values quantitatively.

## Follow the material and heat

The cloud volume depends on the sum of all thermal enthalpies at the confining pressure. Radius, mean density contrast and drag use this volume. The interface instead uses the skin's specific pressure $P/\rho$, ions and depletion to calculate its temperature, cooling and emission. The stopping condition follows the skin as it changes. The spectrum per unit radiated energy is estimated at the start of the source step as in whole-cloud exchange.

Let $G$ and $L$ be the masses gained and shed. At a boundary enclosing mass fraction $b$, the inward transfer is $b(G-L)$. During net loss material flows outward to replenish the skin. Every crossing carries its donor's ions, grain masses, grain counts and thermal enthalpy. The mass fractions stay fixed. Condensing hot material arrives with the skin's mean thermal enthalpy per gram $h_s$ during the step. Stripping returns the same $h_s$ per gram to the wind. Total cloud enthalpy changes by $(G-L)h_s$, so its mean can change. Gas changing phase carries its ionization energy separately. The wind-origin tracer remains a single mean per cloud stream.

The [transfer calculation](../rincewind/cloud_skin.py) treats each layer as stirred. For mass $m(t)$ receiving material at rate $I$ with specific abundance $y$, its own abundance obeys $m\,dz/dt=I(y-z)$. Integrate this with steady mass rates and constant $y$ over a source step. Use the mean $z$ from that integral as the outgoing abundance. Solve for the mean donors of adjacent layers and a single diffuse donor shared by all streams. Outflow and inflow then carry exactly the same inventory on either side of each boundary.

**Balanced exchange leaves the core untouched.** Growth and stripping occur in the same stirred region. Without internal mixing, progressively thinner skins allow progressively less original material to reach the wind. Under net stripping, finite layers smear sharp transitions and can expose grains early. Splitting and merging conserve the layer inventories but assume that the relative layer structure survives. Grain survival also depends on the time spent in hot gas and on grain processing during mixing, which this transfer rule does not model.

## Let the surface radiate over time

By default the condensing gas promptly radiates its excess thermal enthalpy and dissipated relative kinetic energy. How would the ionization and emission change if some of this energy stayed in the mixed gas? Try the following in a run with evolving ions.

```python
from rincewind.radhydro import Medium

model = Medium(clouds=clouds, layers=3, exchange_depth=.1,
               implicit=True, skin_heat=.25)
```

For an increment of condensing mass $\Delta M$ the surface receives

$$
Q_{\rm skin}= \epsilon\,\Delta M\left(h_h-h_{\rm skin}
                       +\tfrac12\Delta v^2\right).
$$

Here $\epsilon$ is `skin_heat`. The solver removes the same energy from the prompt spectrum and adds it to the implicit enthalpy equation in the outer layer. Evolving ions and grains can then radiate it, or the cloud can keep the heat and expand. `wind.transfers(state)["skin_heat"]` reports cumulative energy received in erg. This transfer is internal. The estimated emission from escaping parcels and the loss of eddy energy in condensation remain prompt. Dissolved remnants have no skin to heat.

This experiment assumes an attached layer with the bulk velocity of its cloud. Heat follows the outer layer through [splits, mergers and sorting](cloud-collisions.md). The transfer changes the next step's rates through the skin state. It does not evolve a new population of detached mixing parcels. In particular, `slip_heat` in the [return-time calculation](parcel-cooling.md) changes the estimated time to cool and `skin_heat` changes where the energy goes. Test these assumptions independently. Vary the participating mass, the other layer weights and the timestep. A heated layer may expand faster than pressure can equilibrate.

Check `radhydro.cloud_checks(wind, state)["surface_volume_fraction"]`, the fraction of the cloud volume in its last layer. A hot surface with only 10% of the mass can occupy nearly all the volume. The wind then sees a large cross section even if much of the original dense core remains. Compare the mass in a specified temperature interval to the full mass in the cloud streams.
