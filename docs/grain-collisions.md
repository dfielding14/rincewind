[Dust](dust.md) · [Size transport](dust-evolution.md) · [Operator](../rincewind/dust/pairs.py) · [Tests](../tests/test_grain_pairs.py)

# Do grains stick or break apart inside clouds?

An impact can move solid mass between grain sizes without changing the elemental abundances. Shattering can increase the absorbing area in a cloud and leave smaller grains that sputter rapidly after stripping. Coagulation joins two grains into one and tends to have the opposite effect.

## In a wind

```python
from rincewind import dust
from rincewind.radhydro import CloudTurbulence, Medium

grains = dust.mixture(net, sizes=8, mixing=True, small_bins=4)
medium = Medium(clouds=clouds, dust=grains, internal=CloudTurbulence(5.e5),
                grain_collisions=dust.Collisions(cutoff=1.e-7))
```

Collisions are off by default. Each cloud layer processes its own grains, using its intrinsic volume, temperature and internal motions. Without `internal` the only relative motion is Brownian. The diffuse phase retains its usual sputtering and transport. The new sizes enter accretion, absorption, scattering, radiation pressure, thermal exchange and any surface chemistry enabled in the wind.

`cutoff` [cm] sets the minimum radius of a solid collision product. Smaller fragments and remnants return all their constituents to neutral gas **before** gas chemistry and grain growth. This approximates complete destruction. Existing grains smaller than the cutoff remain available for other processes but do not collide. Try several cutoffs and refine the bins below 5 nm. Bulk solid properties and the fate of molecular-size fragments are uncertain.

Set `sticking=0.` or `shattering=0.` in `dust.Collisions` to suppress one channel. Both probabilities default to one for eligible encounters. `dust.mixture(sticking=...)` independently controls [accretion of gas](dust-evolution.md). Increase `drag` above one to test faster stopping at fixed gas conditions.

Three cumulative masses in `wind.transfers(state)` share the [dust ledger](dust.md#how-much-dust-leaves-the-wind) axes. `dust_coagulated` counts the smaller partner once per merger. `dust_ejected` counts the mass chipped off each parent, before applying the cutoff. Both can count repeated processing. `dust_unresolved` counts material returned to gas, including undersized remnants. It is **already included** in `dust_eroded`. Check `wind.residuals(state)["dust_mass"]` for closure.

## In a homogeneous phase

```python
st = dust.stokes(grains, state, sigma, radius, T, nH, nHe, ne)
new, transfers = dust.collide(grains, state, dt, volume, T, sigma=sigma, stokes=st)
returned_nuclei = transfers.unresolved @ grains.nuclei
```

Use cgs units. `state` is a `GrainState` with extensive masses and counts. Supply any stopping times divided by the driving eddy time as `stokes`, or omit both `sigma` and `stokes` for Brownian motion alone. Pass `law=dust.Collisions(...)` to change the impact model. In this standalone calculation specify any drag multiplier in `dust.stokes(..., drag=...)`. The standalone operator leaves the gas inventory to the caller.

Refine the timestep until the results converge. `transfers.change` gives the largest requested fraction of any parent cohort removed in the step. **Retry with smaller dt if it exceeds one.** The returned step in that phase has duration `dt / transfers.change` to keep both inventories positive. The wind automatically rejects steps that exceed its change tolerance.

## Encounter speeds and outcomes

Use the radius of a compact sphere of mass $m_i=M_i/N_i$ at the material density (2.2 or 3.8 g cm⁻³). For 1D cloud dispersion $\sigma$ and volume-equivalent cloud radius $R$, the outer eddy speed is $V=\sqrt3\sigma$ and the Stokes number is $s_i=t_{s,i} V/R$. [Direct gas drag](dust.md#where-comoving-grains-are-plausible) includes H, He, electrons and any H₂. The Gaussian slip variance of a grain relative to the gas adds to the thermal velocity variance of each species. Iterate to find the stopping time.

Assume an isotropic Gaussian contact velocity with zero mean. Each component has variance $k_BT(1/m_i+1/m_j)+\sigma^2 C(s_i,s_j)$. For a stationary Kolmogorov cascade, use [Ormel & Cuzzi, Eq. 16](https://arxiv.org/pdf/astro-ph/0702303#page=3) with negligible dissipation scale and $b=\min(1,1.6\max(x,y))$,

$$
C(x,y) = \frac{2b^2[x/(b+x)+y/(b+y)]}{x+y}
       + \frac{(x-y)^2}{(x+y)(1+x)(1+y)},\qquad C(0,0)=0.
$$

Even equal-sized grains can meet at finite speed. Multiply the encounter **flux** by $\pi(a_i+a_j)^2$. Integrate the low-speed tail analytically for sticking and use two positive Gauss–Laguerre speeds above each parent's breakup threshold. Contacts between thresholds leave the bins unchanged.

- Same-material pairs can merge into a compact sphere. Use the size-dependent sticking speed in [Hirashita & Yan, Eq. 8 and Table 2](https://arxiv.org/pdf/0812.3451#page=4), with $F_{\rm stick}=10$, capped at the breakup threshold.
- Both like and unlike partners can chip material off each other. The graphite and silicate thresholds are 1.2 and 2.7 km/s. For impact energy $E=\mu v^2/2$ and reduced mass $\mu$, parent $i$ ejects fraction $E/(E+m_i Q_i)$. Use the [critical pressure estimate](https://arxiv.org/pdf/1303.3958#page=4) $Q_i=P_{1,i}/(2\rho_i)$ with $P_1=(4\times10^{10},3\times10^{11})$ dyn cm⁻².
- Give each disrupted parent its own surviving remnant and [fragment spectrum](https://arxiv.org/pdf/2101.02365#page=6) $dn/da\propto a^{-3.3}$. Fragment masses range from $10^{-6}$ to one times a maximum of 2% of the ejected mass. Integrate mass and number over each receiving interval. The last bin holds overflow.

For tiny kicks, moving an entire grain across a bin edge can require arbitrarily short timesteps. Distribute the changed grain between its original mass and a nearby mass. The displacement is at most 5% of the parent mass for such interpolation and shrinks with the bin width. This preserves the two moments and introduces some numerical spreading. The forward step is first order in time. Refine both size and time, especially for number, geometric area and subsequent erosion.

## Limits

Cloud bulk velocities and diffuse eddies do not directly enter the contact speeds. Clustering, magnetic coupling, directed slip, aggregate porosity and electrical forces between grains are omitted. The direct gas drag estimate omits Coulomb scattering by the plasma. A constant drag multiplier tests sensitivity but cannot predict how charging varies with illumination.

Grains share their phase's bulk momentum and energy. The calculation assigns no independent energy to grain motions, solid binding or new surfaces. Use the yield as a mass prescription. Charging both parents separately for the same impact energy would double count it. Check that estimated impact and drag dissipation fit within the turbulent decay power before interpreting strongly driven cases.
