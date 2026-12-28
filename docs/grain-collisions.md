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

With cloud motions, compare to `dust.Collisions(plasma=True)`. Both positively and negatively charged grains can follow the gas more closely. Change `photo_yield` to test the uncertainty in photoelectron production. The multiplier affects this drag calculation only.

Three cumulative masses in `wind.transfers(state)` share the [dust ledger](dust.md#how-much-dust-leaves-the-wind) axes. `dust_coagulated` counts the smaller partner once per merger. `dust_ejected` counts the mass chipped off each parent, before applying the cutoff. Both can count repeated processing. `dust_unresolved` counts material returned to gas, including undersized remnants. It is **already included** in `dust_eroded`. Check `wind.residuals(state)["dust_mass"]` for closure.

## In a homogeneous phase

```python
st = dust.stokes(grains, state, sigma, radius, T, nH, nHe, ne)
new, transfers = dust.collide(grains, state, dt, volume, T, sigma=sigma, stokes=st)
returned_nuclei = transfers.unresolved @ grains.nuclei
```

Use cgs units. `state` is a `GrainState` with extensive masses and counts. Supply any stopping times divided by the driving eddy time as `stokes`, or omit both `sigma` and `stokes` for Brownian motion alone. Pass `law=dust.Collisions(...)` to change the impact model. In this standalone calculation specify any drag multiplier in `dust.stokes(..., drag=...)`. The standalone operator leaves the gas inventory to the caller.

To include plasma drag, supply the local photon flux `flux` [cm⁻² s⁻¹ by group] and ionic densities `n` [cm⁻³ in network order]. Build the emission table once for the mixture.

```python
from rincewind.dust import plasma_drag

supply = plasma_drag.table(grains)
drag = plasma_drag.coefficients(grains, net, state, supply, flux, T, n)
st = dust.stokes(grains, state, sigma, radius, T, nH, nHe, ne, plasma=drag)
```

Refine the timestep until the results converge. `transfers.change` gives the largest requested fraction of any parent cohort removed in the step. **Retry with smaller dt if it exceeds one.** The returned step in that phase has duration `dt / transfers.change` to keep both inventories positive.

The wind limits the mass coagulated, ejected or returned to gas per donor to its `change` tolerance. It allows a larger fraction of that donor's grains to migrate between bins, up to one. When `cloud_trace` is enabled, both error checks use the same stream weight as the gas chemistry. Very tenuous streams may then take a shortened collision step. Their material budgets still close.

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

## Tracking grain area

Use [`track_area=True`](grain-area.md) in `dust.mixture` to carry projected area as a third moment in a `dust.AreaState`. Collisions then use the mean geometric cross section of two independent populations,

$$
\pi\big(\langle a_i^2\rangle+\langle a_j^2\rangle+2\langle a_i\rangle\langle a_j\rangle\big).
$$

The second moments come from the tracked areas and the first from the size reconstruction. Speeds, thresholds and impact energies still use the mean mass $M/N$ per bin. A broad interval can hide a high-speed tail. Use finer bins to follow the onset of breakup.

Integrate the area of the continuous fragment spectrum over each receiving bin. For surviving remnants, preserve the shape factor $g=\langle a^2\rangle/\langle a^3\rangle^{2/3}$. For merged particles, average the two factors with weights proportional to each parent's volume-equivalent area. The receiving edges give the minimum possible area at a given mean volume, identical particles the maximum. Limit the area to that interval, raising the lower radius to the cutoff if necessary. This closure keeps a weak crater from collapsing a broad population to a single radius. Untouched grains retain their original area. Two grains of definite sizes merge into a sphere of their combined mass, subject to the small-kick interpolation above.

## Coulomb drag by the gas

The [optional plasma model](../rincewind/dust/plasma_drag.py) uses each layer's ion densities and last scalar photon flux. At first illumination the wind solves for the initial field. Charge adjusts instantaneously. With $Z$ in elementary charges, let $B(Z)$ be the net positive current and $D(Z)$ the electron capture rate. Use [Draine & Sutin collection rates](https://articles.adsabs.harvard.edu/pdf/1987ApJ...320..803D#page=4) and [Weingartner & Draine photoemission](https://arxiv.org/pdf/astro-ph/9907251#page=6). Interpolate the thermal collection rates between charges 0 and ±1. Hold the valence electron energy width at its neutral value while changing the escape probability with charge. Use the material's absorption spectrum and all photon groups.

For single charge jumps, stationarity gives $\langle B\rangle=0$ and $\langle ZB\rangle=-\langle D\rangle$. Expand near $B(z)=0$ to estimate the variance $v=-D(z)/B'(z)$ and mean $\bar Z=z-v B''(z)/(2B'(z))$. Estimate the derivatives across $\max(1,\sqrt{ak_BT/e^2})$ charges. The charge variance matters most when positive and negative currents nearly cancel. Also solve detailed balance on just the states −1, 0 and +1. Their conditional second moment gives a lower bound on the full second moment, since every other state has at least four times the squared elementary charge. Enforce this bound for the drag.

Use $\psi^2=(\bar Z^2+v)(e^2/ak_BT)^2$, the local Debye length $\lambda_D$ and a [finite-size Coulomb logarithm](https://arxiv.org/pdf/0804.2856#page=10) $L=\max[0,\ln(\lambda_D/[a\sqrt{1+\psi^2/9}])]$. For gas species of signed charge $q_j$ and particle mass $m_j$, add

$$
t_{\rm C}^{-1}=\frac{\psi^2 L}{2\rho_s a}
\sqrt{\frac{8k_BT}{\pi}}\sum_j
\frac{n_j q_j^2\sqrt{m_j}}{(1+m_j S/k_BT)^{3/2}},
\qquad S=\sigma^2 C(s_i,0),
$$

to the direct inverse stopping time. Use one logarithm for all species. Group the metals using their $n_j q_j^2\sqrt{m_j}$-weighted mean mass in the denominator. Estimate the potential and logarithm for sub-nm grains at 1 nm.

This approximation is intended for warm clouds with predominantly singly charged ions. The drift expansion can fail when very few charge states are occupied. It omits electron detachment, multiple photoelectrons, slip-dependent charging and magnetic forces. The illumination of an unresolved cloud interior and the photoelectron yields can strongly change the inferred stopping times. The separate [carbon accretion model](grain-charge.md) averages encounter rates over discrete charges in cold gas.

## Limits

Cloud bulk velocities and diffuse eddies do not directly enter the contact speeds. Clustering, magnetic coupling, directed slip, aggregate porosity and electrical forces **between grains** are omitted even with `plasma=True`. Electrostatic attraction, repulsion and the abundance of neutral grains can substantially change the rate of sticking in cold gas.

Grains share their phase's bulk momentum and energy. The calculation assigns no independent energy to grain motions, solid binding or new surfaces. Use the yield as a mass prescription. Charging both parents separately for the same impact energy would double count it. Check that estimated impact and drag dissipation fit within the turbulent decay power before interpreting strongly driven cases.

Returning the smallest particles to gas assumes a short lifetime. [Atomizing graphite](https://webbook.nist.gov/cgi/cbook.cgi?ID=C7440440&Mask=1) costs about $6\times10^{11}$ erg/g, much more than $Q_i$. The impacts alone may lack the energy to produce free atoms. Subsequent photodissociation could supply it. Check the assumed cutoff and destruction rate against the local radiation field.
