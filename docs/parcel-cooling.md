[Manual](README.md) · [Cloudy winds](radiating-clouds.md) · [Mass exchange](interface-law.md)

# Can a bright mixing layer be destroying its cloud?

Yes. If an escaping parcel radiates most of its energy but never returns to the cloud, the cloud still loses all its original material in that parcel. The distinction matters for both emission and survival.

## Two questions with different answers

Let the mixing layer ingest diffuse and cloud material at rates $H$ and $C$, with $r=C/H$. Write $f=1/(1+r)$. If a fraction $p$ of the mixture joins the cloud, its net growth rate is

$$
\dot M_c=pH-(1-p)C.
$$

For example, at $r=99$ the cloud shrinks even if 98% of parcels return. If each parcel needs a time $t_*$ to reach the cloud temperature and escapes with constant probability per unit time $1/\tau$, then $p=\exp(-t_*/\tau)$. Growth requires

$$
\tau>\frac{t_*}{\log(1+1/r)}.
$$

With independent exponential cooling and escape times, $p=1/(1+t_*/\tau)$ and the threshold is $\tau>r t_*$. These choices differ little at large $r$. Both are hypotheses about unresolved flows.

The **energy fraction** radiated by the same ensemble in the dark is

$$
q=\frac{\int_0^{t_*}\mathcal{P}(t)\,[-dE(t)]}{E(0)-E(t_*)}.
$$

For identical cooling histories, $\mathcal P(t)=\exp(-t/\tau)$. If an exponential random factor rescales each history's duration, $\mathcal P(t)=1/(1+t/\tau)$. Both have $p\le q\le 1$ for monotone cooling to a common endpoint. The return fraction $p$ determines how much material joins the cloud. The excess $q-p$ determines the [heat radiated by the escaping material](partial-cooling.md). With external heating, integrate absorbed and emitted power separately. Emitted power can include reprocessed starlight.

Use `MixingParcel(cooling_path=True)` for growth and stripping based on the time to return. Add `partial_cooling=True` for the extra radiation and `deterministic=True` for identical cooling histories. The default mass-exchange law is [Fielding & Bryan (2022)](https://doi.org/10.3847/1538-4357/ac2f41).

## A column criterion

Write $v_t$ for the speed stirring a cloud of radius $a$, `residence` for the constant $\zeta$ in $\tau=\zeta a/v_t$, and $n_{\rm H,c}$ for the density of H nuclei inside the cloud. For fixed cooling histories, the **radial** cloud column required for growth is

$$
N_{\rm H,crit}=\frac{n_{\rm H,c}\,v_t\,t_*}
{\zeta\log(1+1/r)} .
$$

With binary collisions at fixed composition and temperature, cooling time scales as $1/P_{\rm hot}$. Cloud density scales as confining pressure. Scaling both pressures together leaves this critical column unchanged. The same symmetry holds for evolving ions when every photoionizing flux scales with pressure and the mixture is optically thin. Changing the shielding, collisional de-excitation or the ratio of turbulent to thermal pressure can break the symmetry. Surface area cancels out of the instantaneous threshold but affects later acceleration and stirring.

Growth alone is insufficient if such large clouds cannot support
themselves. [Compare the column for growth with the threshold for
self-gravity](cloud-survival.md). This gives a pressure-dependent
interval of permitted cloud sizes.

## What happens inside a wind step?

The equations here describe a single blend. With `CloudTail`, several
[mixtures](cloud-mixtures.md) can share the same two donors. A normal shock
can heat one donor before mixing.

The diffuse gas and each cloud layer can evolve their own ions and dust. The unresolved parcel follows a cheaper [collisional equilibrium table](../rincewind/radhydro/capture.py). It has the elemental gas abundances of the mixture. Write $h=\gamma P/[(\gamma-1)\rho]$ for thermal enthalpy. The starting specific energy is

$$
E_i=f h_h+(1-f)h_c+b_i+\tfrac12\epsilon f(1-f)(v_h-v_c)^2+\eta f k_h.
$$

In `mode="nei"`, $b_i$ is the initial ionization energy and the table includes the change in binding along the equilibrium curve. Equilibrium modes omit this storage. `Medium(slip_heat=0.)` sets $\epsilon=0$. Try 1 to thermalize all the relative kinetic energy when estimating the return time. This changes the probabilities. The dynamical budget still pays for relative motion and binding energy only once.

With diffuse turbulence, $k_h$ is the specific kinetic energy of the hot eddies. Use $\gamma k_h$ when displacement includes their pressure work. Capture already removes this energy from the eddies and allocates it to radiation. `Medium(capture_eddy_heat=1.)` puts it into the mixture **before** computing its cooling time, grain erosion and path spectrum. The default $\eta=0$ omits it from the starting energy. Its radiation then has the spectral shape of the cooler mixture. Vary $\eta$ between 0 and 1 to test the unknown timing of dissipation. The budget for a given amount of captured material is unchanged. The rates of growth and stripping can change. Partial cooling is unsupported because the eddy budget charges only captured mass.

By default the table uses low-density losses at constant diffuse thermal pressure. It excludes incident light, direct grain cooling, and charge exchange along the unresolved path. A temperature outside the rate table or a zero rate along the path can prevent return. Check the assumed cooling history before inferring a cloud mass from the light.

Cooling power is linear in specific energy inside each interval. Integrating its reciprocal gives elapsed time. For identical trajectories the survival integral is analytic in each interval. For a distribution of durations we use two quadrature points in a logarithmic coordinate that resolves rapid escape. The fraction $q-p$ multiplies the thermal enthalpy contrast. It does not radiate a second share of the ion binding or slip energy.

If a supplied cooling curve stops above the target temperature, a parcel may radiate down to the cutoff but cannot reach the cloud. If the starting energy is at or below the equilibrium energy at the target, the table describes no radiative descent. The model then assigns no return and no prompt loss. Check these cases against an evolving parcel.

## Which photons does the layer emit?

The default `interface_light=True` estimates the spectrum at the geometric mean of the two donor kinetic temperatures. To integrate the spectrum along the cooling path, use per-ion emission data and

~~~python
from rincewind import radhydro as rh

medium = rh.Medium(clouds=source, slip_heat=1., interface_light="path")
~~~

`source.law` must be `CloudTail` or `MixingParcel` with a cooling path enabled. FB22 supplies no such trajectory. [Stripped streams](stripped-gas.md) already radiate evolving ions and their optional frontal capture has no cooling trajectory. A separate bolometric CIE curve cannot specify a consistent band yield.

Let $\eta_g$ be the local photon emissivity in band $g$ and $\mathcal L$ the total emitted power per volume. Since $-dE=\mathcal L\,dt/\rho$, the mean photon yield per erg of heat radiated is

$$
Y_g[W] = \frac{\int_{E_c}^{E_i} W(E)\,(\eta_g/\mathcal L)\,dE}
                   {\int_{E_c}^{E_i} W(E)\,dE}.
$$

For captured material $W=1$, the [isobaric cooling-flow integral](https://arxiv.org/abs/astro-ph/0404345). For escaping parcels $W=\mathcal P(t(E))-p$. Subtracting the return probability excludes parcels already counted as captures. Escape favors the early, hotter stages. Light below the supplied bands, including fine-structure cooling, belongs in $\mathcal L$.

The solver applies the two yields to the actual condensation and partial losses at each exchange midpoint. The captured spectrum also describes prompt slip and turbulent dropout energy. Heat retained in a surviving skin emits later through that layer. The photon counts accumulate over substeps and enter the [same transfer and sightline calculations](radiating-clouds.md) as the default spectrum. Changing the spectrum leaves the local energy transfer law intact. Reabsorption can change subsequent wind evolution.

Even with `CloudTail(cooling_fraction=.98)`, captured gas owes the full excess energy. Integration continues to the cloud temperature. A zero of the power stalls the path. Heat below a stall contributes to the loss but has no assigned photons. The local `capture.spectrum(inputs, options, local, full, partial)` returns photon counts and this unassigned energy for supplied budgets in erg. It keeps the mixed gas-phase abundances fixed. The implementation interpolates yield linearly in specific energy and estimates the survival-weighted position within each interval using the constant-power limit. [Tests](../tests/test_interface_light.py) include rapid escape, a stalled path and depletion.

This is a model of a cooling parcel. [Transport and shear dissipation](https://arxiv.org/abs/2211.01395) can shift emission into colder gas. [Delayed recombination and irradiation](https://arxiv.org/abs/2203.15814) can produce high ions even when the equilibrium temperature is low. Check hard photons against evolving charges.

Compare a growing cloud to a [thin radiating front](thin-front.md) with the same launch and stirring. It uses a different time for uptake and a different distribution of the radiated energy.

## Where are the photons born?

The default emits all the mixing light directly into the wind. It can then irradiate other clouds. Some cooling gas could lie in folds or channels inside its parent cloud. Would absorption there protect the exposed surfaces elsewhere? Try

~~~python
medium = rh.Medium(clouds=source, implicit=True, layers=(.8, .2),
                   interface_light="path", interface_sources=(0., .5))
~~~

Half the light is now emitted isotropically and uniformly throughout the outer layer of each stream's own clouds. The rest enters the surrounding wind directly. Try `(1., 0.)` for a deeply embedded source. Neither choice resolves a fold or predicts its depth. The fractions give **locations of emission**. The opacity of each layer determines how many photons reach the ambient gas.

Supply one nonnegative fraction per layer, from the center out, with sum at most one. This prescription needs independent cloud streams and implicit radiation. It also works with the single-temperature spectrum. If the parent vanishes, its photons enter the wind directly. To include absorption and re-emission during evolution, use time-dependent ionization (`mode="nei"`) and `self_light=True` on the wind. Diagnostic band sightlines include the placement even if self-irradiation is disabled.

The exchange pays the full radiative loss once. [Transfer](../rincewind/radhydro/irradiance.py) counts each band photon once, divides it between escape and local absorption, and uses the latter in the ordinary grain and ion reactions. The ensuing gas emission follows the supplied rate tables. This option adds no recombination spectrum to those tables. It changes neither the directly emitted charge-exchange cascades nor the prescribed cooling history of an individual unresolved parcel.

With placement enabled, `w.phases(s)["interface_by_stream"]` gives the intrinsic photon rate in s⁻¹ by stream, mesh cell and band. Its sum over streams is `s.medium.interface`. To project an individual line, account for attenuation from its specified source layer as well as through the rest of the wind. See the [two-stream example and budget tests](../tests/test_interface_light.py).

## Returning the cooled ions

The equilibrium spectrum can miss photons from recombination of highly charged ions inherited from the hot gas. In the default wind these ions enter the cloud and can emit there. The following small wind evolves both donors' ions during capture and delivers the **resulting** charges to the cloud. It also uses the reacting gas to estimate the growth and stripping rates. All inputs are in cgs units.

~~~python
from rincewind import radhydro as rh
from rincewind.cloud_laws import CloudTail
from rincewind.clouds import Clouds

net = rh.hydrogen([13.6, 54.4, 500.])     # photon band edges in eV
clouds = Clouds(0., 0., 1.e28, 8.e11, law=CloudTail(cooling_fraction=.98))
medium = rh.Medium(clouds=clouds, slip_heat=1., interface_light="path",
                   capture_nei=.04)
w = rh.Wind([0., 1.e18, 2.e18], 1.e18, net, medium=medium)
s = w.initial(1., 1.e6, 5.e7, ions=[0., 1.],
              clouds=rh.CloudSeed(1.e-25, temperature=1.e4))
s = w.advance(s, 2.e8)
b = w.transfers(s)
print(b["growth"], b["capture_unsampled"])   # g
print(s.medium.interface.sum(0))            # photons/s by band
print(w.residuals(s)["energy"])             # erg
~~~

Set `capture_nei=0.` to use the equilibrium path. Positive values up to 0.2 specify the target fractional temperature change within a reaction step. Halve this value and the wind timestep separately to check convergence. The [tests](../tests/test_reacting_interface.py) include an analytic recombination count and an independent stiff integration.

The reacting model assumes immediate thermalization of all the prompt energy, including the work of settling onto the cloud. Set `capture_eddy_heat=1.` when diffuse turbulence is present. Stirring of internal cloud motions is deducted first. For prompt mechanical loss $Q$ and hot gain $G$, the thermal enthalpy of one mixed gram starts at $h_c+fQ/G$. The return time measures loss of the requested fraction of **excess thermal enthalpy**. This permits an ionized parcel to return. Its binding energy remains part of the wind inventory. For the photons and final charges, integration continues to $h_c$ at the diffuse thermal pressure. The final kinetic temperature can differ from that of the cloud.

Only material surviving the exchange can supply ions for this correction. As for [grain passages](grain-passage.md), the resident mass and the hot mass shared among streams limit the simultaneous throughput. Each receiving layer keeps its own elemental abundances. The net radiative loss is $Q-\Delta B$ where $\Delta B$ is the increase in the transferred ions' binding energy. The same charge populations produce the photons. Sputtered atoms enter the cloud as neutrals at the end of the passage. Their cooling during transit is omitted.

Inspect `capture_unsampled` relative to `growth`. Mechanical energy associated with unsampled mass keeps the equilibrium spectrum. This includes hot gas shed again during the substep, inadequate donor supply and a corrected trajectory that misses the return criterion. A stall after satisfying the criterion also leaves some mechanical loss with the equilibrium spectrum. The mass counter excludes this residual heat. The model excludes molecular chemistry, interface charge exchange, selective capture and retained skin heat. It assumes a dark parcel with optically thin atomic cooling and omits direct grain cooling. Irradiation can prevent an otherwise successful return.

The [integrator](../rincewind/radhydro/reacting.py) steps in electron exposure $D=\int n_e\,dt$. For the collisional rate matrix $A$ at the estimated midpoint, let $r_i=-DA_{ii}$ and $w_i=1/(2+r_i)$. Solve

$$
x'-x=DA\,\bar x,\qquad \bar x_i=w_ix_i+(1-w_i)x_i'.
$$

The explicit part leaves $2w_i x_i$ in stage $i$ and adds nonnegative transfers from its neighbors. The remaining tridiagonal implicit solve preserves positivity. The weights approach a midpoint rule for short steps. Using $D\bar x$ for the band emissivity and the atomic losses gives a consistent count of reaction photons. The thermal debit includes both the losses and the change in binding. In fully neutral gas, only neutral collisions can cool the mixture. The integration stops at a table edge, a stall or its step limit.

### Computing line luminosities and columns

For a diagnostic calculation, select the emitting stages and their recombining parents. This hydrogen example selects H I and H II, in that order. In a multi-element plasma, the nuclear charges are `net.members.sum(0)-1` and `net.element` maps each stage to its element. The stages of an element run from neutral through fully stripped.

~~~python
import numpy as np
from rincewind.radhydro import reacting

x = np.array([.95, .05])
path = reacting.follow(net, 1.e-9, x, 6.e13, 8.e12, change=.04, stages=(0, 1))
assert path.reached(8.e12)
e = path.exposure
counts = np.einsum("ti,tig->g", e.pairs, net.bands)
np.testing.assert_allclose(counts, path.photons, rtol=1.e-12)
~~~

Without selected stages, `exposure` is `None`. Otherwise the final axes of `number` and `pairs` are the plasma's `logT` knots and the stages in the requested order. Scalar `time` and `volume` integrals omit the stage axis. They have units s and cm³ s/g respectively. Multiplying by a steady **mixed** mass rate in g/s gives the mass and volume of gas at each temperature.

Multiply `number` in s/g by this mass rate and divide by the exposed area for an estimated normal ionic column in cm⁻². For a line luminosity, multiply `pairs` in s/(g cm³) by the mass rate and sum against the per-electron, per-ion line power in erg cm³/s. The count uses the same populations and interpolation weights as the reaction itself. Residence uses a trapezoid in ion number per gram. This table retains no temporal ordering. It does not add an explicit layer of that mass to the wind. Long return times can make a steady inventory estimate untenable.

## When do collisions limit cooling?

In a dense layer, a collision can remove an excitation before the ion emits a photon. To account for this in the return time and the fraction of heat radiated, supply [two- or three-level atoms](cold-lines.md#include-density-effects-during-evolution) and enable `capture_lines`. For an existing `Clouds` source with a `MixingParcel` law, use

~~~python
from rincewind import radhydro as rh

net = rh.plasma(rates, emission, fine_structure=data)
medium = rh.Medium(clouds=source, capture_lines=True)
~~~

Enable `cooling_path` or `partial_cooling` on the law. Supply per-ion cooling and keep H and He in the gas. The plasma's line table already changes the cooling of the resolved phases and the loss at the mixed temperature. The extra switch applies the same line balance along the entire unresolved cooling path. The model assumes line photons escape freely from this layer, even when [cloud interiors trap line radiation](line-trapping.md).

At each temperature the [solver](../rincewind/radhydro/line_cooling.py) removes the reference line powers and tabulates coefficients of the steady level populations. Each population is a ratio of polynomials of degree at most two in $n_{\rm H}$ and $n_e$. The local pressure and gas abundances set these densities along each parcel's path. This retains metal depletion without adding a grid in pressure. Changes in atomic data or interpolation can shift the powers even in the dilute limit. The **ions** still follow collisional equilibrium. Test that assumption with the evolving parcel below.

### A lower limit on the cooling time

Try `python examples/line_cooling.py`. In this [example](../examples/line_cooling.py), only optically thin [C II] radiates. Hold H and He neutral and carbon singly ionized. For upward and downward collision rates $U,D$, spontaneous rate $A$ and line energy $E$, the radiated power per C⁺ is $EAU/(A+D+U)$. Its reciprocal separates exactly into

$$
\frac{1}{EU}+\frac{1+D/U}{EA}.
$$

The first term scales as $1/P$. The second depends only on temperature because $D/U=\tfrac12 \exp[E/(k_B T)]$. Multiply by the heat capacity per C⁺ and integrate over temperature. With one C⁺ and 500 He atoms per 5,000 H atoms, cooling from 240 to 80 K takes

$$
t_* \simeq 1417\,{\rm yr}\ \frac{10^5\,{\rm K\,cm^{-3}}}{P/k_B} + 653\,{\rm yr}.
$$

The **pressure-independent delay** equals the dilute time at $P/k_B=2.17\times10^5$ K cm⁻³. Increasing the pressure raises the [minimum column for growth](cloud-survival.md#when-can-compression-prevent-growth). Other coolants and changing charge states can remove this lower limit on time.

## Follow evolving charge states

This standalone calculation uses SciPy's implicit BDF solver. It never changes the wind. Start with the pure-hydrogen teaching network.

```python
import numpy as np
from rincewind.radhydro import hydrogen, parcel
from rincewind.radiation.atoms import K_B

net = hydrogen()
hot = parcel.Sample(3.e6, np.array([0., 1.]))
cold = parcel.Sample(1.e4, np.array([1., 0.]))
mixture, f = parcel.blend(net, hot, cold)
tau = 1000*3.15576e7
history = parcel.follow(net, 1.e7*K_B, mixture, target=cold.temperature, limit=20*tau)
t = history["time"]
if history["hit"]:
    p = np.exp(-t[-1]/tau)
    print("Return probability", p)
    print("Probability needed for growth", 1-f)
else:
    print("Upper bound on return probability", np.exp(-20.))
```

The probabilities are about 0.648 and 0.961. The cloud loses mass. Check that `enthalpy + binding + emitted - absorbed` stays constant in erg/g. Multiply `ions` by `net.weight` to get the number of nuclei in each stage per gram.

Use `parcel.spectrum(net, history)` for the emitted band photons per gram. To count light before escape, pass the mean survival over each time interval. For identical cooling histories the mean is

~~~python
u = np.diff(t)/tau
mean = np.exp(-t[:-1]/tau)*(-np.expm1(-u))/u
photons = parcel.spectrum(net, history, survival=mean)
bolometric = mean @ np.diff(history["emitted"])
print("Fraction of emitted energy in the groups", photons @ net.photon / bolometric)
~~~

`by_ion=True` returns counts per emitting ion and band. This quadrature uses the tabulated electron–ion spectra and the sampled history. It excludes prompt charge-exchange light, fine-structure lines and grain IR. Check convergence by reducing `tol` in `parcel.follow`. For irradiated gas use the emitted energy for normalization and subtract absorbed energy when estimating net cooling.

Now try a residence time of 20,000 years. The reacting parcel takes only 435 years to reach 10,000 K. Hydrogen is still 66% ionized when it arrives. The equilibrium path takes 2,980 years to reach the same temperature, where only 0.18% of H is ionized. The two estimates of $p$ are 0.979 and 0.862. **They predict opposite signs of mass exchange.** A temperature threshold allows ionized material to count as returned. It can still store a great deal of ionization energy.

To analyze a wind use `net = wind.inputs.plasma`. Make each donor from `phase["temperature"][i, j]` and `phase["fractions"][i, j]`, where `phase = wind.phases(state)`. Repeat with zero flux, the local diffuse flux `phase["flux"][i, 0]` and the shielded flux in the chosen layer `j`. Use the actual diffuse thermal pressure in that shell. The full ion table, charge exchange and density-dependent line rates are used when supplied.

For a dusty sample, also pass `grains=(wind.inputs.medium.grains, population)` to `parcel.follow`. Weight the grain inventories in the same proportion as the ions.

```python
from rincewind import dust
weights = np.array([f, 1-f]) / phase["mass"][i, [0, j]]
population = dust.GrainState(weights @ phase["dust_mass"][i, [0, j]],
                             weights @ phase["grain_count"][i, [0, j]])
```

By default the grain sizes and abundances are frozen. Add `sputter=True` to evolve thermal erosion. Each initial grain population shrinks at the local rate until its radius vanishes. Newly released atoms begin in the neutral stage. Check `history["dust_mass"]` and `history["grain_count"]`, both per initial gram of mixture. The thermal and ionization histories respond to the changing opacity, cooling and gas composition. There is no growth, relative drift or redistribution among size bins in this calculation.

The returned emission includes IR from the grains. The input flux is held fixed and photons emitted by the parcel leave freely. Repeat with a different stopping temperature to distinguish joining a warm skin from reaching the core temperature. Check that the local pressure and illumination change slowly over the inferred cooling time.
