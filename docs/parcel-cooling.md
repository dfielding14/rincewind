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

The diffuse gas and each cloud layer can evolve their own ions and dust. The unresolved parcel follows a cheaper [collisional equilibrium table](../rincewind/radhydro/capture.py). It has the elemental gas abundances of the mixture. Write $h=\gamma P/[(\gamma-1)\rho]$ for thermal enthalpy. The starting specific energy is

$$
E_i=f h_h+(1-f)h_c+b_i+\tfrac12\epsilon f(1-f)(v_h-v_c)^2.
$$

In `mode="nei"`, $b_i$ is the initial ionization energy and the table includes the change in binding along the equilibrium curve. Equilibrium modes omit this storage. `Medium(slip_heat=0.)` sets $\epsilon=0$. Try 1 to thermalize all the relative kinetic energy when estimating the return time. This changes the probabilities. The dynamical budget still pays for relative motion and binding energy only once.

The table uses low-density losses at constant diffuse thermal pressure. It excludes incident light, collisional de-excitation, direct grain cooling, and charge exchange along the unresolved path. A temperature outside the rate table or a zero rate along the path can prevent return. The spectrum of the resulting interface luminosity is estimated at a single mixed temperature. Check the assumed cooling history before inferring a cloud mass from the light.

Cooling power is linear in specific energy inside each interval. Integrating its reciprocal gives elapsed time. For identical trajectories the survival integral is analytic in each interval. For a distribution of durations we use two quadrature points in a logarithmic coordinate that resolves rapid escape. The fraction $q-p$ multiplies the thermal enthalpy contrast. It does not radiate a second share of the ion binding or slip energy.

If a supplied cooling curve stops above the target temperature, a parcel may radiate down to the cutoff but cannot reach the cloud. If the starting energy is at or below the equilibrium energy at the target, the table describes no radiative descent. The model then assigns no return and no prompt loss. Check these cases against an evolving parcel.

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
