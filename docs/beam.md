[Charge exchange tables](interface-cx.md) · [Internal mixing](cloud-interior.md) · [Slowing in a plasma](ion-slowing.md) · [Conservation tests](../tests/test_beam.py)

# Can an incoming oxygen ion reach neutral hydrogen?

A cloud can have an atomic core behind a thick, ionized layer. An ion from the wind may slow down before it meets an atom. Even when an electron transfer produces one X-ray photon, the much more numerous protons hitting the same layer may change its temperature and ionization. Follow both kinds of projectiles to test these effects.

Use the [`InterfaceCX` table](interface-cx.md#supply-a-capture-table) with an implicit, time-dependent plasma and independent cloud streams. Add `beam=Beam()` to `Medium`. This replaces the fully returning oxygen beam by an exchange of **mass, momentum, energy and charge** between wind and clouds. Omit `beam` to keep the original model.

~~~python
from rincewind.radhydro import Beam, CloudTurbulence, Medium

gas = Medium(clouds=clouds, implicit=True, layers=(.8, .2),
             internal=CloudTurbulence(dispersion=1.e5, mixing=.8),
             interface_cx=cx, beam=Beam(face="exterior", split_speed=True))
~~~

The layer fractions run from center to surface. Use `exchange_depth=1.` for growth and stripping from the entire cloud, or set it to the last mass fraction to confine those two processes to the skin. Beam deposition always enters the last layer. Try the self-contained [wind test](../tests/test_beam.py) with synthetic rates before supplying atomic data.

Cooling gas at the interface can photoionize both the target and distant clouds. To test the effect of moving this emission inside the cloud, vary [the location of the parcel light](parcel-cooling.md#where-are-the-photons-born). This option leaves the energy cost of the mechanical exchange and the placement of the beam's own cascade unchanged.

## How much cloud material can reach the surface?

[Internal motions](cloud-internal.md) supply a one-dimensional velocity dispersion $s$ at each radius. The usual [interior exchange](cloud-interior.md) trades equal masses across each internal surface. Ions, grains, thermal enthalpy, turbulent energy and any evolving volume travel together. A current $G$ of gas in each direction supplies $G(X_{\rm in}-X_{\rm out})$ neutral H atoms per second to the outer layer, where $X$ is the H I inventory per gram. Transport can also deplete the core.

If the last layer is very thin, test short-range exchange with its neighbor. Set `Beam(renewal=1.)` to use any remaining Gaussian current across that internal surface. For face radius $r$ and cloud count $N$, the current in each direction is bounded in this prescription by

$$G_{\rm Gauss} = 4\pi r^2 N\, \min(\rho_{\rm in}s_{\rm in},\rho_{\rm out}s_{\rm out})/\sqrt{2\pi}.$$

The factor is the mean positive normal velocity of a zero-mean Gaussian divided by its rms. Subtract the current already crossing this boundary, then take `renewal` times the positive remainder. Zero disables the addition. Existing long-range currents can exceed the Gaussian estimate if the user allows them the larger distribution-free bound $\rho s/2$. The geometric area here is the actual interface inside a spherical cloud. Increasing the external beam area leaves this internal supply unchanged.

With three or more layers, try `Beam(renewal=1., renewal_from="core")`. Subtract the existing outward currents from the Gaussian capacity **at each internal boundary**. The smallest remainder limits the additional exchange between the innermost and outermost layers. If any boundary has no spare capacity, this option adds no current. This represents an optimistic path that lets material reach the outer layer without exposure to conditions in intermediate ones. The finite core receives an equal mass of processed gas. No new kinetic energy is supplied. The existence, illumination and lifetime of a channel inside a real cloud require separate tests. The default `renewal_from="adjacent"` draws additional material only from the immediate neighbor of the outer layer.

This calculation moves gas between well-mixed layers. It imposes no minimum travel time between their centroids. If the photoionization time is shorter than the crossing time through a layer, a neutral atom drawn from its mean inventory may not survive to its edge. Compare the following two targets.

- `face="skin"` uses the outer layer's mean temperature, charge fractions and density. Use this to study a separately evolved, thin surface layer.
- `face="exterior"` also limits its H I density by the ionized equilibrium solution in the **previous** diffuse radiation field. Solve $x(\Gamma+\beta n_e)=(n_{\rm HI}+n_p-x)\alpha n_e$, where $n_e=n_{e,\rm layer}+n_{\rm HI}-x$. Here $\Gamma$ is the unshielded photoionization rate, $\beta$ the electron-impact coefficient and $\alpha$ the recombination coefficient at the layer temperature. Use the smaller of $x$ and $n_{\rm HI}$, and change the target's electron and proton columns consistently. The actual cloud inventories still obey the time-dependent radiation and reaction equations.

The equilibrium cap estimates conditions on an illuminated face when the path is optically thin and local H reactions are fast. It omits shadowing by the parent, locally emitted ionizing radiation, and transient injection of cold atoms. The equilibrium fraction can underestimate fresh or shaded neutral material. Never extend this estimate through a thick ionization front without a test of the layer resolution.

Both targets cap the path length by the skin volume divided by the exposed area and by `cx.column` divided by the gas-phase H nuclei density. H₂ contributes to the column limit. Only atomic H donates electrons. The two options spread deposited heat over the entire last layer. Compare the cooling time there, the residence time under internal exchange and the heating time of the much smaller column actually traversed by the ions. Reducing the last mass fraction is an important check.

When using [finite pressure adjustment](cloud-response.md) with a thin surface, try `surface_response=True`. The cloud uses the usual whole-cloud adjustment time for its interior. For the last layer, use the spherical volume-to-area length $3 V_{\rm skin}/A_{\rm sph}$ in place of the cloud radius and the local density and pressure in the impedance. At equal density and pressure the time is reduced by the fraction of the volume in the outer layer. The layer expands or contracts by working against the ambient pressure. Its timescale in seconds is `beam_response_time`. This is a one-sided model with no shock propagation into the core. Compare the two timescales when the local temperature changes faster than sound crosses the layer.

## Which projectiles enter?

The beam includes diffuse H⁺ and O⁵⁺ to O⁸⁺. Set `helium=True` to include He⁺ and He²⁺ at fixed charge. The table must then contain helium immediately after hydrogen. For each projectile species use an isotropic Maxwellian shifted by the axial slip $w$, with one-dimensional variance $s_h^2=k_B T_h/m+2k_h/3$. Here $k_h$ is the wind's specific turbulent energy. A directional wake still uses its isotropic equivalent.

| Geometry | Area before multiplication by `cx.area` | Flux per area per unit wind density |
|---|---|---|
| `sphere` | Equivalent spherical area | $\langle v\rangle/4$ |
| `random` | Exposed heads and tails from `CloudTail` | $\langle v\rangle/4$ |
| `aligned` | Same heads and tails | Heads use $\langle v\rangle/4$, axial cylindrical sides use $s_h/\sqrt{2\pi}$ |

The head radius follows the remaining launch mass. The [tail model](cloud-growth.md) supplies the area after obstruction and screening by the head. Pure axial bulk motion cannot intercept the parallel sides. The velocity quadrature uses the different angular distributions on the two surfaces. For random normals the intercepted speed distribution is proportional to $v^3\exp[-(v^2+w^2)/(2s_h^2)]\sinh(a)/a$, with $a=vw/s_h^2$. On aligned sides the angular integral instead involves $I_1(a)/a$. The velocity weights sum to the analytic interception rate.

Subtract the stream's gross condensation rate from each species' mass-equivalent interception. By default also reserve $|F_{\rm drag}/w|$, the wind mass rate that could transfer the separately solved drag force by giving up its axial slip. Use the impulse and slip from the cloud solver for this estimate. At zero slip the reserve vanishes. Use the positive remainder times the actual wind abundance per gram. Set `reserve_drag=False` only for a sensitivity test of this allocation. Neither rule describes a resolved bow shock or magnetic transport. Summing fluxes through wrinkled surfaces can still count multiple encounters by the same gas.

By default all streams participate. For a controlled trial use, for example, `streams=(0, 2)` to select the first and third streams. This selection also applies to additional surface renewal.

## Where do energy and charge go?

The [passage calculation](ion-slowing.md) gives the outgoing particles and charges, their first and second speed moments, the number of net captures, and the cascade photons. By default all mobile ions return. Set `proton_return` or `oxygen_return` between zero and one to retain a share of the mobile particles that underwent exchange. Retained particles give up their remaining momentum and kinetic energy. Hydrogen can swap an electron and leave as a fast neutral or swap back to a proton. A stopped neutral replaces the H I donor it ionized. For oxygen each net downward charge step ionizes one H atom.

Let $M$ and $v_c$ be the stream mass and velocity before a step. The beam deposits mass $g$, axial momentum $D$ and kinetic energy $B$ in the instantaneous cloud rest frame. In the simulation frame the stream receives momentum $v_c g+D$. Its actual gain in bulk kinetic energy and its heat are

$$
W=\tfrac12 v_c^2g+v_cD+\frac{D^2}{2(M+g)},\qquad
Q=B-\frac{D^2}{2(M+g)} .
$$

Pay both from the wind and move the added mass's gravitational energy and origin tracer. Apply the remaining wind momentum to its remaining mass. Its new bulk kinetic energy fixes the residual random energy. Allocate any projectile loss of random energy between the turbulent and thermal reservoirs in proportion to the incident variances. The returning particles rejoin the same local wind. This neglects long flights of fast neutrals and heat or momentum carried by any unmodeled projectiles.

For local neutrality a free electron must follow each unit of stopped charge or net electron capture. The default transfers charge with negligible heat. Set `electron_heat=1.` to carry $3k_B T_h/2$ from the wind to the skin per transferred electron, or choose a fraction between zero and one. This sensitivity test omits conductive heat from electron flows in both directions.

The cloud layers retain their prescribed mass fractions. Previously present material moves one boundary inward as new ions land on top. The stopped charges then undergo ordinary local reactions. The wind receives the binding-energy release of oxygen minus the binding cost of ionizing its donors. The usual radiation solve subtracts the full cascade energy once. The tabulated lines are emitted into the diffuse field as in [InterfaceCX](interface-cx.md#energy-and-observables). Subsequent emission from stopped ions depends on the plasma rates provided. Counting another forbidden photon for every stopped high ion would double count some of the evolved emission.

## Inspect a run

`wind.phases(state)` returns the following last-step quantities with leading axes **cell, stream**. `wind.transfers(state)` integrates the rates over all cells, streams and accepted steps.

| Output | Meaning and units for rates |
|---|---|
| `beam_mass`, `beam_helium_mass` | All deposited mass and the helium subset, g/s |
| `beam_impulse`, `beam_proton_force` | Axial momentum gain relative to the initial cloud, dyn |
| `beam_work`, `beam_heat` | $W$ and $Q$ per second, including any extra electron heat in the latter, erg/s |
| `beam_electrons`, `beam_electron_heat` | Compensating electron current and associated heat, electrons/s and erg/s |
| `beam_proton_energy`, `beam_helium_energy` | Contributions to $B$ per second, erg/s |
| `beam_eddy_loss` | Wind turbulent energy removed, erg/s, also in `dropout` |
| `beam_protons`, `beam_hydrogen_returned`, `beam_hydrogen_stopped` | Incident protons, returned **neutral** H, all stopped H, nuclei/s |
| `beam_oxygen`, `beam_oxygen_stopped` | Incident and deposited nuclei/s by charges 5 through 8 |
| `cx_captures`, `cx_photons`, `cx_radiated` | O captures/s by parent charge, photons/s by line, total cascade erg/s |

Additional instantaneous quantities include `cx_column` for atomic H, `beam_column` for all H nuclei, `cx_growth` and `beam_reserve` for the two gross reserves in g/s, and `cx_flux` for the admitted oxygen mass-equivalent rate. `cx_speed` is four times the oxygen interception speed per unit surface. For a sphere it is the mean particle speed. Line centroids are `cx_velocity` in cm/s along the wind axis. `cx_axial_variance` and `cx_perp_variance` are variances in cm²/s² along that axis and one transverse direction. Ignore velocity moments when the corresponding photon rate is zero.

## Check the approximation

The mechanical and ionic update is explicit and split from the implicit radiation step. All newly mixed material sees the subsequent radiation step. This order avoids an unreacted final half step of mixing in short-lived species. Reduce `max_step`, `change` or `Clouds.step_fraction`, and compare at the same age. Increase `speed_nodes`, `path_nodes` and `range_intervals` separately to refine the incident speeds, the capture positions and the integration of the slowing trajectory. Also try `split_speed=True` to integrate each species with `speed_nodes` points on each side of the threshold for stopping a fully stripped particle. This doubles the velocity samples and leaves thresholds shifted by captures inside the two integration intervals. A small error in the fast light need not imply a small error in the number of ions stopped near a velocity threshold. Use `wind.residuals(state)` to check mass, elements, energy and momentum. With finite cloud volume also inspect `filling` and `peak_filling`. These budget checks alone cannot determine whether heating spread through the outer layer is physically possible.
