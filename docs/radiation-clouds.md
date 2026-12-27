[Single-phase radiation and ionization](radiation.md) · [Manual](README.md)

# Can ionizing light escape between clouds?

Opaque neutral clouds can leave many rays unobscured even at large mean H I column. Try two ways of predicting the mean escaping spectrum of **one spherical wind snapshot**.

- `cloud_transport` uses prescribed H and He fractions and can place mixing-layer emission on the surfaces of the clouds.
- [`hydrogen_transport`](#ionization-of-cloud-surfaces) solves for H ionization in the diffuse gas and inside each size of cloud. It omits helium reactions and treats mixing light as diffuse.

Both methods keep wind temperatures, densities and dynamics fixed.

## Read a coupled wind

Use `output/cloud-short.npz` from the [cloud restart example](multiphase.md), or generate it with the following command if you have not run that example.

```sh
python -m rincewind.bubble .1 50 5 --n 32 --clouds .001 .3 1e-5 .01 \
    --end .03 --frames 3 --out output/cloud-short.npz
```

The scales in `radiation.Units` are in cm, cm/s and g. If you already have a set of `observables.Units` for a line calculation, use `units.to_radiation(X=1/1.4, mu=.61)` for the same length, speed and mass scales.

```python
import numpy as np
from rincewind.radiation import Units, blackbody, cloud_transport, groups

# One code unit is 0.5 kpc, 100 km/s or 10 million solar masses.
units = Units(length=1.543e21, speed=1.e7, mass=1.988e40)
bins = groups(4)                         # 24 groups between 13.6 eV and 1 keV
stars = blackbody(bins, 4.e4, 1.e53)     # 40,000 K, 10^53 photons/s in band

with np.load("output/cloud-short.npz") as wind:
    light = cloud_transport(wind, units, bins, stars, distributed=True)

print("Central cloud covering", light["covering"])
print("Stellar escape fraction", light["escaped"][0].sum()/light["emitted"][0].sum())
print("Cloud heating by stars and diffuse gas [erg/s]", light["cold_heat"].sum((1, 2)))
```

By default the stars are a point source and `frame=-1` selects the last snapshot. `distributed=True` places the stars uniformly in volume inside the wind source radius. Alternatively, pass a stellar spectrum per shell, shape `(N,G)`. Two quadrature nodes per projected annulus (`rays=2`) resolve the angular distribution of light from isotropic shell sources. Increase the order to check convergence. The cheaper `rays=0` puts all photons on radial paths.

The default H and He fractions are in **collisional ionization equilibrium** at the temperature of each phase. The same mean molecular weight converts both temperatures. Override `hot_fractions` or `cold_fractions` with the five stages in order H I, H II, He I, He II, He III. Supply one vector, one per shell, or one per class and shell for clouds. For example, `cold_fractions=[0, 1, 0, 0, 1]` makes clouds transparent to these continua.

## Where does the cooling light come from?

The preceding increment in `shell_radiated` divided by the output interval gives the diffuse bolometric power in each moving cell. The default `free_free` template uses the mean of the two endpoint gas temperatures. The cell index follows the mesh. Check sensitivity to output cadence where the gas changes rapidly. Use `cooling=None` to exclude this source, including at frame zero.

A wind with `mix_shell_radiated` also records energy lost as gas condenses onto clouds. To include it as a **third source**, pass a separate spectrum.

```python
from rincewind.radiation import EV, free_free

with np.load("output/cloud-short.npz") as wind:
    light = cloud_transport(wind, units, bins, stars, distributed=True,
                            mixing=free_free, surface=True, rays=4)
print("Escaping powers [erg/s]", light["escaped"] @ (EV*light["energy"]))
print("Mixing photons without a parent [1/s]", light["without_parent"].sum())
```

Both `cooling` and `mixing` accept a function of group edges (eV), temperature (K) and bolometric power (erg/s per shell). It should return photon rates `(N,G)`. Group powers cannot exceed the archived power. Mixing uses the geometric mean of cloud and diffuse temperatures as a reference. The free-free template lacks metal lines and recombination continua. Adopt a tabulated spectrum where available. A strict upper bound on the H-ionizing photon rate from any bolometric power $L$ is $L/(13.6\,\mathrm{eV})$. Older archives with only a total `mix_radiated` cannot locate this emission.

With `surface=True`, photons start isotropically on the surface of a cloud. Half head inward with a uniform direction cosine. At diameter optical depth $t$ the fraction absorbed by the parent is

$$P_{\rm parent}=\tfrac12\left[1-(1-e^{-t})/t\right].$$

The surviving light enters the ordinary shell transfer. Emission in a cell whose clouds have disappeared during the interval enters directly and is counted in `without_parent`. By default `surface=False` treats emitters and absorbers as spatially independent. This is useful as a sensitivity check. Only one size class supports the surface model because the mixing budget lacks the emitting class.

## How cloud size enters

In each class, let $M$ and $N_c$ be the cold mass and cloud count in a shell of volume $V$. Read these from `cold_classes` when available, otherwise from `cold_U`. Pressure balance gives the internal density $\rho_c=P/T_c$ in code units. The cloud radius is $a=(3M/(4\pi N_c\rho_c))^{1/3}$, filling fraction $f=M/(\rho_c V)$ and mean hits per unit ray length $h=N_c\pi a^2/V$.

For one photon group, the interior absorption coefficient $k$ sums the three absorber densities times their cross sections. The diameter depth is $t=2ak$. A random hit samples fractional chord length $x$ with density $2x$. The mean absorbed fraction per hit is

$$D(t)=\int_0^1 2x(1-e^{-tx})\,dx=1-\frac{2[1-(1+t)e^{-t}]}{t^2}.$$

For Poisson hits over path $s$, the mean transmission is $\exp[-hsD(t)]$. See [Conway, Elitzur & Parra (2018), equations 1 and B17](https://doi.org/10.3847/1538-4357/aadcf9). The volume-averaged photon field inside a cloud illuminated from outside is reduced by $D(t)/(2t/3)$. The effective cloud opacity $hD(t)$ therefore approaches $fk$ for thin clouds and $h$ for opaque clouds. At fixed mass and internal density, dividing each cloud into eight equal pieces halves $a$ and doubles $h$.

The diffuse opacity and each class opacity add **before** transport. The path integral in each shell times each opacity gives absorption by that phase. One absorbed photon makes one primary ionization. Its energy above the ionization threshold goes into the primary photoelectron. The calculation excludes scattering, dust, re-emission, secondary ionization and feedback on the gas.

## Check the output

Source index 0 is stars, 1 is diffuse cooling, and 2, when enabled, is mixing. Let $S$, $K$, $N$ and $G$ count sources, cloud classes, shells and groups. The cold output keeps its class axis even when $K=1$.

| Output | Shape | Meaning |
| --- | --- | --- |
| `energy`, `edges` | `(G,)`, `(N+1,)` | Representative energies in eV and shell faces in cm |
| `hot_nH`, `cold_nH` | `(N,)` | H nuclei/cm³ in the diffuse gas and inside clouds |
| `hot_temperature`, `cold_temperature` | `(N,)`, scalar | Temperatures in K |
| `cloud_radius`, `cloud_filling`, `cloud_hits` | `(K,N)` | Radius in cm, volume fraction, expected hits on a radial ray |
| `covering` | scalar | Chance a central ray hits at least one cloud |
| `emitted`, `escaped` | `(S,G)` | Photons/s in each group |
| `flux` | `(S,N,G)` | Ambient photon intensity integrated over solid angle, photons/cm²/s |
| `hot_absorbed`, `cold_absorbed` | `(S,N,G)`, `(S,K,N,G)` | Photons/s, including parent absorption where enabled |
| `hot_photo_rate`, `cold_photo_rate` | `(S,N,3)`, `(S,K,N,3)` | Mean rates per H I, He I and He II absorber, s⁻¹ |
| `hot_photoionized`, `cold_photoionized` | same as photo rates | Primary ionizations/s in the occupied volume |
| `hot_heat`, `cold_heat` | `(S,N)`, `(S,K,N)` | Primary photoelectron power, erg/s |
| `parent_absorbed`, `without_parent` | `(N,G)`, `(G,)` | Photons/s from mixing, only with `surface=True` |

```python
absorbed = light["hot_absorbed"].sum(1) + light["cold_absorbed"].sum((1, 2))
np.testing.assert_allclose(light["escaped"] + absorbed, light["emitted"], rtol=1.e-10)
```

## When to trust the model

Clouds are independent, homogeneous spheres. They must be small compared with the scale of variation of the ambient field and the background absorption length. As in the wind solver, diffuse gas fills the whole volume. A summed cloud filling fraction of 0.1 triggers a warning and 1 triggers an error. Tube geometries are unsupported. Geometric covering is specific to a central ray and can differ from the fraction lost by an extended starburst.

Strong radiation can quickly ionize an illuminated surface even when the cloud interior stays neutral. At fixed cloud temperature and density a useful ceiling on H recombinations in one shell and class is $\alpha_{\rm A}(T_c)(1+2y)n_{\rm H,c}^2 fV$ with He/H number ratio $y$. Compare it to `light["cold_photoionized"][..., 0].sum(0)`. If ionizations exceed this ceiling, no steady local H balance can sustain the assumed absorption without resupply. Passing the check does not guarantee equilibrium. An evolving two-phase ion network must also track ions as the phases exchange mass.

## Ionization of cloud surfaces

Will the clouds stay opaque under intense starlight? Use `hydrogen_transport` to find **stationary H ionization** at fixed gas conditions, allowing each cloud to have an ionized surface and a neutral interior.

```python
from rincewind.radiation import hydrogen_transport

with np.load("output/cloud-short.npz") as wind:
    h = hydrogen_transport(wind, units, bins, stars, distributed=True)
print("Stellar escape fraction", h["escaped"][0].sum()/h["emitted"][0].sum())
print("Largest fractional H balance error", h["ion_balance"])
dNH = h["cold_nH"] * h["cloud_filling"] * np.diff(h["edges"])
print("Mean radial cold H I column [cm^-2]", (dNH*(1-h["cold_ionized"])).sum())
```

Use the same `cooling`, `mixing` and stellar spectra as before. **Only hydrogen supplies absorbers and electrons.** Helium contributes mass according to `units.helium`. All mixing light enters the diffuse field. For a controlled comparison to fixed fractions, disable surface emission and set the last three ion fractions to `[0, 0, 1]` in both phases of `cloud_transport`.

### Local balance

With H II fraction $x$, hydrogen density $n$, impact coefficient $C$ and recombination coefficient $\alpha$, solve

$$ n(1-x)\Gamma + Cn^2x(1-x) = \alpha n^2 x^2 . $$

In the diffuse gas, $\Gamma=\sum_g F_g\sigma_g$ for the shell-averaged scalar photon flux $F_g$. Inside a cloud, approximate this spectrum by **one parallel beam**. At H I column $N$ from its entry point, $\Gamma(N)=\sum_g F_g\sigma_g\exp(-\sigma_g N)$. This resolves spectral hardening through the ionized surface. The distance $l$ from entry, in units of the diameter, satisfies

$$ l(N)=\frac{1}{2an}\int_0^N\frac{dN'}{1-x(N')}. $$

All parallel chords share this solution up to their ends. Average the absorbed fraction $1-\exp[-\sigma_g N(l)]$ over chord lengths with weight $2l\,dl$. Average $x$ and $x^2$ over volume with weight $3(1-l^2)\,dl/2$. The solver updates the opacity of each class and the diffuse gas, repeating angular transport through the wind until the opacities and local H budgets converge. For a fully ionized cloud the absorption rate approaches $\alpha n^2(4\pi a^3/3)$. Once all clouds are in this regime, splitting a fixed mass at fixed density no longer increases the total absorption.

### Outputs and checks

The geometry, gas properties, `emitted`, `escaped`, `flux`, `*_absorbed` and `*_heat` arrays are the same as above. Use `hot_ionized` and `cold_ionized` for the H II fraction with shapes `(N,)` and `(K,N)`. Empty classes return zero. `cold_ionized_squared` gives $\langle x^2\rangle$, which controls the recombination rate in a partially ionized cloud. In each phase, `*_absorbed.sum((0, -1)) + *_collisional` must equal `*_recombined` in nuclei/s. The solver reports `iterations`, `opacity_change` and `ion_balance`. It raises an error on failed convergence or unresolved cloud interiors.

Refine `order` (default 64 nodes inside each cloud), `rays` and the energy groups independently. Set `dark_start=True` to repeat the solve starting from collisional equilibrium. The default starts transparent. Control the relative tolerance with `rtol` and the iteration limit with `maxiter`.

The beam approximation is most appropriate when a compact source dominates. It aligns light from all directions at a cloud and gives every cloud in a shell the same incident field. Real clouds can be in shadow, and their ionization response is nonlinear. Compare the ionization and recombination times to the time over which clouds and sources change. Case A counts all recombinations and the transfer omits the radiation they produce. A smaller effective `cold_recombination` coefficient (cm³/s) can test sensitivity to local reabsorption. Neither calculation follows the time-dependent advance of an ionization front.
