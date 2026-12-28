[Radiating clouds](radiating-clouds.md) · [Binary event rates](pair-law.md) · [Internal motions](cloud-internal.md)

# How much can a merger stir a cloud?

Two clouds of mass $m$ moving at $-v$ and $+v$ can merge into a stationary cloud. The motion of their centers supplied $mv^2$ of energy. Suppose a fraction $f$ excites internal motions and the rest escapes. At fixed volume the new cloud gains $fmv^2$ in random kinetic energy. For isotropic motions this gives a one-dimensional dispersion $v\sqrt{f/3}$ if the parents had none. At fixed pressure some energy goes into expansion and the dispersion is smaller.

Two clouds can also end up in the same numerical bin simply because they accelerated or gained mass. Assigning them one velocity costs kinetic energy even if they never met. This **projection loss** supplies no stirring and produces no radiation. Report it alongside the physical collision energy.

## Try two streams

The [hydrogen example](../examples/cloud_collisions.py) needs no external tables. Run it from the repository root.

```sh
python examples/cloud_collisions.py --efficiency 0
python examples/cloud_collisions.py --efficiency 0.5
python examples/cloud_collisions.py --efficiency 0.5 --response 0.333333
```

The two streams start at $\pm30$ km/s with individual cloud masses $10^{29}$ g. There is room for products in an initially empty, larger mass interval. The encounter rate uses the geometric cross section. Drag, growth, shedding and turbulent decay are off. Predict the resolved energy per merger and the product dispersion for the last run before reading the output.

In a two-cell calculation at $10^8$ s, all three runs give about $9.00\times10^{41}$ erg per merger. Cloud count is a continuous variable. The number of mergers is about 2.12 integrated over both cells.

| Fraction $f$ | Pressure response | Work on internal motions (erg) | Product dispersion (km/s) |
| --- | --- | ---: | ---: |
| 0 | Instantaneous | 0 | 0 |
| 0.5 | Instantaneous | $-1.80\times10^{41}$ | 11.03 |
| 0.5 | One third of a sound crossing | $-3.01\times10^{39}$ | 12.23 |

The fixed-volume prediction is $30\sqrt{0.5/3}=12.25$ km/s. The products have already started to expand at the end of the last run. In all three runs projection costs less than $4\times10^{-5}$ of the resolved merger energy. These numbers test the energy accounting over a short time. They do not constrain the sticking probability or the efficiency in a galactic wind.

## Set up a radiating wind

```python
from rincewind import radhydro as rh
from rincewind.cloud_laws import CloudTail
from rincewind.clouds import Clouds, Sizes
from rincewind.population import Sectional

mass = Sizes([5.e28, 1.e29, 2.e29], [0., 1., 0.])
mass = mass.resolve_velocity([0., 2.e6], launch=1.e6)
clouds = Clouds(1.e18, 1.e6, mass, 8.e11, law=CloudTail(),
                population=Sectional(fragment_efficiency=.2, stick_probability=.5))
model = rh.Medium(clouds=clouds, layers=2, exchange_depth=.25, skin_heat=.1,
                  slip_heat=1., interface_light="path", implicit=True,
                  internal=rh.CloudTurbulence(2.e5, collision=.3, capture=.7),
                  response=1./3.)
```

Pass `medium=model` to `rh.Wind`. In cgs units the cloud supply is $10^{18}$ g/s and the launch velocity is $10^6$ cm/s. The temperature parameter of `Clouds` is thermal $P/\rho$ in cm²/s². There are nine bins ordered by mass, then by velocity. The two layers contain 75% and 25% of each cloud's mass. The initial internal dispersion is 2 km/s. These coefficients are illustrative. The [lobe test](../tests/test_cloud_collisions.py) also includes graphite and silicate grains, diffuse wakes, stellar radiation and time-dependent ions with synthetic reaction rates.

## Follow the energy

For individual masses $m_i,m_j$ and resolved radial velocities $v_i,v_j$, the energy released per merger is

$$
D=\frac{m_i m_j}{2(m_i+m_j)}(v_i-v_j)^2 .
$$

`CloudTurbulence(collision=f)` chooses $0\le f\le1$. By default $f=0$. The prescribed [unresolved relative speed](pair-law.md#encounters) can increase the encounter rate even for equal radial velocities. It carries no energy inventory, so equal velocities always give $D=0$.

Each layer receives a stirring source $S=w fD$ where $w$ is its mass fraction. Add the two parents' layer energies before applying the source. Write $K$ for their combined random kinetic energy and $H=\gamma(E_{\rm th}+K)$ for the stored layer enthalpy. Compute the response of this particular product before averaging it with any residents of the destination bin.

- **Pressure balance** gives $H'=H+S$ and $V'/V=H'/H$. The thermal gas expands adiabatically, so $K'=H'/\gamma-(H/\gamma-K)(H/H')^{\gamma-1}$. Record $K'-K-S$ as reversible work on the internal motions.
- **[Finite pressure response](cloud-response.md)** holds the sum of the two layer volumes fixed during the merger. Then $K'=K+S$ and $H'=H+\gamma S$. The stream energy increases by $S$ because the external pressure work $P_{\rm ext}V$ is unchanged. Pressure adjustment and cooling follow.

Use `wind.transfers(state)` to inspect the cumulative energy in erg.

| Entry | Meaning |
| --- | --- |
| `collision_loss` | Escaping energy $(1-f)D$, summed over mergers. Counts toward the radiative loss. The model assigns it no photon spectrum. |
| `internal_collision` | Stirring source $fD$, summed over mergers. |
| `internal_capture` | [Stirring supplied by captured hot gas](cloud-internal.md). |
| `internal_drive` | All stirring sources, including the preceding two entries and drag. |
| `internal_work` | Signed work on the internal motions during stirring, pressure changes and cooling. |
| `projection_loss` | Kinetic energy discarded in the mass and velocity bins. |
| `stream_loss` | Kinetic energy discarded when cloud velocities are averaged during radial transport. |

Add `internal_collision` and `collision_loss` to recover the total resolved merger energy. Count only `internal_drive` when summing all sources of stirring. Check `wind.residuals(state)["internal_energy"]` as well as the total energy and photon residuals. A small residual does not bound the projection loss.

## What follows each cloud?

The [two population half steps](cloud-bins.md) surround the hot–cold exchange. At each split the two equal daughters share the parent's contents. A merger adds corresponding layers, from core to surface. This carries the individual ions, grains, layer energy, internal motions, volume when evolved, and any deferred heat. It also carries the [surviving launch material](cloud-growth.md). After a change in count the area moment is at least the spherical value for the new population.

During exchange the bin labels stay fixed. Before the final population step, the solver checks which streams survived. A surviving cloud accepts its share of capture stirring and [skin heat](cloud-skin.md). A dissolved cloud releases its reserved interface photons and gives any [deferred launch heat](radiating-clouds.md#inject-warm-gas-into-cold-clouds) to the diffuse gas. A different stream can then move into the vacated bin without inheriting these sources.

## What to vary

Splitting equal clouds and combining corresponding layers are simple assumptions about unresolved structure. The collision efficiency is uncalibrated. Start at zero and vary it independently of the sticking probability and capture efficiency. If using [radiative sticking](pair-law.md#optional-radiative-sticking), test its common Mach number assumption when the upstream pressures differ.

Repeat with more mass and velocity bins, especially around the speeds of the products. Keep the smallest mass pivot fixed to preserve the dissolution threshold. Check filling fraction, projection loss, cloud dispersion and emitted light. A bin retains only one velocity and one set of layer properties, so mergers can erase correlations between composition, size and velocity. The pair calculation scales quadratically with the number of bins.

To exclude the cloud volume from the wind, use [Displacement](displacement.md#what-happens-in-a-merger). With sectional populations this requires instantaneous pressure balance. The encounter law still assumes isolated pairs. Sectional populations cannot be combined with `StrippedGas`.
